use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

/// The tensor types this program can use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    Q4K,
}

#[derive(Debug)]
pub struct TensorInfo {
    pub dims: Vec<usize>,
    ty: GgmlType,
    /// Position in the file.
    range: Range<usize>,
}

pub struct Gguf {
    mmap: Mmap,
    tensors: HashMap<String, TensorInfo>,
    data_offset: usize,
}

/// GGUF value types that the header is searched for.
pub(crate) const U32: u32 = 4;
pub(crate) const I32: u32 = 5;
pub(crate) const BOOL: u32 = 7;
pub(crate) const STRING: u32 = 8;
pub(crate) const ARRAY: u32 = 9;

/// Size of a value of a fixed-size type.
fn value_size(ty: u32) -> Option<usize> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Reads a GGUF header without copying.
pub(crate) struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Self { d, p: 0 }
    }

    /// Reads up to the metadata, and returns the number of tensors and of metadata
    /// entries. An entry is a `str`, the type of its value as a `u32`, and the value.
    pub(crate) fn open(d: &'a [u8]) -> Result<(Self, usize, usize)> {
        let mut r = Self::new(d);
        if r.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }
        let (tensors, entries) = (r.len()?, r.len()?);
        Ok((r, tensors, entries))
    }

    #[inline(always)]
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        // Comparing with what is left cannot overflow, unlike `p + n`.
        let rest = &self.d[self.p..];
        let Some(s) = rest.get(..n) else {
            bail!("unexpected EOF");
        };
        self.p += n;
        Ok(s)
    }

    #[inline(always)]
    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    #[inline(always)]
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// A count or size.
    #[inline(always)]
    pub(crate) fn len(&mut self) -> Result<usize> {
        Ok(self.u64()?.try_into()?)
    }

    /// The bytes of a string.
    #[inline(always)]
    pub(crate) fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.len()?;
        self.take(n)
    }

    pub(crate) fn str(&mut self) -> Result<&'a str> {
        Ok(std::str::from_utf8(self.bytes()?)?)
    }

    pub(crate) fn skip_value(&mut self, ty: u32) -> Result<()> {
        if let Some(size) = value_size(ty) {
            self.take(size)?;
        } else if ty == STRING {
            self.bytes()?;
        } else if ty == ARRAY {
            let elem_ty = self.u32()?;
            let n = self.len()?;
            if let Some(size) = value_size(elem_ty) {
                self.take(n.checked_mul(size).context("array too large")?)?;
            } else if elem_ty == STRING {
                // The vocabulary and merges: most of the header.
                for _ in 0..n {
                    self.bytes()?;
                }
            } else {
                bail!("unsupported GGUF array of type {elem_ty}");
            }
        } else {
            bail!("unknown GGUF value type {ty}");
        }
        Ok(())
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (mut r, tensor_count, kv_count) = Reader::open(&mmap)?;

        let mut alignment = 32usize;
        for _ in 0..kv_count {
            let key = r.bytes()?;
            let ty = r.u32()?;
            if key == b"general.alignment" && ty == U32 {
                alignment = r.u32()? as usize;
                ensure!(alignment.is_power_of_two(), "bad alignment {alignment}");
            } else {
                r.skip_value(ty)?;
            }
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(1 << 16));
        for _ in 0..tensor_count {
            let name = r.str()?;
            let n_dims = r.u32()?;
            ensure!((1..=4).contains(&n_dims), "{name}: {n_dims} dimensions");
            let dims = (0..n_dims).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
            // Below 2^48, so that the sizes and offsets below cannot overflow.
            let n = dims
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .filter(|n| *n < 1 << 48)
                .with_context(|| format!("{name}: bad shape {dims:?}"))?;
            let (ty, n_bytes) = match r.u32()? {
                0 => (GgmlType::F32, n * 4),
                12 if dims[0].is_multiple_of(256) => (GgmlType::Q4K, n / 256 * 144),
                ty => bail!("{name}: unsupported ggml type {ty} or shape {dims:?}"),
            };
            let start = r.len()?;
            ensure!(start <= mmap.len(), "tensor {name} exceeds file length");
            let range = start..start + n_bytes;
            tensors.insert(name.to_string(), TensorInfo { dims, ty, range });
        }

        // Offsets are relative to the tensor data, which starts here.
        let data_offset = r.p.next_multiple_of(alignment);
        for (name, t) in &mut tensors {
            t.range = t.range.start + data_offset..t.range.end + data_offset;
            if t.range.end > mmap.len() {
                bail!("tensor {name} exceeds file length");
            }
        }
        Ok(Self {
            mmap,
            tensors,
            data_offset,
        })
    }

    /// Everything before the tensor data: metadata, vocab and tensor list.
    pub fn header(&self) -> &[u8] {
        &self.mmap[..self.data_offset]
    }

    pub fn bytes(&self, range: &Range<usize>) -> &[u8] {
        &self.mmap[range.clone()]
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found"))
    }

    /// Position of a tensor in the file, checking its type.
    pub fn tensor(&self, name: &str, ty: GgmlType) -> Result<Range<usize>> {
        let info = self.tensor_info(name)?;
        ensure!(info.ty == ty, "{name} is {:?}, expected {ty:?}", info.ty);
        Ok(info.range.clone())
    }

    /// Byte range in the file spanned by all tensors whose name starts with `prefix`.
    pub fn file_range(&self, prefix: &str) -> Result<Range<usize>> {
        let ranges = || {
            let matching = self
                .tensors
                .iter()
                .filter(|(name, _)| name.starts_with(prefix));
            matching.map(|(_, t)| &t.range)
        };
        let start = ranges().map(|r| r.start).min();
        let end = ranges().map(|r| r.end).max();
        let (start, end) = start
            .zip(end)
            .with_context(|| format!("no tensors {prefix}*"))?;
        Ok(start..end)
    }
}
