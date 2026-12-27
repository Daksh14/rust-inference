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

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Self { d, p: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.d.len() {
            bail!("unexpected EOF");
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(std::str::from_utf8(self.take(n)?)?.to_string())
    }

    fn skip_value(&mut self, ty: u32) -> Result<()> {
        match ty {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4..=6 => {
                self.take(4)?;
            }
            8 => {
                let n = self.u64()? as usize;
                self.take(n)?;
            }
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()?;
                for _ in 0..n {
                    self.skip_value(elem_ty)?;
                }
            }
            10..=12 => {
                self.take(8)?;
            }
            _ => bail!("unknown GGUF value type {ty}"),
        }
        Ok(())
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 24 {
            bail!("file too small to be GGUF");
        }

        let mut r = Reader::new(&mmap);
        if r.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }

        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }

        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;

        let mut alignment = 32usize;
        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = r.u32()?;
            if key == "general.alignment" && ty == 4 {
                alignment = r.u32()? as usize;
            } else {
                r.skip_value(ty)?;
            }
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()?;
            let dims = (0..n_dims)
                .map(|_| Ok(r.u64()? as usize))
                .collect::<Result<Vec<_>>>()?;
            let n: usize = dims.iter().product();
            let (ty, n_bytes) = match r.u32()? {
                0 => (GgmlType::F32, n * 4),
                12 if dims[0].is_multiple_of(256) => (GgmlType::Q4K, n / 256 * 144),
                ty => bail!("{name}: unsupported ggml type {ty} or shape {dims:?}"),
            };
            let start = r.u64()? as usize;
            let range = start..start + n_bytes;
            tensors.insert(name, TensorInfo { dims, ty, range });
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
