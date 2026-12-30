//! Memory-mapped access to tensors in a sharded safetensors checkpoint.

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub shape: Vec<usize>,
    pub dtype: String,
    range: std::ops::Range<usize>,
    shard: usize,
}

impl TensorInfo {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn byte_len(&self) -> usize {
        self.range.len()
    }
    pub fn shard(&self) -> usize {
        self.shard
    }
    pub fn offset(&self) -> usize {
        self.range.start
    }
}

struct Shard {
    _path: PathBuf,
    map: Mmap,
    data_start: usize,
    header: serde_json::Map<String, serde_json::Value>,
}

pub struct SafeTensors {
    shards: Vec<Shard>,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(folder: &Path) -> Result<Self> {
        let index_path = folder.join("model.safetensors.index.json");
        let index: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?,
        )?;
        let weight_map = index["weight_map"]
            .as_object()
            .context("missing weight_map")?;
        let mut names: Vec<_> = weight_map.values().filter_map(|v| v.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        let mut shards = Vec::with_capacity(names.len());
        let mut shard_ids = HashMap::new();
        for name in names {
            let path = folder.join(name);
            let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
            let map = unsafe { Mmap::map(&file)? };
            ensure!(
                map.len() >= 8,
                "truncated safetensors shard {}",
                path.display()
            );
            let header_len = u64::from_le_bytes(map[..8].try_into()?) as usize;
            let data_start = 8usize
                .checked_add(header_len)
                .context("header size overflow")?;
            ensure!(data_start <= map.len(), "invalid safetensors header length");
            let id = shards.len();
            shard_ids.insert(name, id);
            let header: serde_json::Value = serde_json::from_slice(&map[8..data_start])
                .with_context(|| format!("parse safetensors header {}", path.display()))?;
            shards.push(Shard {
                _path: path,
                map,
                data_start,
                header: header
                    .as_object()
                    .context("safetensors header is not an object")?
                    .clone(),
            });
        }
        let mut tensors = HashMap::with_capacity(weight_map.len());
        for (name, shard_name) in weight_map {
            let shard_name = shard_name.as_str().context("invalid shard filename")?;
            let shard = *shard_ids
                .get(shard_name)
                .context("shard missing from index")?;
            let file = &shards[shard];
            let entry = file
                .header
                .get(name)
                .with_context(|| format!("tensor {name} absent from shard header"))?;
            if entry.is_null() {
                bail!("tensor {name} absent from shard header");
            }
            let shape = entry["shape"]
                .as_array()
                .context("tensor shape missing")?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .context("invalid tensor dimension")
                        .map(|n| n as usize)
                })
                .collect::<Result<Vec<_>>>()?;
            let offsets = entry["data_offsets"]
                .as_array()
                .context("tensor offsets missing")?;
            ensure!(offsets.len() == 2, "invalid offsets for {name}");
            let start = file
                .data_start
                .checked_add(offsets[0].as_u64().context("invalid offset")? as usize)
                .context("offset overflow")?;
            let end = file
                .data_start
                .checked_add(offsets[1].as_u64().context("invalid offset")? as usize)
                .context("offset overflow")?;
            ensure!(
                start <= end && end <= file.map.len(),
                "tensor {name} exceeds shard"
            );
            tensors.insert(
                name.clone(),
                TensorInfo {
                    shape,
                    dtype: entry["dtype"]
                        .as_str()
                        .context("tensor dtype missing")?
                        .to_owned(),
                    range: start..end,
                    shard,
                },
            );
        }
        Ok(Self { shards, tensors })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found"))
    }

    pub fn bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.shards[info.shard].map[info.range.clone()]
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self.tensor_info(name)?;
        ensure!(
            info.dtype == "BF16",
            "tensor {name} has dtype {}, expected BF16",
            info.dtype
        );
        let elements = info
            .shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .context("tensor element count overflow")?;
        ensure!(
            elements.checked_mul(2) == Some(info.range.len()),
            "tensor {name} byte count does not match its BF16 shape"
        );
        Ok((info, self.bytes(info)))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&[usize], &[u8])> {
        let (info, bytes) = self.tensor(name)?;
        Ok((&info.shape, bytes))
    }

    pub fn mapped_region(&self, info: &TensorInfo) -> (*const u8, usize, usize) {
        let shard = &self.shards[info.shard];
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(1) as usize;
        let start = info.range.start / page * page;
        let end = info.range.end.next_multiple_of(page);
        let length = end - start;
        let tensor_offset = info.range.start - start;
        (
            unsafe { shard.map.as_ptr().add(start) },
            length,
            tensor_offset,
        )
    }

    pub fn evict_mapped_region(&self, info: &TensorInfo) -> Result<()> {
        let (address, length, _) = self.mapped_region(info);
        let result =
            unsafe { libc::madvise(address.cast_mut().cast(), length, libc::MADV_DONTNEED) };
        anyhow::ensure!(result == 0, "could not evict mapped tensor pages");
        Ok(())
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.tensors
            .iter()
            .map(|(name, info)| (name.as_str(), info))
    }
}

pub fn model_name(layer: usize, suffix: &str) -> String {
    format!("model.language_model.layers.{layer}.{suffix}")
}
