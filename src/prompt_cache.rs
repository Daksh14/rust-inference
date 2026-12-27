//! Saves the keys and values of the fixed start of every prompt (the system
//! message) next to the model, so only the first launch has to compute them.

use crate::model::{Backend, MAX_SEQ};
use anyhow::Result;
use std::path::{Path, PathBuf};

/// Change when the forward pass changes in a way that affects its results.
const MAGIC: &[u8; 8] = b"KVCACHE2";

pub struct PromptCache {
    file: PathBuf,
    /// Everything the saved values depend on; a file with another header is stale.
    header: Vec<u8>,
    /// The KV cache consists of parts this long, of which the first `used` are saved.
    part: usize,
    used: usize,
}

impl PromptCache {
    /// `backend` is included because each one rounds differently.
    pub fn new(path: &Path, backend: &dyn Backend, tokens: &[u32]) -> Result<Self> {
        let meta = std::fs::metadata(path)?;
        let modified = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?;
        let mut header = MAGIC.to_vec();
        header.extend(backend.name().as_bytes());
        header.extend(meta.len().to_le_bytes());
        header.extend(modified.as_nanos().to_le_bytes());
        header.extend((tokens.len() as u64).to_le_bytes());
        header.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
        let kv_dim = backend.model().kv_dim;
        let mut file = path.as_os_str().to_owned();
        file.push(".prompt-cache");
        Ok(Self {
            file: file.into(),
            header,
            part: MAX_SEQ * kv_dim,
            used: tokens.len() * kv_dim,
        })
    }

    /// Fill `kv` from the file. False if there is no matching file.
    pub fn load(&self, kv: &mut [f32]) -> bool {
        let bytes = std::fs::read(&self.file).unwrap_or_default();
        let Some(saved) = bytes.strip_prefix(&self.header[..]) else {
            return false;
        };
        let saved = saved.as_chunks::<4>().0;
        if saved.len() != kv.len() / self.part * self.used {
            return false;
        }
        for (part, saved) in kv.chunks_mut(self.part).zip(saved.chunks(self.used)) {
            part.iter_mut()
                .zip(saved)
                .for_each(|(v, s)| *v = f32::from_le_bytes(*s));
        }
        true
    }

    pub fn save(&self, kv: &[f32]) -> std::io::Result<()> {
        let values = kv.chunks(self.part).flat_map(|part| &part[..self.used]);
        let mut bytes = self.header.clone();
        bytes.extend(values.flat_map(|v| v.to_le_bytes()));
        // Rename into place, so that a partly written file is never loaded.
        let tmp = self.file.with_extension("prompt-cache-tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, &self.file)
    }
}
