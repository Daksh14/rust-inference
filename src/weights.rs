//! Getting layer weights into memory without going through the page cache.
//!
//! When the model does not fit in free RAM, reading it through an mmap is the
//! worst case: every pass walks all layers in order, so the OS evicts each one
//! shortly before it is needed again, and faults it back in page by page.
//! Instead, layers are pinned in RAM until all are, or until the system runs
//! critically low on memory. In that case a background thread reads the others
//! ahead of the compute with large direct reads. Those run at the SSD's full
//! speed, so what decides the time per token is how many layers are pinned.

use anyhow::{Context, Result};
use memmap2::MmapMut;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

/// Direct reads need aligned offsets and buffers (16 KiB pages on Apple Silicon).
const ALIGN: usize = 16 << 10;
const READ_THREADS: usize = 4;
const READ_CHUNK: usize = 8 << 20;
/// Buffers for streamed layers: one in use while the other is being filled.
const STREAM_BUFFERS: usize = 2;
/// Layers given back once memory is critical. More than `STREAM_BUFFERS`, which
/// are allocated afterwards.
const BACK_OFF: usize = 4;
/// Time for the system to react to each layer pinned beyond the free memory.
const SETTLE: Duration = Duration::from_millis(100);

/// A page-aligned buffer holding a byte range of the model file.
pub struct Block {
    mem: MmapMut,
    /// File offset of `mem[0]`.
    start: usize,
}

impl Block {
    fn new(len: usize) -> Result<Self> {
        // Up to one extra page at each end after aligning the range.
        let mem = MmapMut::map_anon((len + 2 * ALIGN).next_multiple_of(ALIGN))
            .context("allocate weight buffer")?;
        Ok(Self { mem, start: 0 })
    }

    fn read(&mut self, file: &File, range: &Range<usize>) -> Result<()> {
        self.start = range.start / ALIGN * ALIGN;
        let len = (range.end - self.start).next_multiple_of(ALIGN);
        let start = self.start;
        let mut chunks: Vec<_> = self.mem[..len].chunks_mut(READ_CHUNK).enumerate().collect();
        let per_thread = chunks.len().div_ceil(READ_THREADS);
        std::thread::scope(|s| {
            let readers: Vec<_> = chunks
                .chunks_mut(per_thread)
                .map(|chunks| {
                    s.spawn(move || {
                        chunks.iter_mut().try_for_each(|(i, buf)| {
                            read_at(file, buf, start + *i * READ_CHUNK, range.end)
                        })
                    })
                })
                .collect();
            readers
                .into_iter()
                .try_for_each(|r| r.join().expect("reader thread panicked"))
        })
        .context("read weights")
    }

    /// The bytes at file offsets `range`.
    pub fn bytes(&self, range: &Range<usize>) -> &[u8] {
        &self.mem[self.offset(range)..][..range.len()]
    }

    /// Where file offset `range.start` is in this block.
    pub fn offset(&self, range: &Range<usize>) -> usize {
        range.start - self.start
    }

    /// The whole block, which starts and ends on a page boundary.
    #[cfg(target_os = "macos")]
    pub fn pages(&self) -> &[u8] {
        &self.mem
    }
}

/// Fill `buf` from `offset`, up to file offset `end` (`buf` may extend past it).
fn read_at(file: &File, buf: &mut [u8], offset: usize, end: usize) -> std::io::Result<()> {
    // Read whole pages where the file has them, as direct reads require.
    let mut done = 0;
    while offset + done < end && done < buf.len() {
        match file.read_at(&mut buf[done..], (offset + done) as u64)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => done += n,
        }
    }
    Ok(())
}

pub struct LayerStore {
    pinned: Vec<Option<Block>>,
    output: Block,
    ready: Receiver<Result<(usize, Block)>>,
    free: Sender<Block>,
}

impl LayerStore {
    /// `layers[i]` and `output` are the byte ranges of the weights in the file.
    pub fn open(path: &Path, layers: Vec<Range<usize>>, output: &Range<usize>) -> Result<Self> {
        let file = File::open(path)?;
        #[cfg(target_os = "macos")]
        unsafe {
            use std::os::fd::AsRawFd;
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }

        let n = layers.len();
        let largest = layers
            .iter()
            .map(|r| r.len())
            .max()
            .context("model has no layers")?;

        let mut out_block = Block::new(output.len())?;
        let _ = out_block.mem.lock();
        out_block.read(&file, output)?;
        // First fill the free memory, then keep going, which makes the system
        // compress other programs' idle memory, until memory is critical.
        let budget = available_memory()? / largest;
        let mut pinned: Vec<Option<Block>> = (0..n).map(|_| None).collect();
        let order = spread_order(n);
        for (count, &i) in order.iter().enumerate() {
            if count >= budget {
                std::thread::sleep(SETTLE);
            }
            if under_pressure(count >= budget) {
                for &j in &order[count.saturating_sub(BACK_OFF)..count] {
                    pinned[j] = None;
                }
                break;
            }
            let mut b = Block::new(layers[i].len())?;
            // Unlocked memory could be swapped out, so stream instead.
            if b.mem.lock().is_err() {
                break;
            }
            b.read(&file, &layers[i])?;
            pinned[i] = Some(b);
        }

        let streamed: Vec<_> = (0..n)
            .filter(|&i| pinned[i].is_none())
            .map(|i| (i, layers[i].clone()))
            .collect();
        eprintln!(
            "weights: {} of {n} layers in RAM, {} streamed from disk on every pass",
            n - streamed.len(),
            streamed.len()
        );

        let (free, free_rx) = channel::<Block>();
        let (ready_tx, ready) = channel();
        if !streamed.is_empty() {
            for _ in 0..STREAM_BUFFERS {
                let b = Block::new(largest)?;
                let _ = b.mem.lock();
                free.send(b).expect("receiver is alive");
            }
            // Layers are used in the same order on every pass, so the reader just
            // cycles, already fetching the next pass's first layers after the last.
            // It stops when the store is dropped and the channels close.
            std::thread::spawn(move || {
                for (i, range) in streamed.iter().cycle() {
                    let Ok(mut block) = free_rx.recv() else {
                        return;
                    };
                    let result = block.read(&file, range).map(|()| (*i, block));
                    let failed = result.is_err();
                    if ready_tx.send(result).is_err() || failed {
                        return;
                    }
                }
            });
        }
        Ok(Self {
            pinned,
            output: out_block,
            ready,
            free,
        })
    }

    pub fn output(&self) -> &Block {
        &self.output
    }

    /// Run `f` with layer `i`'s weights and whether they are pinned; if not, they
    /// are only valid during the call. Layers must be visited in order, all of them
    /// on every pass.
    pub fn with_layer(&self, i: usize, f: impl FnOnce(&Block, bool) -> Result<()>) -> Result<()> {
        if let Some(block) = &self.pinned[i] {
            return f(block, true);
        }
        let (got, block) = self.ready.recv().context("weight reader stopped")??;
        assert_eq!(got, i, "layers visited out of order");
        let result = f(&block, false);
        let _ = self.free.send(block); // fails only if the reader already stopped
        result
    }
}

/// An order of `0..n` in which every prefix is spread evenly over the range, so
/// that reads of streamed layers can catch up while pinned ones run.
fn spread_order(n: usize) -> Vec<usize> {
    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    // Steps of about n / golden ratio; coprime to n, so every index comes up once.
    let step = (n * 618 / 1000..n).find(|&s| gcd(s, n) == 1).unwrap_or(1);
    (0..n).map(|i| i * step % n).collect()
}

/// Whether to stop pinning. `beyond_free`: all free memory is already used.
/// Warnings are ignored: they are normal while other programs get compressed.
#[cfg(target_os = "macos")]
fn under_pressure(_beyond_free: bool) -> bool {
    let mut level: libc::c_int = 0;
    let mut size = size_of_val(&level);
    let r = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            &mut level as *mut _ as *mut _,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    r != 0 || level >= 4 // 1 normal, 2 warning, 4 critical
}

/// Linux has no such signal, so only use what is free.
#[cfg(target_os = "linux")]
fn under_pressure(beyond_free: bool) -> bool {
    beyond_free
}

/// Bytes that can be used without pushing other programs' memory out.
#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc points to the mach2 crate for these
fn available_memory() -> Result<usize> {
    unsafe {
        let mut s: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let r = libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            &mut s as *mut _ as *mut _,
            &mut count,
        );
        anyhow::ensure!(r == libc::KERN_SUCCESS, "host_statistics64 failed: {r}");
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        // free_count includes speculative pages, which are also file-backed.
        let free = s.free_count.saturating_sub(s.speculative_count);
        Ok((free as usize + s.external_page_count as usize) * page)
    }
}

#[cfg(target_os = "linux")]
fn available_memory() -> Result<usize> {
    let info = std::fs::read_to_string("/proc/meminfo")?;
    let kb = info
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|l| l.trim().trim_end_matches(" kB").parse::<usize>().ok())
        .context("no MemAvailable in /proc/meminfo")?;
    Ok(kb * 1024)
}
