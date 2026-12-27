mod chat;
mod cpu;
mod gguf;
#[cfg(target_os = "macos")]
mod gpu;
mod kernels;
mod model;
mod prompt_cache;
mod tokenizer;
mod weights;

use anyhow::{Context, Result};
use chat::{Chat, common_prefix};
use gguf::Gguf;
use model::{Backend, Model};
use prompt_cache::PromptCache;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use tokenizer::{MuseTokenizer, Tokenizer};

fn main() -> Result<()> {
    let (flags, paths): (Vec<_>, Vec<_>) = std::env::args()
        .skip(1)
        .partition(|arg| arg.starts_with("--"));
    let path = Path::new(
        paths
            .first()
            .context("usage: rust-inference [--cpu] <model.gguf>")?,
    );

    let file = Gguf::open(path)?;
    let tok = MuseTokenizer::load(file.header())?;
    let backend = open_backend(Model::load(file, path)?, flags.iter().any(|f| f == "--cpu"))?;
    eprintln!("running on the {}", backend.name());

    let tokenize = |message: &str| tok.encode(&tok.format_prompt(message), true);
    // All prompts start with the same system message.
    let mut shared = tokenize("a")?;
    shared.truncate(common_prefix(&shared, &tokenize("1")?));
    let prompt_cache = PromptCache::new(path, &*backend, &shared)?;
    let mut chat = Chat::new(backend, shared, prompt_cache);

    while let Some(line) = read_line()? {
        match line.trim() {
            "" => {}
            "/quit" | "/exit" => break,
            message => answer(&mut chat, &tok, &tokenize(message)?)
                .unwrap_or_else(|e| eprintln!("error: {e:#}")),
        }
    }
    Ok(())
}

/// The GPU where there is one, otherwise the CPU.
fn open_backend(model: Model, force_cpu: bool) -> Result<Box<dyn Backend>> {
    #[cfg(target_os = "macos")]
    if !force_cpu {
        match gpu::Metal::new() {
            Ok(metal) => return Ok(Box::new(gpu::Gpu::new(metal, model)?)),
            Err(e) => eprintln!("cannot use the GPU: {e:#}"),
        }
    }
    let _ = force_cpu;
    Ok(Box::new(cpu::Cpu::new(model)))
}

/// Prompt for a line of input. None at the end of the input.
fn read_line() -> Result<Option<String>> {
    print!(">>> ");
    std::io::stdout().flush()?;
    let mut line = String::new();
    let n = std::io::stdin().read_line(&mut line)?;
    Ok((n > 0).then_some(line))
}

/// Print the reply to a prompt as it is generated, and how long it took.
fn answer(chat: &mut Chat, tok: &impl Tokenizer, prompt: &[u32]) -> Result<()> {
    let start = Instant::now();
    let (first, reused) = chat.read(prompt)?;
    let read_time = start.elapsed();

    let start = Instant::now();
    let mut out = std::io::stdout();
    let count = chat.reply(
        first,
        |token| tok.is_stop(token),
        |token| {
            write!(out, "{}", tok.decode_single(token)?)?;
            Ok(out.flush()?)
        },
    )?;
    let seconds = start.elapsed().as_secs_f64();
    println!();
    eprintln!(
        "[read {} tokens in {read_time:.2?}, {reused} reused; wrote {count} in {seconds:.2}s = {:.2} tok/s]",
        prompt.len(),
        count as f64 / seconds
    );
    Ok(())
}
