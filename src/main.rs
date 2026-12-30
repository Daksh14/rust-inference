mod chat;
mod codec;
mod cpu;
mod gguf;
#[cfg(target_os = "macos")]
mod gpu;
mod kernels;
mod kvbits;
mod model;
mod prompt_cache;
mod safetensors;
mod tokenizer;
mod tools;
mod weights;

use anyhow::{Context, Result, anyhow, bail, ensure};
use chat::{Chat, common_prefix};
use gguf::Gguf;
use model::{Backend, MAX_SEQ, Model, SafeModel};
use prompt_cache::PromptCache;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};
use tokenizer::{MuseTokenizer, Tokenizer};
use tools::{Call, Files};

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--inspect-kvbits") {
        let path = std::env::args()
            .nth(2)
            .context("usage: rust-inference --inspect-kvbits <folded-codec.pt>")?;
        let codec = codec::FoldedKvBits::load_pt(Path::new(&path))?;
        let probe_pos = codec.sinks + codec.window;
        let exact_width = codec.kv_heads * codec.head_dim;
        let exact = vec![0.0f32; kvbits::EXACT_TOKENS * exact_width];
        let codes = vec![0u8; probe_pos * codec.rank / 2];
        let query = vec![0.0f32; codec.query_heads * codec.head_dim];
        let probe = codec.attend(0, probe_pos, &query, &codes, &exact, &exact)?;
        ensure!(
            probe.len() == query.len() && probe.iter().all(|value| value.is_finite()),
            "KVBits attention smoke check failed"
        );
        eprintln!(
            "validated folded KVBits codec: {} layers, rank {}, per-layer rank {}, {} KV heads, head dim {}, {} sinks + {} recent, {} bytes/code token",
            codec.layers.len(),
            codec.rank,
            codec.layer_rank,
            codec.kv_heads,
            codec.head_dim,
            codec.sinks,
            codec.window,
            codec.rank.div_ceil(2)
        );
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("--inspect-safetensors") {
        let folder = std::env::args()
            .nth(2)
            .context("usage: rust-inference --inspect-safetensors <model-folder>")?;
        let folder = Path::new(&folder);
        let model = SafeModel::open(folder)?;
        let tokenizer = MuseTokenizer::load_folder(folder)?;
        let max_layer_bytes = model.max_layer_bytes()?;
        #[cfg(target_os = "macos")]
        if let Ok(metal) = gpu::Metal::new() {
            metal.validate_bf16_matvec()?;
            let uploaded = metal.validate_bf16_layer_upload(&model, 0)?;
            eprintln!("uploaded {uploaded} BF16 tensors for Metal layer 0");
        } else {
            eprintln!("Metal device unavailable; skipped M5 kernel check and layer upload");
        }
        eprintln!(
            "validated BF16 checkpoint: {} layers, hidden {}, FFN {}, vocab {}; largest layer {:.1} MiB",
            model.layers.len(),
            model.n_embd,
            model.n_ff,
            model.vocab,
            max_layer_bytes as f64 / (1024.0 * 1024.0)
        );
        let exact = kvbits::SINK_TOKENS + kvbits::RECENT_TOKENS;
        eprintln!(
            "KV budget: rank {}, exact {} ({} sinks + {} recent), {:.0} bytes/token at 32k; theoretical max exact for 2 KiB/token: {}",
            kvbits::DEFAULT_RANK,
            exact,
            kvbits::SINK_TOKENS,
            kvbits::RECENT_TOKENS,
            kvbits::bf16_bytes_per_token() as f64
                / kvbits::compression_ratio(kvbits::DEFAULT_RANK, 32_768, exact),
            kvbits::max_exact_tokens(kvbits::DEFAULT_RANK, 32_768, kvbits::TARGET_BYTES_PER_TOKEN)
        );
        eprintln!("tokenizer loaded; model folder: {}", folder.display());
        drop(tokenizer);
        return Ok(());
    }
    let (mut cpu, mut files, mut path, mut kvbits_path) = (false, None, None, None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cpu" => cpu = true,
            "--files" => {
                let folder = args.next().context("--files needs a folder")?;
                files = Some(Files::new(Path::new(&folder))?);
            }
            "--kvbits" => {
                kvbits_path = Some(args.next().context("--kvbits needs a folded .pt codec")?)
            }
            _ if arg.starts_with("--") => bail!("unknown option: {arg}"),
            _ => path = path.or(Some(arg)),
        }
    }
    let path = path.context(
        "usage: rust-inference [--kvbits <folded.pt>] [--files <folder>] <model-folder>",
    )?;
    let path = Path::new(&path);

    let (tok, backend): (MuseTokenizer, Box<dyn Backend>) = if path.is_dir() {
        let tok = MuseTokenizer::load_folder(path)?;
        let model = SafeModel::open(path)?;
        let codec_path = kvbits_path
            .as_deref()
            .context("BF16 Muse inference requires --kvbits <folded-codec.pt>")?;
        let codec = codec::FoldedKvBits::load_pt(Path::new(codec_path))?;
        #[cfg(target_os = "macos")]
        let backend: Box<dyn Backend> =
            Box::new(gpu::SafeGpu::new(gpu::Metal::new()?, model, codec)?);
        #[cfg(not(target_os = "macos"))]
        bail!("BF16 safetensors inference requires the Metal backend on macOS");
        (tok, backend)
    } else {
        let file = Gguf::open(path)?;
        let tok = MuseTokenizer::load(file.header())?;
        let backend = open_backend(Model::load(file, path)?, cpu)?;
        (tok, backend)
    };
    eprintln!("running on the {}", backend.name());

    let tokenize = |message: &str| tok.encode(&tok.format_prompt(message, files.is_some()), true);
    // All prompts start with the same system message.
    let mut shared = tokenize("a")?;
    shared.truncate(common_prefix(&shared, &tokenize("1")?));
    let prompt_cache = if path.is_dir() {
        None
    } else {
        Some(PromptCache::new(path, &*backend, &shared)?)
    };
    let mut chat = Chat::new(backend, shared, prompt_cache);

    while let Some(line) = read_line()? {
        match line.trim() {
            "" => {}
            "/quit" | "/exit" => break,
            message => answer(&mut chat, &tok, message, files.as_ref())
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

/// Most tool calls per question.
const MAX_CALLS: usize = 10;
/// Most bytes a tool returns at once, and tokens to leave for what follows.
const MAX_OUTPUT: usize = 6000;
const REPLY_ROOM: usize = 300;

/// Print the reply to a message as it is generated, and how long it took. With
/// `files`, first carry out the tool calls the model makes.
fn answer(
    chat: &mut Chat,
    tok: &impl Tokenizer,
    message: &str,
    files: Option<&Files>,
) -> Result<()> {
    let mut text = tok.encode(&tok.format_prompt(message, files.is_some()), true)?;
    let mut out = std::io::stdout();
    let (mut read, mut read_time, mut reused) = (0, Duration::ZERO, None);
    let (mut count, mut write_time) = (0, Duration::ZERO);
    let (mut calls, mut n_calls) = (Vec::new(), 0);
    // One message of the model per iteration.
    loop {
        let start = Instant::now();
        let (first, cached) = chat.read(&text)?;
        read_time += start.elapsed();
        read += text.len() - cached;
        reused.get_or_insert(cached);

        let start = Instant::now();
        let mut in_header = files.is_some();
        let (mut header, mut body) = (Vec::new(), Vec::new());
        let mut to = "user".to_owned();
        let (n, end) = chat.reply(
            first,
            |token| tok.is_stop(token),
            |token| {
                text.push(token);
                if !in_header {
                    body.push(token);
                    if is_visible(&to) {
                        write!(out, "{}", tok.decode_single(token)?)?;
                        out.flush()?;
                    }
                } else if tok.ends_header(token) {
                    in_header = false;
                    if let Some((_, name)) = tok.decode(&header)?.split_once("to=") {
                        to = name.trim().to_owned();
                    }
                } else {
                    header.push(token);
                }
                Ok(())
            },
        )?;
        write_time += start.elapsed();
        count += n;
        if is_visible(&to) {
            println!();
        }
        let Some(end) = end else {
            eprintln!("[stopped: the context of {MAX_SEQ} tokens is full]");
            break;
        };
        text.push(end);
        let Some(files) = files else { break };

        if !is_visible(&to) && to != "self" {
            calls.push(tok.decode(&body)?);
        }
        if tok.ends_turn(end) {
            if calls.is_empty() && to != "self" {
                break;
            }
            n_calls += calls.len();
            if n_calls > MAX_CALLS {
                eprintln!("[stopped: more than {MAX_CALLS} tool calls]");
                break;
            }
            for call in calls.drain(..) {
                let room = MAX_SEQ.saturating_sub(text.len() + REPLY_ROOM);
                text.extend(tool_output(tok, files, &call, room)?);
            }
        }
        text.extend(tok.encode("<|start|>assistant", false)?);
    }
    let seconds = write_time.as_secs_f64();
    let reused = reused.unwrap_or(0);
    eprintln!(
        "[read {} tokens in {read_time:.2?}, {reused} reused; wrote {count} in {seconds:.2}s = {:.2} tok/s]",
        read + reused,
        count as f64 / seconds
    );
    Ok(())
}

/// Whether messages to this recipient are for the user to see. The others are the
/// model's reasoning ("self") and tool calls.
fn is_visible(to: &str) -> bool {
    matches!(to, "user" | "commentary")
}

/// Carry out a tool call, and return its output as at most `room` tokens. Errors
/// are output too, so that the model can correct itself.
fn tool_output(tok: &impl Tokenizer, files: &Files, call: &str, room: usize) -> Result<Vec<u32>> {
    let call = Call::parse(call);
    // The name is the model's, and goes into a header.
    let name = match &call {
        Ok(call) if call.name == "read_file" => "read_file",
        _ => "unknown",
    };
    let mut max_bytes = MAX_OUTPUT;
    loop {
        let result = match &call {
            Ok(call) => files.run(call, max_bytes),
            Err(e) => Err(anyhow!("{e:#}")),
        };
        let output = result.unwrap_or_else(|e| format!("error: {e:#}"));
        let tokens = tok.encode(&tok.format_tool_output(name, &output), false)?;
        if tokens.len() <= room {
            match &call {
                Ok(call) => eprintln!("[{call}: {} tokens]", tokens.len()),
                Err(e) => eprintln!("[invalid tool call: {e:#}]"),
            }
            return Ok(tokens);
        }
        max_bytes /= 2;
        ensure!(max_bytes > 100, "no room left in the context for a file");
    }
}
