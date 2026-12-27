//! Tokenizer abstraction for Muse Glimmer.
//!
//! The inference loop talks to `Tokenizer` (the trait), never to a concrete
//! type. To optimize later — replace shimmytok with a hand-rolled BPE,
//! cache merges, SIMD-accelerate the encode loop, whatever — implement the
//! trait on a new struct and change one line in `main.rs`.

use anyhow::{Context, Result};
use shimmytok::{EncodeOptions, Tokenizer as ShimmyTokenizer};

pub type TokenId = u32;

/// Minimal surface the inference loop needs.
pub trait Tokenizer {
    /// Encode text to token IDs. `add_special` adds BOS if the model has one.
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>>;

    /// Decode one token ID back to its string piece.
    /// Used for streaming output, one token at a time.
    fn decode_single(&self, token: TokenId) -> Result<String>;

    /// True if this token ends the model's reply.
    fn is_stop(&self, token: TokenId) -> bool;

    /// Wrap a raw user message in the model's chat framing.
    fn format_prompt(&self, user_message: &str) -> String;
}

/// Default implementation backed by shimmytok (reads vocab + merges
/// directly from the GGUF, ~100% llama.cpp parity).
pub struct MuseTokenizer {
    inner: ShimmyTokenizer,
    eos: TokenId,
    /// `<|eot|>`, which ends a chat turn (`eos` only ends the document).
    eot: TokenId,
    /// `<|eom|>`, which ends one message of a turn. Only one is wanted.
    eom: TokenId,
}

impl MuseTokenizer {
    /// `gguf_header` is the GGUF file up to the start of its tensor data.
    pub fn load(gguf_header: &[u8]) -> Result<Self> {
        let inner = ShimmyTokenizer::from_reader(&with_known_pre_tokenizer(gguf_header)[..])
            .context("load tokenizer from GGUF header")?;
        let eos = inner.eos_token();
        let special = |text: &str| -> Result<TokenId> {
            match inner
                .encode_with_options(text, &EncodeOptions::with_parse_special(false, true))?[..]
            {
                [id] => Ok(id),
                _ => anyhow::bail!("{text} is not a special token in this model"),
            }
        };
        let (eot, eom) = (special("<|eot|>")?, special("<|eom|>")?);
        Ok(Self {
            inner,
            eos,
            eot,
            eom,
        })
    }
}

/// The model declares the `inkling2` pre-tokenizer, which shimmytok doesn't know
/// and would silently replace with its default splitting rules. llama.cpp maps it
/// to the GPT-4o rules, so rename it to shimmytok's name for those.
fn with_known_pre_tokenizer(header: &[u8]) -> Vec<u8> {
    const STRING: u32 = 8; // GGUF value type
    let entry = |value: &str| {
        let mut e = b"tokenizer.ggml.pre".to_vec();
        e.extend(STRING.to_le_bytes());
        e.extend((value.len() as u64).to_le_bytes());
        e.extend(value.as_bytes());
        e
    };
    let (old, new) = (entry("inkling2"), entry("gpt-4o"));
    match header.windows(old.len()).position(|w| w == old) {
        Some(at) => [&header[..at], &new, &header[at + old.len()..]].concat(),
        None => header.to_vec(),
    }
}

impl Tokenizer for MuseTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        self.inner
            // parse_special: chat markers in the prompt must become their single
            // control-token IDs, not be split into plain text.
            .encode_with_options(text, &EncodeOptions::with_parse_special(add_special, true))
            .context("tokenizer encode failed")
    }

    fn decode_single(&self, token: TokenId) -> Result<String> {
        self.inner
            .decode_single(token, false)
            .context("tokenizer decode_single failed")
    }

    fn is_stop(&self, token: TokenId) -> bool {
        token == self.eos || token == self.eot || token == self.eom
    }

    fn format_prompt(&self, user_message: &str) -> String {
        // Hand-rendered from the GGUF's chat template (no tools, reasoning
        // effort "low" = 8). BOS is added by `encode`. As in the template,
        // "<|" is broken up so user text cannot form control tokens.
        // The reply is opened as a message to the user, which skips the private
        // reasoning ("to=self") the model would otherwise write first.
        let user_message = user_message.replace("<|", "< |");
        format!(
            "<|start|>system<|message|>{SYSTEM_PROMPT}<|eot|><|start|>user<|message|>{user_message}<|eot|><|start|>assistant to=user<|message|>"
        )
    }
}

const SYSTEM_PROMPT: &str = r#"You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Reasoning strength: 8.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user"."#;
