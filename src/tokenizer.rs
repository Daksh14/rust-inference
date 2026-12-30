//! Tokenizer abstraction for Muse Glimmer.
//!
//! The inference loop talks to `Tokenizer` (the trait), never to a concrete type.
//!
//! `MuseTokenizer` is a byte-level BPE read straight from the GGUF header. It keeps
//! only what encoding and decoding need: the bytes of every token, and a table from
//! pairs of token IDs to the merged token.

use crate::gguf::{ARRAY, BOOL, I32, Reader, STRING, U32};
use crate::tools;
use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use regex::Regex;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub type TokenId = u32;

/// Minimal surface the inference loop needs.
pub trait Tokenizer {
    /// Encode text to token IDs. `add_special` adds BOS if the model has one.
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>>;

    /// Decode one token ID back to its string piece.
    /// Used for streaming output, one token at a time.
    fn decode_single(&self, token: TokenId) -> Result<String>;

    /// Decode consecutive tokens, which may share characters.
    fn decode(&self, tokens: &[TokenId]) -> Result<String>;

    /// True if this token ends a message of the model.
    fn is_stop(&self, token: TokenId) -> bool;

    /// True if this token ends the model's turn, not just one message of it.
    fn ends_turn(&self, token: TokenId) -> bool;

    /// True if this token separates a message's header from its text.
    fn ends_header(&self, token: TokenId) -> bool;

    /// Wrap a raw user message in the model's chat framing. With `tools`, the model
    /// chooses who its reply is to, so that starts with a header.
    fn format_prompt(&self, user_message: &str, tools: bool) -> String;

    /// Wrap the output of a tool in the model's chat framing.
    fn format_tool_output(&self, tool: &str, output: &str) -> String;
}

/// The GPT-4o splitting rules, which the model's `inkling2` pre-tokenizer stands for
/// (llama.cpp maps it to the same ones), in a form that needs no lookaround and so
/// runs in linear time. The original ends in `\s+(?!\S)|\s+`: `split` does that part.
const SPLIT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{L}&&[^a-z]]*[\p{L}&&[^A-Z]]+(?:'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD]))?",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}&&[^a-z]]+[\p{L}&&[^A-Z]]*(?:'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD]))?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+",
);

/// GGUF token types that are matched in text as a whole.
const SPECIAL_TYPES: [i32; 3] = [2, 3, 4]; // unknown, control, user-defined

/// A piece of text that is no token, and gets encoded byte by byte.
const NO_TOKEN: TokenId = TokenId::MAX;

pub struct MuseTokenizer {
    pieces: Pieces,
    merges: Merges,
    /// Token of every single byte.
    bytes: [TokenId; 256],
    split: Regex,
    /// Finds special tokens, the longest one at each position.
    special: AhoCorasick,
    /// Token of every pattern in `special`.
    special_ids: Vec<TokenId>,
    /// Tokens to put around a text, if the model wants them.
    add_bos: Option<TokenId>,
    add_eos: Option<TokenId>,
    eos: TokenId,
    /// `<|eot|>`, which ends a chat turn (`eos` only ends the document).
    eot: TokenId,
    /// `<|eom|>`, which ends one message of a turn.
    eom: TokenId,
    /// `<|message|>`, which starts the text of a message.
    message: TokenId,
}

/// The bytes of every token, back to back.
struct Pieces {
    bytes: Vec<u8>,
    /// Where each token starts, and the end of the last one.
    starts: Vec<u32>,
}

impl Pieces {
    fn get(&self, token: TokenId) -> Option<&[u8]> {
        let i = token as usize;
        let (start, end) = (self.starts.get(i)?, self.starts.get(i + 1)?);
        Some(&self.bytes[*start as usize..*end as usize])
    }
}

/// Hash table from a pair of tokens to the rank of their merge and the merged token.
struct Merges {
    slots: Vec<Merge>,
    shift: u32,
}

#[derive(Clone, Copy)]
struct Merge {
    pair: (TokenId, TokenId),
    rank: u32,
    token: TokenId,
}

impl Merge {
    const NONE: Self = Self {
        pair: (NO_TOKEN, NO_TOKEN),
        rank: u32::MAX,
        token: NO_TOKEN,
    };
}

impl Merges {
    fn new(n: usize) -> Self {
        let size = (n * 4 / 3 + 1).next_power_of_two().max(2);
        Self {
            slots: vec![Merge::NONE; size],
            shift: 64 - size.trailing_zeros(),
        }
    }

    /// The slot that has the pair, or else the one to put it in.
    #[inline]
    fn slot(&self, pair: (TokenId, TokenId)) -> usize {
        let key = (pair.0 as u64) << 32 | pair.1 as u64;
        let mut i = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize;
        while self.slots[i].pair != pair && self.slots[i].rank != u32::MAX {
            i = (i + 1) & (self.slots.len() - 1);
        }
        i
    }

    /// The merge of a pair. Without one, its rank is `u32::MAX`.
    #[inline]
    fn get(&self, left: TokenId, right: TokenId) -> Merge {
        self.slots[self.slot((left, right))]
    }
}

/// Hash table from the text of a token, as written in the GGUF, to its ID. Only needed
/// to resolve the merges, which the GGUF stores as text.
struct Vocab<'a> {
    tokens: &'a [&'a [u8]],
    /// Upper half of the hash, and the token.
    slots: Vec<(u32, TokenId)>,
}

impl<'a> Vocab<'a> {
    /// Hash of `text` following a text of hash `h`: `hash(hash(0, a), b)` is the hash
    /// of `a` and `b` joined.
    #[inline(always)]
    fn hash(h: u64, text: &[u8]) -> u64 {
        text.iter().fold(h, |h, &b| {
            (h ^ b as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29)
        })
    }

    fn new(tokens: &'a [&'a [u8]]) -> Self {
        let size = (2 * tokens.len() + 1).next_power_of_two();
        let mut slots = vec![(0, NO_TOKEN); size];
        for (id, token) in tokens.iter().enumerate() {
            let h = Self::hash(0, token);
            let mut i = h as usize & (size - 1);
            while slots[i].1 != NO_TOKEN {
                i = (i + 1) & (size - 1);
            }
            slots[i] = ((h >> 32) as u32, id as TokenId);
        }
        Self { tokens, slots }
    }

    /// The token whose text has hash `h` and satisfies `is`.
    #[inline(always)]
    fn find(&self, h: u64, is: impl Fn(&[u8]) -> bool) -> Option<TokenId> {
        let mut i = h as usize & (self.slots.len() - 1);
        loop {
            let (hash, id) = self.slots[i];
            if id == NO_TOKEN {
                return None;
            }
            if hash == (h >> 32) as u32 && is(self.tokens[id as usize]) {
                return Some(id);
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }

    fn get(&self, text: &[u8]) -> Option<TokenId> {
        self.find(Self::hash(0, text), |t| t == text)
    }

    /// The tokens of a merge rule ("left right"), and the merged one.
    fn merge(&self, rule: &[u8]) -> Option<((TokenId, TokenId), TokenId)> {
        let space = rule.iter().position(|&b| b == b' ')?;
        let (left, right) = (&rule[..space], &rule[space + 1..]);
        let h = Self::hash(0, left);
        let left_id = self.find(h, |t| t == left)?;
        let right_id = self.get(right)?;
        let joined = self.find(Self::hash(h, right), |t| {
            t.len() == left.len() + right.len() && t.starts_with(left) && t.ends_with(right)
        });
        Some(((left_id, right_id), joined.unwrap_or(NO_TOKEN)))
    }
}

/// The character that stands for a byte in the GGUF's token texts (GPT-2's scheme):
/// itself if printable, or else the next one from U+0100.
fn byte_chars() -> [char; 256] {
    let mut next = 0x100;
    std::array::from_fn(|b| {
        let c = match b {
            0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => b as u32,
            _ => {
                next += 1;
                next - 1
            }
        };
        char::from_u32(c).expect("below the surrogates")
    })
}

/// The parts of the GGUF's metadata that describe the tokenizer.
#[derive(Default)]
struct Metadata<'a> {
    model: &'a str,
    pre: &'a str,
    tokens: Vec<&'a [u8]>,
    types: &'a [u8],
    merges: Vec<&'a [u8]>,
    bos: Option<TokenId>,
    eos: Option<TokenId>,
    /// All tokens with a role, `bos` and `eos` included.
    roles: Vec<TokenId>,
    add_bos: bool,
    add_eos: bool,
}

impl<'a> Metadata<'a> {
    fn read(header: &'a [u8]) -> Result<Self> {
        let (mut r, _, entries) = Reader::open(header)?;
        let mut m = Self::default();
        for _ in 0..entries {
            let key = r.str()?;
            let ty = r.u32()?;
            let Some(key) = key.strip_prefix("tokenizer.ggml.") else {
                r.skip_value(ty)?;
                continue;
            };
            match (key, ty) {
                ("model", STRING) => m.model = r.str()?,
                ("pre", STRING) => m.pre = r.str()?,
                ("tokens", ARRAY) => m.tokens = Self::strings(&mut r)?,
                ("merges", ARRAY) => m.merges = Self::strings(&mut r)?,
                ("token_type", ARRAY) => {
                    ensure!(r.u32()? == I32, "token types are not i32");
                    let n = r.len()?;
                    m.types = r.take(n.checked_mul(4).context("too many token types")?)?;
                }
                ("add_bos_token", BOOL) => m.add_bos = r.take(1)?[0] != 0,
                ("add_eos_token", BOOL) => m.add_eos = r.take(1)?[0] != 0,
                (key, U32) if key.ends_with("_token_id") => {
                    let id = r.u32()?;
                    match key {
                        "bos_token_id" => m.bos = Some(id),
                        "eos_token_id" => m.eos = Some(id),
                        _ => {}
                    }
                    m.roles.push(id);
                }
                _ => r.skip_value(ty)?,
            }
        }
        Ok(m)
    }

    fn strings(r: &mut Reader<'a>) -> Result<Vec<&'a [u8]>> {
        ensure!(r.u32()? == STRING, "expected an array of strings");
        let n = r.len()?;
        let mut strings = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            strings.push(r.bytes()?);
        }
        Ok(strings)
    }
}

impl MuseTokenizer {
    pub fn load_folder(folder: &std::path::Path) -> Result<Self> {
        let path = folder.join("tokenizer.json");
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let vocab = json["model"]["vocab"]
            .as_object()
            .context("tokenizer vocab missing")?;
        let added = json["added_tokens"]
            .as_array()
            .context("added tokens missing")?;
        let max_added = added
            .iter()
            .filter_map(|token| token["id"].as_u64())
            .max()
            .unwrap_or(0) as usize;
        let mut tokens = vec![String::new(); vocab.len().max(max_added + 1)];
        for (text, id) in vocab {
            let id = id.as_u64().context("invalid tokenizer token id")? as usize;
            ensure!(id < tokens.len(), "tokenizer vocab ids are not dense");
            tokens[id] = text.clone();
        }
        for item in added {
            let Some(id) = item["id"].as_u64().map(|id| id as usize) else {
                continue;
            };
            if let Some(content) = item["content"].as_str() {
                if tokens[id].is_empty() {
                    tokens[id] = content.to_owned();
                }
            }
        }
        ensure!(
            tokens.iter().all(|token| !token.is_empty()),
            "tokenizer vocab has an empty id"
        );
        let token_bytes: Vec<&[u8]> = tokens.iter().map(|token| token.as_bytes()).collect();
        let merges_json = json["model"]["merges"]
            .as_array()
            .context("tokenizer merges missing")?;
        let merge_text: Vec<String> = merges_json
            .iter()
            .map(|merge| {
                if let Some(pair) = merge.as_array() {
                    ensure!(pair.len() == 2, "invalid tokenizer merge pair");
                    Ok(format!(
                        "{} {}",
                        pair[0].as_str().context("invalid merge token")?,
                        pair[1].as_str().context("invalid merge token")?
                    ))
                } else {
                    Ok(merge
                        .as_str()
                        .context("invalid tokenizer merge")?
                        .to_owned())
                }
            })
            .collect::<Result<_>>()?;
        let merge_bytes: Vec<&[u8]> = merge_text.iter().map(|merge| merge.as_bytes()).collect();
        let special: Vec<u32> = added
            .iter()
            .filter(|token| token["special"].as_bool() == Some(true))
            .filter_map(|token| token["id"].as_u64().map(|id| id as u32))
            .collect();
        let mut types = vec![1i32; tokens.len()];
        for &id in &special {
            if let Some(ty) = types.get_mut(id as usize) {
                *ty = 3;
            }
        }
        let types: Vec<u8> = types.into_iter().flat_map(i32::to_le_bytes).collect();
        let bos = json["added_tokens"]
            .as_array()
            .and_then(|items| items.iter().find(|t| t["content"] == "<|begin_of_text|>"))
            .and_then(|token| token["id"].as_u64())
            .context("BOS token missing")? as u32;
        let eos = json["added_tokens"]
            .as_array()
            .and_then(|items| items.iter().find(|t| t["content"] == "<|end_of_text|>"))
            .and_then(|token| token["id"].as_u64())
            .context("EOS token missing")? as u32;
        Self::from_metadata(Metadata {
            model: "gpt2",
            pre: "inkling2",
            tokens: token_bytes,
            types: &types,
            merges: merge_bytes,
            bos: Some(bos),
            eos: Some(eos),
            roles: special,
            add_bos: true,
            add_eos: false,
        })
        .context("load tokenizer JSON")
    }

    /// `gguf_header` is the GGUF file up to the start of its tensor data.
    pub fn load(gguf_header: &[u8]) -> Result<Self> {
        Self::from_metadata(Metadata::read(gguf_header)?).context("load tokenizer from GGUF header")
    }

    fn from_metadata(m: Metadata) -> Result<Self> {
        ensure!(m.model == "gpt2", "unsupported tokenizer {:?}", m.model);
        ensure!(
            ["inkling2", "gpt-4o", "llama4"].contains(&m.pre),
            "unsupported pre-tokenizer {:?}",
            m.pre
        );
        ensure!(!m.tokens.is_empty(), "no vocabulary");
        let types = m.types.as_chunks::<4>().0;
        ensure!(
            types.len() == m.tokens.len(),
            "token types do not match the vocabulary"
        );

        let vocab = Vocab::new(&m.tokens);
        let byte_chars = byte_chars();
        // Looking up the merges misses the cache most of the time, so split it up.
        let resolved: Vec<_> = m
            .merges
            .par_iter()
            .with_min_len(4096)
            .map(|rule| vocab.merge(rule))
            .collect();
        let mut merges = Merges::new(resolved.len());
        for (rank, rule) in resolved.into_iter().enumerate() {
            let (pair, token) = rule.with_context(|| format!("merge {rank} has unknown tokens"))?;
            let slot = merges.slot(pair);
            merges.slots[slot] = Merge {
                pair,
                rank: rank as u32,
                token,
            };
        }

        let mut bytes = [NO_TOKEN; 256];
        for (b, c) in byte_chars.iter().enumerate() {
            bytes[b] = vocab
                .get(c.encode_utf8(&mut [0; 4]).as_bytes())
                .with_context(|| format!("no token for byte {b}"))?;
        }

        // By type, or by role: an end-of-text token may be typed as normal text.
        let is_special = |id: usize| {
            SPECIAL_TYPES.contains(&i32::from_le_bytes(types[id]))
                || m.roles.contains(&(id as TokenId))
        };
        let special_ids: Vec<TokenId> = (0..m.tokens.len())
            .filter(|&id| is_special(id) && !m.tokens[id].is_empty())
            .map(|id| id as TokenId)
            .collect();
        let special = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(special_ids.iter().map(|&id| m.tokens[id as usize]))?;

        let token = |text: &str| match vocab.get(text.as_bytes()) {
            Some(id) if is_special(id as usize) => Ok(id),
            _ => bail!("{text} is not a special token in this model"),
        };
        let eos = m.eos.context("no end-of-text token")?;
        Ok(Self {
            pieces: decode_pieces(&m.tokens, &byte_chars)?,
            merges,
            bytes,
            split: Regex::new(SPLIT)?,
            special,
            special_ids,
            add_bos: m.bos.filter(|_| m.add_bos),
            add_eos: m.add_eos.then_some(eos),
            eos,
            eot: token("<|eot|>")?,
            eom: token("<|eom|>")?,
            message: token("<|message|>")?,
        })
    }

    /// Encode text without special tokens.
    fn encode_text(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<TokenId>) {
        let mut at = 0;
        while let Some(m) = self.split.find_at(text, at) {
            let mut end = m.end();
            // `\s+(?!\S)`: leave the last space to the word after it, if there is
            // another one before. Only the last alternative of `SPLIT` matches space
            // that does not end in a newline.
            let last = m.as_str().chars().next_back();
            if let Some(last) = last.filter(|c| c.is_whitespace() && !matches!(c, '\r' | '\n'))
                && end < text.len()
                && m.len() > last.len_utf8()
            {
                end -= last.len_utf8();
            }
            self.encode_word(&text.as_bytes()[m.start()..end], scratch, out);
            at = end;
        }
    }

    /// Merge the bytes of a word: always the pair of the lowest rank, and the leftmost
    /// of equal ones.
    fn encode_word(&self, word: &[u8], scratch: &mut Scratch, out: &mut Vec<TokenId>) {
        /// Longest word to search in full for every merge.
        const SHORT: usize = 64;
        if let [byte] = word {
            out.push(self.bytes[*byte as usize]);
            return;
        }
        if word.len() > SHORT {
            return self.encode_long_word(word, scratch, out);
        }
        // Current tokens, and for each its merge with the next one.
        let mut tokens = [(NO_TOKEN, Merge::NONE); SHORT];
        let mut n = word.len();
        for (t, b) in tokens.iter_mut().zip(word) {
            t.0 = self.bytes[*b as usize];
        }
        for i in 0..n - 1 {
            tokens[i].1 = self.merges.get(tokens[i].0, tokens[i + 1].0);
        }
        while n > 1 {
            // The first of the lowest ones.
            let ranks = tokens[..n - 1].iter().enumerate();
            let (i, rank) = ranks.fold((0, u32::MAX), |best, (i, t)| {
                if t.1.rank < best.1 {
                    (i, t.1.rank)
                } else {
                    best
                }
            });
            if rank == u32::MAX {
                break;
            }
            if tokens[i].1.token == NO_TOKEN {
                // A merge into something that is no token: rare enough for one slow path.
                return self.encode_long_word(word, scratch, out);
            }
            tokens[i].0 = tokens[i].1.token;
            tokens.copy_within(i + 2..n, i + 1);
            n -= 1;
            tokens[i].1 = match i + 1 < n {
                true => self.merges.get(tokens[i].0, tokens[i + 1].0),
                false => Merge::NONE,
            };
            if i > 0 {
                tokens[i - 1].1 = self.merges.get(tokens[i - 1].0, tokens[i].0);
            }
        }
        out.extend(tokens[..n].iter().map(|t| t.0));
    }

    /// `encode_word` in O(n log n), with a heap of possible merges.
    fn encode_long_word(&self, word: &[u8], scratch: &mut Scratch, out: &mut Vec<TokenId>) {
        let Scratch { symbols, heap } = scratch;
        symbols.clear();
        heap.clear();
        let n = word.len();
        symbols.extend(word.iter().enumerate().map(|(i, b)| Symbol {
            token: self.bytes[*b as usize],
            prev: i.wrapping_sub(1),
            next: i + 1,
        }));
        let merge = |symbols: &[Symbol], left: usize| {
            let (s, next) = (&symbols[left], symbols.get(symbols[left].next)?);
            if s.token == NO_TOKEN || next.token == NO_TOKEN {
                return None;
            }
            let merge = self.merges.get(s.token, next.token);
            (merge.rank != u32::MAX).then_some(merge)
        };
        let push = |heap: &mut BinaryHeap<_>, symbols: &[Symbol], left: usize| {
            if let Some(merge) = merge(symbols, left) {
                heap.push(Reverse((merge.rank, left)));
            }
        };
        (0..n - 1).for_each(|i| push(heap, symbols, i));
        while let Some(Reverse((rank, left))) = heap.pop() {
            // Outdated if either side was merged since: then the pair at `left` has
            // another rank, or `left` itself is gone.
            if symbols[left].next == GONE {
                continue;
            }
            let Some(merge) = merge(symbols, left).filter(|m| m.rank == rank) else {
                continue;
            };
            let right = symbols[left].next;
            let next = symbols[right].next;
            symbols[left].token = merge.token;
            symbols[left].next = next;
            symbols[right].next = GONE;
            if next < n {
                symbols[next].prev = left;
            }
            push(heap, symbols, left);
            let prev = symbols[left].prev;
            if prev < n {
                push(heap, symbols, prev);
            }
        }
        let mut i = 0;
        while i < n {
            let Symbol { token, next, .. } = symbols[i];
            match token {
                NO_TOKEN => out.extend(word[i..next].iter().map(|b| self.bytes[*b as usize])),
                token => out.push(token),
            }
            i = next;
        }
    }
}

/// Buffers of `encode_long_word`, kept between words.
#[derive(Default)]
struct Scratch {
    symbols: Vec<Symbol>,
    heap: BinaryHeap<Reverse<(u32, usize)>>,
}

/// Part of a word, by the position of its first byte. `prev` and `next` are the
/// neighbors, out of bounds at the ends.
struct Symbol {
    token: TokenId,
    prev: usize,
    next: usize,
}

/// `next` of a symbol that was merged into the one before it.
const GONE: usize = usize::MAX;

/// Turn token texts into the bytes they stand for.
fn decode_pieces(tokens: &[&[u8]], byte_chars: &[char; 256]) -> Result<Pieces> {
    // All characters that stand for bytes are below U+0144.
    let mut bytes_of = [None; 0x144];
    for (b, c) in byte_chars.iter().enumerate() {
        bytes_of[*c as usize] = Some(b as u8);
    }
    let mut pieces = Pieces {
        bytes: Vec::with_capacity(tokens.iter().map(|t| t.len()).sum()),
        starts: Vec::with_capacity(tokens.len() + 1),
    };
    pieces.starts.push(0);
    for token in tokens {
        let chars = std::str::from_utf8(token)?.chars();
        let bytes = chars.filter_map(|c| *bytes_of.get(c as usize)?);
        pieces.bytes.extend(bytes);
        pieces.starts.push(pieces.bytes.len().try_into()?);
    }
    pieces.bytes.shrink_to_fit();
    Ok(pieces)
}

impl Tokenizer for MuseTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if add_special {
            out.extend(self.add_bos);
        }
        // Chat markers in the prompt must become their single control-token IDs, not
        // be split into plain text.
        let mut start = 0;
        let mut scratch = Scratch::default();
        for m in self.special.find_iter(text) {
            self.encode_text(&text[start..m.start()], &mut scratch, &mut out);
            out.push(self.special_ids[m.pattern()]);
            start = m.end();
        }
        self.encode_text(&text[start..], &mut scratch, &mut out);
        if add_special {
            out.extend(self.add_eos);
        }
        Ok(out)
    }

    fn decode_single(&self, token: TokenId) -> Result<String> {
        self.decode(&[token])
    }

    fn decode(&self, tokens: &[TokenId]) -> Result<String> {
        let mut bytes = Vec::with_capacity(4 * tokens.len());
        for &token in tokens {
            let piece = self.pieces.get(token);
            bytes.extend_from_slice(piece.with_context(|| format!("no token {token}"))?);
        }
        Ok(String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn is_stop(&self, token: TokenId) -> bool {
        self.ends_turn(token) || token == self.eom
    }

    fn ends_turn(&self, token: TokenId) -> bool {
        token == self.eos || token == self.eot
    }

    fn ends_header(&self, token: TokenId) -> bool {
        token == self.message
    }

    fn format_prompt(&self, user_message: &str, tools: bool) -> String {
        // Hand-rendered from the GGUF's chat template (reasoning
        // effort "low" = 8). BOS is added by `encode`. As in the template,
        // "<|" is broken up so user text cannot form control tokens.
        // Without tools, the reply is opened as a message to the user, which skips
        // the private reasoning ("to=self") the model would otherwise write first.
        let user_message = escape(user_message);
        let system = system_prompt(tools);
        let to = if tools { "" } else { " to=user<|message|>" };
        format!(
            "<|start|>system<|message|>{system}<|eot|><|start|>user<|message|>{user_message}<|eot|><|start|>assistant{to}"
        )
    }

    fn format_tool_output(&self, tool: &str, output: &str) -> String {
        let output = escape(output);
        format!(
            "<|start|>tool {tool}<|message|><tool_output name=\"{tool}\">\n{output}\n</tool_output><|eot|>"
        )
    }
}

/// Break up "<|", so that text from outside cannot form control tokens.
fn escape(text: &str) -> String {
    text.replace("<|", "< |")
}

fn system_prompt(tools: bool) -> String {
    let (definitions, tool, names) = if tools {
        (
            format!("{}\n\n", tools::DEFINITIONS),
            "- \"tool\" or \"[tool name]\": the name of the tool to call.\n",
            "\"[func_name] (e.g., read_file)\", ",
        )
    } else {
        Default::default()
    };
    format!(
        r#"You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

{definitions}Reasoning strength: 8.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
{tool}- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", {names}"user"."#
    )
}
