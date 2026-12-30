//! KVBits cache sizing helpers for Muse Glimmer's text model.

pub const LAYERS: usize = 52;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const BF16_BYTES: usize = 2;
pub const DEFAULT_RANK: usize = 768;
pub const SINK_TOKENS: usize = 32;
pub const RECENT_TOKENS: usize = 992;
pub const EXACT_TOKENS: usize = SINK_TOKENS + RECENT_TOKENS;
pub const TARGET_BYTES_PER_TOKEN: usize = 2 * 1024;

pub fn bf16_bytes_per_token() -> usize {
    LAYERS * KV_HEADS * HEAD_DIM * 2 * BF16_BYTES
}

pub fn packed_bytes_per_token(rank: usize) -> usize {
    rank.div_ceil(2)
}

pub fn compression_ratio(rank: usize, tokens: usize, exact_tokens: usize) -> f64 {
    let exact = exact_tokens.min(tokens);
    let full = tokens * bf16_bytes_per_token();
    // KVBits keeps a packed code row for every token, including the exact sink
    // and recent window, so add the BF16 window on top of the packed history.
    let coded = tokens * packed_bytes_per_token(rank) + exact * bf16_bytes_per_token();
    if coded == 0 {
        1.0
    } else {
        full as f64 / coded as f64
    }
}

pub fn max_exact_tokens(rank: usize, context: usize, budget_bytes: usize) -> usize {
    if context == 0 {
        return 0;
    }
    let coded = packed_bytes_per_token(rank);
    let full = bf16_bytes_per_token();
    let total_budget = budget_bytes as u128 * context as u128;
    let code_bytes = coded as u128 * context as u128;
    let remaining = total_budget.saturating_sub(code_bytes);
    if remaining < full as u128 {
        return 0;
    }
    (remaining / full as u128).min(context as u128) as usize
}
