//! Reads prompts and generates replies, keeping track of what is in the KV cache.

use crate::model::{Backend, MAX_BATCH, MAX_SEQ};
use crate::prompt_cache::PromptCache;
use anyhow::{Result, ensure};

pub struct Chat {
    backend: Box<dyn Backend>,
    /// Tokens whose keys and values are in the KV cache.
    cached: Vec<u32>,
    /// The start of every prompt, also kept on disk between launches.
    shared: Vec<u32>,
    /// Where to save `shared`, unless that is done.
    unsaved: Option<PromptCache>,
}

impl Chat {
    pub fn new(mut backend: Box<dyn Backend>, shared: Vec<u32>, file: Option<PromptCache>) -> Self {
        let loaded = file.as_ref().is_some_and(|file| file.load(backend.kv()));
        Self {
            backend,
            cached: if loaded { shared.clone() } else { Vec::new() },
            shared,
            unsaved: if loaded { None } else { file },
        }
    }

    /// Process a prompt, except for the start that is already cached. Returns the
    /// first token of the reply and the number of tokens reused.
    pub fn read(&mut self, prompt: &[u32]) -> Result<(u32, usize)> {
        ensure!(
            prompt.len() < MAX_SEQ,
            "prompt too long: {} tokens, max {MAX_SEQ}",
            prompt.len()
        );
        // The last token is always processed, to get its logits.
        let reused = common_prefix(&self.cached, &prompt[..prompt.len() - 1]);
        self.cached.truncate(reused);
        self.backend.truncate_cache(reused);
        let mut next = 0;
        for batch in prompt[reused..].chunks(MAX_BATCH) {
            next = argmax(self.backend.forward(self.cached.len(), batch, 1)?);
            self.cached.extend(batch);
        }
        if self.cached.starts_with(&self.shared)
            && let Some(file) = self.unsaved.take()
            && let Err(e) = file.save(self.backend.kv())
        {
            eprintln!("could not save the prompt cache: {e}");
        }
        Ok((next, reused))
    }

    /// Generate a reply starting with token `next`, until a stop token or until the
    /// KV cache is full. Returns the number of tokens emitted, and the stop token
    /// unless the cache was full.
    pub fn reply(
        &mut self,
        mut next: u32,
        is_stop: impl Fn(u32) -> bool,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<(usize, Option<u32>)> {
        let start = self.cached.len();
        let vocab = self.backend.vocab();
        while self.cached.len() < MAX_SEQ && !is_stop(next) {
            emit(next)?;
            let pos = self.cached.len();
            self.cached.push(next);
            let mut batch = vec![next];
            batch.extend(guess_next(&self.cached, self.backend.guesses()));
            batch.truncate(MAX_SEQ - pos);

            // Keep guesses for as long as they are what the model would have said.
            let logits = self.backend.forward(pos, &batch, batch.len())?;
            let mut answers = logits.chunks_exact(vocab).map(argmax);
            next = answers.next().expect("at least one row of logits");
            for (&guess, after) in batch[1..].iter().zip(answers) {
                if guess != next || is_stop(next) {
                    break;
                }
                emit(guess)?;
                self.cached.push(guess);
                next = after;
            }
        }
        Ok((self.cached.len() - start, is_stop(next).then_some(next)))
    }
}

/// Number of tokens `a` and `b` start with in common.
pub fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

fn argmax(x: &[f32]) -> u32 {
    let best = x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.expect("logits are not empty").0 as u32
}

/// Guess up to `n` tokens after `text`: find the last place where its final tokens
/// (preferably 3, at least 1) occurred before, and propose what followed them.
fn guess_next(text: &[u32], n: usize) -> &[u32] {
    let earlier = &text[..text.len() - 1];
    (1..=3)
        .rev()
        .filter(|&len| len < text.len())
        .find_map(|len| {
            let context = &text[text.len() - len..];
            let at = earlier.windows(len).rposition(|w| w == context)?;
            Some(&text[at + len..(at + len + n).min(text.len())])
        })
        .unwrap_or_default()
}
