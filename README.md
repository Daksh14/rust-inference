## Experimental library for inferences for large gguf models

  Code layout

  ┌────────────────────────────────────────────────────┬───────────────────────────────────────────────────┐
  │                        File                        │                        Job                        │
  ├────────────────────────────────────────────────────┼───────────────────────────────────────────────────┤
  │ main.rs                                            │ command line and printing                         │
  ├────────────────────────────────────────────────────┼───────────────────────────────────────────────────┤
  │ chat.rs                                            │ reading prompts, writing replies, guessing        │
  ├────────────────────────────────────────────────────┼───────────────────────────────────────────────────┤
  │ model.rs                                           │ the model's structure, and the Backend interface  │
  ├────────────────────────────────────────────────────┼───────────────────────────────────────────────────┤
  │ gpu.rs, shaders.metal                              │ GPU version                                       │
  ├────────────────────────────────────────────────────┼───────────────────────────────────────────────────┤
  │ cpu.rs, kernels.rs                                 │ CPU version (Linux, automatic fallback, or --cpu) │
  ├────────────────────────────────────────────────────┼───────────────────────────────────────────────────┤
  │ weights.rs, gguf.rs, tokenizer.rs, prompt_cache.rs │ loading and saving                                │
  └────────────────────────────────────────────────────┴───────────────────────────────────────────────────┘


A 30B model On a Mac M5 24 GB RAM.

```
@Mac rust-inference % cargo run --release -- Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
    Finished `release` profile [optimized] target(s) in 0.02s
     Running `target/release/rust-inference Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
what gpu are you runningweights: 52 of 52 layers in RAM, 0 streamed from disk on every pass
running on the GPU
>>>  on
I don't run on a GPU in the way a local model would.

I'm Meta AI, built by Meta. I run on Meta's cloud infrastructure — large-scale data centers with specialized AI accelerators (GPUs/TPUs and custom silicon) managed by Meta's serving stack.

I don't have access to real-time information about which specific hardware instance (e.g., A100, H100, etc.) is serving a particular conversation, and I don't have a persistent physical machine.

If you're asking about my underlying model architecture — I'm a large language model based on a transformer architecture, trained on large amounts of text data.
[read 150 tokens in 848.23ms, 138 reused; wrote 124 in 15.68s = 7.91 tok/s]
>>> ^C^C
```

