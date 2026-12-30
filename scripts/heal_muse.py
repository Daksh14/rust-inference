#!/usr/bin/env python3
"""Run KVBits healing for a local Muse Glimmer BF16 checkpoint and fold it.

The optimizer keeps Muse weights frozen and trains KVBits E/D through a Muse
text-model adapter. It writes frame.pt, the healed pair, and a folded runtime
codec .pt under --output. The upstream heal.py implementation uses float64
PCA/ridge initialization and needs the full BF16 model plus training state in
memory; use a CUDA/CPU host with at least model_size + 16 GiB available.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import types


def available_bytes(device: str, torch) -> int:
    if device.startswith("cuda"):
        return int(torch.cuda.mem_get_info(torch.device(device))[0])
    if device == "mps":
        return int(torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory())
    pages = os.sysconf("SC_AVPHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    return int(pages * page_size)


def muse_forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                 cache=None, **kwargs):
    import torch
    import torch.nn.functional as F

    state = self.kv
    if cache is not None:
        raise RuntimeError("Muse KVBits healing runs calibration passes without a Transformers cache")
    batch, seq, _ = hidden_states.shape
    d = self.head_dim
    q = self.q_proj(hidden_states).view(batch, seq, -1, d).transpose(1, 2)
    k = self.k_proj(hidden_states).view(batch, seq, -1, d).transpose(1, 2)
    v = self.v_proj(hidden_states).view(batch, seq, -1, d).transpose(1, 2)
    q = self.qk_norm(q) * self.qk_scale_factor
    k = self.qk_norm(k)
    if position_embeddings is not None:
        cos, sin = position_embeddings
        half = d // 2
        q1, q2 = q[..., :half], q[..., half:]
        k1, k2 = k[..., :half], k[..., half:]
        q = torch.cat((q1 * cos[..., :half].unsqueeze(1) - q2 * sin[..., :half].unsqueeze(1),
                       q2 * cos[..., half:].unsqueeze(1) + q1 * sin[..., half:].unsqueeze(1)), dim=-1)
        k = torch.cat((k1 * cos[..., :half].unsqueeze(1) - k2 * sin[..., :half].unsqueeze(1),
                       k2 * cos[..., half:].unsqueeze(1) + k1 * sin[..., half:].unsqueeze(1)), dim=-1)

    if state.capture is not None:
        state.capture(self.layer_idx, q, k, v)
    if state.stop:
        from kvbits.common import Stop
        raise Stop

    if state.codec is not None:
        kh, vh = state.codec(k, v)
        window = state.codec.window
        positions = torch.arange(seq, device=q.device)
        old_allowed = positions[None, :] <= positions[:, None] - window
        exact_allowed = (positions[None, :] <= positions[:, None]) & (positions[None, :] > positions[:, None] - window)
        mask = torch.cat((old_allowed, exact_allowed), dim=-1)[None, None]
        keys = torch.cat((kh, k), dim=2)
        values = torch.cat((vh, v), dim=2)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, enable_gqa=True)
    elif self.is_local_attention:
        positions = torch.arange(seq, device=q.device)
        window = int(self.sliding_window)
        mask = ((positions[None, :] <= positions[:, None]) &
                (positions[None, :] > positions[:, None] - window))[None, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    out = out.transpose(1, 2).reshape(batch, seq, -1)
    out = out * torch.sigmoid(self.gate_proj(hidden_states))
    return self.o_proj(out), None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvbits-root", required=True, help="KVBits source checkout")
    parser.add_argument("--model", required=True, help="local Muse Glimmer BF16 model folder")
    parser.add_argument("--output", required=True, help="output directory for frame, healer, and folded codec")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sequence-length", type=int, default=8192)
    parser.add_argument("--max-position", type=int, default=32768)
    parser.add_argument("--rank", type=int, default=768)
    parser.add_argument("--layer-rank", type=int, default=512)
    parser.add_argument("--global-vars", type=int, default=256)
    parser.add_argument("--levels", type=int, default=16)
    parser.add_argument("--sinks", type=int, default=32)
    parser.add_argument("--window", type=int, default=992)
    parser.add_argument("--name", default="muse-glimmer-1.5-30b-r768")
    args = parser.parse_args()

    model_dir = Path(args.model).expanduser().resolve()
    root = Path(args.kvbits_root).expanduser().resolve()
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        parser.error(f"missing {index_path}")
    if not (root / "kvbits" / "heal.py").is_file():
        parser.error(f"{root} does not contain kvbits/heal.py")
    index = json.loads(index_path.read_text())
    weight_bytes = int(index["metadata"]["total_size"])
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text())
    text_config = config.get("text_config", {})
    expected = {
        "num_hidden_layers": 52,
        "hidden_size": 6656,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
    }
    wrong = {key: text_config.get(key) for key, value in expected.items()
             if text_config.get(key) != value}
    if config.get("model_type") != "muse_glimmer" or wrong:
        parser.error(f"expected Muse Glimmer 1.5-30B text config {expected}; got model_type={config.get('model_type')!r}, mismatches={wrong}")

    import torch
    try:
        import accelerate  # noqa: F401 - required by low-memory Transformers loading
        from datasets import load_dataset  # noqa: F401 - calibration corpus fallback
    except ImportError as exc:
        parser.error(f"missing {exc.name}; install dependencies with `python -m pip install -r requirements-kvbits.txt`")
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = "cuda:0" if args.device == "cuda" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was selected but PyTorch reports no CUDA device")
    if device == "mps":
        parser.error("KVBits heal.py uses float64 PCA/ridge operations unsupported by MPS; train on CUDA or CPU, then run the folded .pt on M5 Metal")
    free_bytes = available_bytes(device, torch)
    if free_bytes < weight_bytes + 16 * 1024**3:
        need = (weight_bytes + 16 * 1024**3) / 1024**3
        have = free_bytes / 1024**3
        parser.error(f"Muse healing needs about {need:.1f} GiB free for frozen BF16 weights and training state; {device} reports {have:.1f} GiB")
    if args.steps < 1 or args.rank % 2 or args.layer_rank % 2 or args.global_vars % 64:
        parser.error("steps must be positive; rank and layer-rank even; global-vars aligned to 64")
    if args.rank != 768 or args.layer_rank != 512 or args.global_vars != 256:
        parser.error("Muse runtime currently uses KVBits rank=768, layer-rank=512, global-vars=256")

    sys.path.insert(0, str(root))
    os.environ["KVBITS_MODEL"] = str(model_dir)
    import kvbits.common as common

    common.DEV = torch.device(device)
    common.CACHE = str(Path(args.output).expanduser().resolve() / "cache")
    common.RESULTS = str(Path(args.output).expanduser().resolve() / "results")
    Path(common.CACHE).mkdir(parents=True, exist_ok=True)
    Path(common.RESULTS).mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import kvbits.heal as heal

    class MuseTextAdapter:
        def __init__(self, model):
            self.outer = model
            self.model = model.model.language_model
            self.config = model.config.text_config
            self.lm_head = model.lm_head

    def states(model):
        return [layer.self_attn.kv for layer in model.model.layers]

    def load_model():
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True,
            device_map={"": torch.device(device)}, attn_implementation="eager",
            local_files_only=True,
        ).eval().requires_grad_(False)
        adapter = MuseTextAdapter(model)
        for layer in adapter.model.layers:
            attention = layer.self_attn
            attention.kv = common.AttnState()
            attention.forward = types.MethodType(muse_forward, attention)
        return adapter, tokenizer

    def hidden(model, ids, pos, train=False):
        from torch.utils.checkpoint import checkpoint

        text_model = model.model
        x = text_model.embed_tokens(ids)
        rope = text_model.rotary_emb(x, pos[None])
        for index, layer in enumerate(text_model.layers):
            embeddings = rope if model.config.layer_rope_theta[index] else None
            def run_layer(hidden_states, layer=layer, embeddings=embeddings):
                return layer(hidden_states, position_embeddings=embeddings, attention_mask=None)
            x = checkpoint(run_layer, x, use_reentrant=False) if train else run_layer(x)
        return text_model.norm(x)

    heal.load_model = load_model
    heal.states = states
    heal.hidden = hidden
    heal.DEV = torch.device(device)
    heal.CACHE = common.CACHE
    heal.OUT = str(Path(args.output).expanduser().resolve() / "heal")
    heal.RESULTS = common.RESULTS
    heal.T = args.sequence_length
    heal.S_POS = args.max_position
    heal.SINKS = args.sinks
    heal.WINDOW = args.window
    Path(heal.OUT).mkdir(parents=True, exist_ok=True)

    print(f"Muse heal: {model_dir}; device={device}; steps={args.steps}; rank={args.rank}/{args.layer_rank}; output={heal.OUT}", flush=True)
    heal.train(
        args.steps, args.lr, args.steps, args.name, 0,
        r=args.rank, r_layer=args.layer_rank, g_vars=args.global_vars,
        levels=args.levels,
    )

    from kvbits.cache import Codec
    healed_path = Path(heal.OUT) / f"{args.name}.pt"
    frame_path = Path(heal.OUT) / "frame.pt"
    folded_path = Path(args.output).expanduser().resolve() / "muse-kvbits.pt"
    codec = Codec.from_heal(str(frame_path), str(healed_path), H_q=32, device="cpu",
                            sinks=args.sinks, window=args.window)
    codec.save(str(folded_path))
    print(f"wrote Muse frame: {frame_path}", flush=True)
    print(f"wrote Muse healer: {healed_path}", flush=True)
    print(f"wrote folded M5 runtime codec: {folded_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
