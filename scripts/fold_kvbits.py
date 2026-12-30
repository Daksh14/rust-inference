#!/usr/bin/env python3
"""Fold a KVBits heal.py result into the self-contained runtime .pt codec.

Example:
  python scripts/fold_kvbits.py --kvbits-root /path/to/kvbits \
    --frame frame.pt --healed muse-healed.pt --output muse-kvbits.pt \
    --query-heads 32

This step does not train the codec. The frame and healed pair must have been
produced for the same model and layer/head dimensions.
"""

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kvbits-root", required=True, help="KVBits source checkout")
    parser.add_argument("--frame", required=True, help="frame.pt produced for this model")
    parser.add_argument("--healed", required=True, help="heal.py codec checkpoint")
    parser.add_argument("--output", required=True, help="destination folded codec .pt")
    parser.add_argument("--query-heads", required=True, type=int)
    parser.add_argument("--sinks", type=int, default=32)
    parser.add_argument("--window", type=int, default=992)
    args = parser.parse_args()

    root = os.path.abspath(args.kvbits_root)
    if not os.path.isfile(os.path.join(root, "kvbits", "cache.py")):
        parser.error(f"{root} does not contain kvbits/cache.py")
    sys.path.insert(0, root)

    import torch
    from kvbits.cache import Codec

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    codec = Codec.from_heal(
        args.frame,
        args.healed,
        H_q=args.query_heads,
        device=device,
        sinks=args.sinks,
        window=args.window,
    )
    if (codec.num_layers, codec.H_kv, codec.d, codec.H_q) != (52, 2, 128, 32):
        raise SystemExit(
            "codec dimensions do not match Muse Glimmer 1.5-30B "
            f"(got layers={codec.num_layers}, kv_heads={codec.H_kv}, "
            f"head_dim={codec.d}, query_heads={codec.H_q})"
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    codec.save(args.output)
    print(
        f"wrote folded KVBits codec {args.output}: layers={codec.num_layers}, "
        f"kv_heads={codec.H_kv}, query_heads={codec.H_q}, head_dim={codec.d}, "
        f"rank={codec.r}, layer_rank={codec.r_layer}, sinks={codec.sinks}, "
        f"window={codec.window}, device={device}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
