# Muse Glimmer KVBits healing and inference

Run healing on a CUDA host with the Muse checkpoint and KVBits source checkout available:

```bash
python -m pip install -r requirements-kvbits.txt

python scripts/heal_muse.py \
  --kvbits-root /path/to/kvbits-src/repo \
  --model /path/to/muse-glimmer-1.5-30b \
  --output /path/to/muse-kvbits-output \
  --device cuda
```

The output directory will contain `frame.pt`, the healed pair, and the folded `muse-kvbits.pt` codec.

Run inference with the folded codec in the Rust backend:

```bash
cargo run --release -- \
  --kvbits /path/to/muse-kvbits-output/muse-kvbits.pt \
  /path/to/muse-glimmer-1.5-30b
```
