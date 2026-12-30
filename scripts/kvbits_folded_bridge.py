"""Serialize a folded KVBits .pt artifact to a compact Rust-readable stream."""

import struct
import sys

import torch


def tensor(out, value):
    if value is None:
        value = torch.empty(0, dtype=torch.float32)
    value = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    raw = value.numpy().astype("<f4", copy=False).tobytes()
    out.write(struct.pack("<Q", value.numel()))
    out.write(raw)


def main():
    obj = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    out = sys.stdout.buffer
    out.write(b"KVFOLD01")
    fields = (
        int(obj["r"]), int(obj["r_layer"]), int(obj["g"]), int(obj["levels"]),
        int(obj["H_kv"]), int(obj["H_q"]), int(obj["d"]), len(obj["layers"]),
        int(obj["sinks"]), int(obj["window"]), int(obj["block"]),
        int(bool(obj.get("cyclic", False))),
    )
    out.write(struct.pack("<12I", *fields))
    out.write(struct.pack("<f", float(obj["theta"])))
    tensor(out, obj.get("inv_freq"))
    tensor(out, obj["e_bias"])
    if len(obj["E_f"]) != len(obj["layers"]) or len(obj["sE"]) != len(obj["layers"]):
        raise ValueError("folded codec encoder count does not match layer count")
    for encoder, scale, layer in zip(obj["E_f"], obj["sE"], obj["layers"]):
        tensor(out, encoder)
        out.write(struct.pack("<f", float(scale)))
        for name in ("WK", "WV", "sK", "sV", "cK_f", "cV_f", "cK", "cV", "mu"):
            tensor(out, layer[name])
        out.write(struct.pack("<ii", int(layer.get("g2", -1)), int(layer.get("s2", 0))))


if __name__ == "__main__":
    main()
