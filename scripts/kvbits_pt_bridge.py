import struct
import sys

import torch


def main():
    codec_path, frame_path = sys.argv[1:3]
    codec = torch.load(codec_path, map_location="cpu", weights_only=False)
    frame = torch.load(frame_path, map_location="cpu", weights_only=False)
    rank = int(codec["r"])
    layer_rank = int(codec.get("r_layer", rank))
    global_rank = int(codec.get("g", rank))
    levels = int(codec.get("levels", 16))
    cyclic = int(bool(codec.get("cyclic", False)))
    encoders, decoders = codec["E"], codec["D"]
    layer_count = len(encoders)
    width = int(frame["H"]) * int(frame["d"]) * 2
    center = frame["c"].detach().cpu().float().contiguous()

    out = sys.stdout.buffer
    out.write(b"KVBITS02")
    out.write(struct.pack("<IIIIIII", rank, layer_rank, global_rank, levels, cyclic, layer_count, width))
    for index, (encoder, decoder) in enumerate(zip(encoders, decoders)):
        encoder = encoder.detach().cpu().float().contiguous()
        decoder = decoder.detach().cpu().float().contiguous()
        bias = center[index * width:(index + 1) * width].contiguous()
        for tensor in (encoder, decoder, bias):
            raw = tensor.numpy().astype("<f4", copy=False).tobytes()
            out.write(struct.pack("<Q", len(raw) // 4))
            out.write(raw)


if __name__ == "__main__":
    main()
