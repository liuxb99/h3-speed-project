#!/usr/bin/env python3
"""Materialize AnyFlow2's four-step head bank as an mmh3 patch.

AnyFlow2 (sfumato-ai/AnyFlow2-H3-safetensors, t2va 4-step) ships as a plain
LoRA: 446 lora_A/lora_B pairs over the DiT blocks plus nothing else. Its
reference runtime (tela's anyflow2-t2va.txt preset) runs it with
`shift=12/3 steps=4 sampler=euler cfg=1.0 spark=on`, i.e. one distilled head
per step selected by the step's sigma.

mmh3's engine already splits a stacked `final_layer.{video,audio}_out` bank
into one head per step (dit.rs `split_output_heads`, head 0 whole, later
heads as offsets from the first) and selects heads by sigma
(`DitConfig::step_heads`). With the new `--schedule anyflow2` injecting the
four distilled sigmas before the patch loads, a patch that replaces the two
output heads with their own four-head bank is all the engine integration
AnyFlow2 needs — the LoRA adapters ride on top as usual.

The bank written here is [W, 0, 0, 0]: head 0 is the released head whole and
heads 1..3 carry a zero offset, so after the split every step's head equals
the released head, exactly what AnyFlow2's four-step distillation assumes.

Usage:
    python3 materialize_anyflow2_bank.py \
        --base models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
        --out  models/loras/anyflow2_4head_bank.safetensors
"""

import argparse
import json
import struct

PREFIX = "diffusion_model."
HEADS = 4
STEMS = ["final_layer.video_out", "final_layer.audio_out"]
SUFFIXES = ["weight", "bias"]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    header, data_start = read_header(args.base)
    with open(args.base, "rb") as f:
        f.seek(data_start)
        tensors = {}
        for stem in STEMS:
            for suffix in SUFFIXES:
                name = f"{stem}.{suffix}"
                info = header[name]
                assert info["dtype"] == "F32", f"{name} is {info['dtype']}, expected F32"
                begin, end = info["data_offsets"]
                f.seek(data_start + begin)
                tensors[name] = f.read(end - begin)

    out_header = {"__metadata__": {"format": "pt"}}
    blob = bytearray()
    offset = 0
    for stem in STEMS:
        for suffix in SUFFIXES:
            data = tensors[f"{stem}.{suffix}"]
            info = header[f"{stem}.{suffix}"]
            each = len(data)  # one head is the whole base tensor
            # stack [head0, 0, 0, 0]: head 0 whole, later heads zero offsets
            bank = data + b"\x00" * (each * (HEADS - 1))
            out_shape = [info["shape"][0] * HEADS] + info["shape"][1:]
            name = PREFIX + f"{stem}.{suffix}"
            out_header[name] = {"dtype": "F32", "shape": out_shape,
                                "data_offsets": [offset, offset + len(bank)]}
            blob += bank
            offset += len(bank)

    out_header_bytes = json.dumps(out_header, separators=(",", ":")).encode()
    with open(args.out, "wb") as f:
        f.write(struct.pack("<Q", len(out_header_bytes)))
        f.write(out_header_bytes)
        f.write(blob)
    print(f"wrote {args.out}: {len(out_header) - 1} tensors, "
          f"{offset} bytes of head bank ({HEADS} heads each)")


if __name__ == "__main__":
    main()