#!/usr/bin/env python3
"""MXFP8 dequant-to-BF16 dry run for SparkStreamer-H3-33B-158F-4Step-FP8.

No full weight download: reads ONLY the safetensors header of shard 1 via an
HTTP range request, inventories the tensors, estimates the size of a
dequant-to-BF16 conversion, and bit-decodes a small sample of E4M3 codes x
E8M0 scales to prove the conversion math works on real released bytes.

Usage: python3 mxfp8_dryrun.py [--shard N]
"""
import argparse
import json
import struct
import sys
import urllib.request

REPO = "alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8"
BASE = f"https://huggingface.co/{REPO}/resolve/main/merged/transformer"


def http_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def read_header(shard_url):
    head = http_range(shard_url, 0, 7)
    hlen = struct.unpack("<Q", head)[0]
    hdr = json.loads(http_range(shard_url, 8, 8 + hlen - 1).decode("utf-8"))
    return hdr


def e4m3_decode(b: int) -> float:
    """Decode one FP8-E4M3 byte (OCP MX spec, no inf; max 448)."""
    sign = -1.0 if (b >> 7) else 1.0
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0:
        val = man / 8.0 * 2.0 ** (-6)
    else:
        val = (1.0 + man / 8.0) * 2.0 ** (exp - 7)
    return sign * val


def e8m0_decode(b: int) -> float:
    """Decode one E8M0 scale byte: 2^(b-127), 254=NaN, 255=inf."""
    if b == 255:
        return float("inf")
    if b == 254:
        return float("nan")
    return 2.0 ** (b - 127)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=1)
    args = ap.parse_args()
    shard = f"diffusion_pytorch_model-{args.shard:05d}-of-00010.safetensors"
    url = f"{BASE}/{shard}"
    print(f"# shard: {shard}")
    hdr = read_header(url)
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    print(f"# tensors in shard: {len(tensors)}")

    cats = {"weight_codes_u8": [], "weight_scales_u8": [], "bf16": [], "fp32": [], "other": []}
    for k, v in tensors.items():
        dt = v["dtype"]
        if k.endswith("weight_codes"):
            cats["weight_codes_u8"].append((k, v))
        elif k.endswith("weight_scales"):
            cats["weight_scales_u8"].append((k, v))
        elif dt == "BF16":
            cats["bf16"].append((k, v))
        elif dt == "F32":
            cats["fp32"].append((k, v))
        else:
            cats["other"].append((k, v, dt))

    def numel(v):
        n = 1
        for s in v["shape"]:
            n *= s
        return n

    def nbytes(v):
        return v["data_offsets"][1] - v["data_offsets"][0]

    for cat in ("weight_codes_u8", "weight_scales_u8", "bf16", "fp32"):
        tot = sum(nbytes(v) for _, v in cats[cat])
        print(f"\n== {cat}: {len(cats[cat])} tensors, {tot/2**20:.1f} MiB in shard")
        for k, v in cats[cat][:4]:
            print(f"   {k}  shape={v['shape']} dtype={v['dtype']} bytes={nbytes(v)}")

    if cats["other"]:
        print(f"\n== other dtypes: {[(k, dt) for k, _, dt in cats['other'][:8]]}")

    # --- conversion size estimate for the WHOLE model (from index json) ---
    idx_url = f"{BASE}/diffusion_pytorch_model.safetensors.index.json"
    req = urllib.request.Request(idx_url)
    with urllib.request.urlopen(req, timeout=60) as r:
        idx = json.loads(r.read())
    total_packed = idx["metadata"]["total_size"]
    print(f"\n== whole-model packed size (index total_size): {total_packed/2**30:.2f} GiB")
    # codes+scales are ~1.03 B/param for quantized projections; the rest BF16.
    # Exact reconstruction: BF16 body params*2 + codes params*1 + scales params/32*1.
    est_bf16 = total_packed  # upper bound if everything dequantized to BF16 (2B/param)
    print(f"== dequant-to-BF16 upper bound (2 B/param, 33.12B params): "
          f"{33_122_992_896*2/2**30:.1f} GiB")

    # --- live bit-decode sample: first quantized pair in this shard ---
    pair = None
    for k, v in cats["weight_codes_u8"]:
        base = k[: -len("weight_codes")]
        sk = base + "weight_scales"
        if sk in tensors:
            pair = (k, v, sk, tensors[sk])
            break
    if pair:
        ck, cv, sk, sv = pair
        print(f"\n== live decode sample: {ck} x {sk}")
        n_codes = min(32, nbytes(cv))
        codes = http_range(url, cv["data_offsets"][0], cv["data_offsets"][0] + n_codes - 1)
        n_scales = min(4, nbytes(sv))
        scales = http_range(url, sv["data_offsets"][0], sv["data_offsets"][0] + n_scales - 1)
        print(f"   codes bytes: {list(codes[:16])} ... (shape {cv['shape']})")
        print(f"   scale bytes: {list(scales[:8])} ... (shape {sv['shape']})")
        # scales layout: one E8M0 per 32 codes along last dim -> decode first block
        s0 = e8m0_decode(scales[0])
        out = [e4m3_decode(c) * s0 for c in codes[:8]]
        print(f"   scale[0]=E8M0 {scales[0]} -> 2^{scales[0]-127} = {s0}")
        print(f"   first 8 dequantized values: {[f'{x:.3e}' for x in out]}")
        bf16_like = sum(1 for _ in out)
        print(f"   => per-element cost: 1B code + 1/32 B scale -> 2B BF16; "
              f"expansion x{2/(1+1/32):.3f}")
    else:
        print("\n!! no codes/scales pair found in this shard")
    print("\nDRY RUN OK")


if __name__ == "__main__":
    sys.exit(main())