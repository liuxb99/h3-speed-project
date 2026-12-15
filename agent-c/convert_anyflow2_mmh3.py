#!/usr/bin/env python3
"""Convert AnyFlow2-H3 t2va 4-step weights to mmh3's engine conventions.

AnyFlow2 ships as one safetensors LoRA in HuggingFace naming (no
``diffusion_model.`` prefix, no ``.alpha`` tensors, separate to_q/to_k/to_v).
mmh3 needs:

* the ``diffusion_model.`` prefix and an ``alpha`` tensor per adapter
  (``scale = strength * alpha / rank``, so ``alpha = rank`` gives scale 1,
  which is what tela's preset ``lora=...:1.0:fold`` means);
* fused ``attn.qkv_proj`` (block-concatenated [q; k; v] rows, verified against
  the ``attention_inputs`` kernel's ``tensor * inner + head * dim`` layout);
* renamed layers: ``transformer_blocks.N`` -> ``blocks.N``,
  ``token_refiner.refiner_blocks.N`` -> ``token_refiner.blocks.N``,
  ``attn.to_out.0`` -> ``attn.out_proj``, ``ff.net.0.proj`` -> ``mlp.fc1``,
  ``ff.net.2`` -> ``mlp.fc2``.

The two ``basis_proj`` streams (``proj_out`` / ``audio_proj_out``) are AnyFlow2's
continuous-horizon head basis (tela's ``horizon_basis.cu``): each distilled step
projects through

    W_step = base_W * sum(coeffs) + scale * (sum_k coeffs_k * B_k) @ A

with triangular-basis ``coeffs`` over that step's (sigma, sigma_next) interval.
This script materializes those four absolute heads per stream offline and writes
them as an mmh3 head-bank patch: head 0 = W_0 whole, head j = W_j - W_0 as the
offset the engine's ``split_output_heads`` re-adds. The block LoRA rides on top.

Usage:
    uv run --with numpy python3 convert_anyflow2_mmh3.py \
        --base  models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
        --lora  models/loras/anyflow2_h3_t2va_33b_4step_bf16.safetensors \
        --bank  models/loras/anyflow2_4head_bank.safetensors \
        --out   models/loras/anyflow2_h3_t2va_33b_4step_mmh3.safetensors
"""

import argparse
import json
import math
import struct

import numpy as np

HEADS = 4
STRIDE = 1.0 / (HEADS - 1 + 0.5)  # final_step_scale = 0.5, as AnyFlow2's preset
SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0

# ---------------------------------------------------------------- io helpers


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def read_tensor(path, header, data_start, name):
    info = header[name]
    with open(path, "rb") as f:
        f.seek(data_start + info["data_offsets"][0])
        raw = f.read(info["data_offsets"][1] - info["data_offsets"][0])
    dtype = info["dtype"]
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype("<u4") << np.uint32(16)
        return u.view("<f4").copy()
    raise AssertionError(f"{name}: unexpected dtype {dtype}")


def write_safetensors(path, tensors):
    """tensors: {name: (dtype_str, shape, np_flat_array)}; dtype_str in {F32, BF16}."""
    header = {"__metadata__": {"format": "pt"}}
    blob = bytearray()
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        raw = data.astype("<f4").tobytes() if dtype == "F32" else (
            data.astype("<f4").view("<u4") >> np.uint32(16)
        ).astype("<u2").tobytes()
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + len(raw)]}
        blob += raw
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(blob)


# ---------------------------------------------------------------- schedules


def time_shift(sigma, shift):
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def anyflow2_sigmas(shift):
    base = [1.0 - i * STRIDE for i in range(HEADS)] + [0.0]
    return [time_shift(s, shift) for s in base]


# ------------------------------------------------- triangular basis (tela)


def raw_time(s, shift):
    return s / (shift - (shift - 1.0) * s)


def segment_integral(l, r, slope, vl, shift, k):
    length = r - l
    if length <= 0.0:
        return 0.0
    zl = 1.0 + k * (1.0 - l)
    zr = zl - k * length
    mass = (shift * length) / (zl * zr)
    beta = (k * length) / zl
    if abs(beta) < 1e-3:
        f = 0.5 + beta * (1 / 6 + beta * (1 / 12 + beta / 20))
    else:
        f = (beta + (1 - beta) * math.log(1 - beta)) / (beta * beta)
    return mass * (vl + slope * length * f)


def coeffs(sigma, sigma_next, shift_from, count, shift_to=0.0):
    """Triangular-basis coefficients of one step interval (port of tela coeffs())."""
    s_cur = min(max(sigma, 0.0), 1.0)
    s_next = min(max(sigma_next, 0.0), s_cur)
    u0 = min(max(1.0 - raw_time(s_cur, shift_from), 0.0), 1.0)
    u1 = min(max(1.0 - raw_time(s_next, shift_from), u0), 1.0)
    shift = shift_to if shift_to > 0 else shift_from
    if count == 1:
        return np.array([1.0]), 1.0
    h = 1.0 / (count - 1)
    inv_h = 1.0 / h
    out = np.zeros(count)
    if u1 - u0 < 1e-6:
        for i in range(count):
            out[i] = max(0.0, 1.0 - abs(u0 - i * h) * inv_h)
        return out, float(out.sum())
    k = shift - 1.0
    delta = (shift * (u1 - u0)) / ((1 + k * (1 - u0)) * (1 + k * (1 - u1)))
    for i in range(count):
        mu = i * h
        lp, rp = max(u0, mu - h), min(u1, mu)
        lm, rm = max(u0, mu), min(u1, mu + h)
        out[i] = (segment_integral(lp, rp, inv_h, 1 + (lp - mu) * inv_h, shift, k)
                  + segment_integral(lm, rm, -inv_h, 1 - (lm - mu) * inv_h, shift, k)) / delta
    return out, float(out.sum())


# ------------------------------------------------------------ head materialization


def materialize_heads(base_w, a, b, sigmas, shift, scale=1.0):
    """Four absolute per-step heads: base_W * sum(c) + scale * (blend(c) @ A)."""
    out_dim = base_w.shape[0]
    rank = a.shape[0]
    elems = out_dim * rank
    assert b.size % elems == 0
    basis_count = b.size // elems
    b3 = b.reshape(basis_count, out_dim, rank)
    heads = []
    for i in range(HEADS):
        c, base_scale = coeffs(sigmas[i], sigmas[i + 1], shift, basis_count)
        blend = np.tensordot(c, b3, axes=(0, 0))  # [out_dim, rank]
        delta = blend @ a                          # [out_dim, in_dim]
        heads.append(base_w * base_scale + scale * delta)
    return heads


# ------------------------------------------------------------ lora conversion


def mmh3_layer(name):
    """Map an AnyFlow2 tensor name to (layer, stream) or None for basis streams."""
    if name.startswith("proj_out.basis_proj") or name.startswith("audio_proj_out.basis_proj"):
        return None
    n = name
    n = n.replace("transformer_blocks.", "blocks.")
    n = n.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
    # stems carry no trailing dot, so map by suffix
    if n.endswith("attn.to_out.0"):
        n = n[: -len("attn.to_out.0")] + "attn.out_proj"
    for which in ("to_q", "to_k", "to_v"):
        if n.endswith(f"attn.{which}"):
            n = n[: -len(which)] + "qkv_proj"
    if n.endswith("ff.net.0.proj"):
        n = n[: -len("ff.net.0.proj")] + "mlp.fc1"
    elif n.endswith("ff.net.2"):
        n = n[: -len("ff.net.2")] + "mlp.fc2"
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_header, base_start = read_header(args.base)
    lora_header, lora_start = read_header(args.lora)

    def base(name):
        return read_tensor(args.base, base_header, base_start, name)

    def lora(name):
        return read_tensor(args.lora, lora_header, lora_start, name)

    # ---- 1) four-head bank with true per-step heads
    sig_v = anyflow2_sigmas(SHIFT_VIDEO)
    sig_a = anyflow2_sigmas(SHIFT_AUDIO)
    print("video sigmas:", [round(s, 6) for s in sig_v])
    print("audio sigmas:", [round(s, 6) for s in sig_a])

    bank = {}
    for stem, lora_prefix, sigmas, shift in [
        ("final_layer.video_out", "proj_out.basis_proj", sig_v, SHIFT_VIDEO),
        ("final_layer.audio_out", "audio_proj_out.basis_proj", sig_a, SHIFT_AUDIO),
    ]:
        w = base(f"{stem}.weight").reshape(base_header[f"{stem}.weight"]["shape"])
        b = base(f"{stem}.bias").copy()
        a = lora(f"{lora_prefix}.lora_A.weight").reshape(
            lora_header[f"{lora_prefix}.lora_A.weight"]["shape"]).astype("<f4")
        bb = lora(f"{lora_prefix}.lora_B.weight").reshape(
            lora_header[f"{lora_prefix}.lora_B.weight"]["shape"]).astype("<f4")
        heads = materialize_heads(w, a, bb, sigmas, shift)
        stacked = np.stack(heads)                     # [4, out, in] absolute
        offsets = stacked.copy()
        offsets[1:] -= stacked[0]                     # engine re-adds head 0
        bank[PREFIX_BANK(stem, "weight")] = ("F32", [HEADS * w.shape[0], w.shape[1]],
                                             offsets.reshape(-1))
        # bias: head 0 whole, later heads zero offsets (the engine adds head 0's bias
        # to every offset head, so zeros leave every step with the released bias)
        bias = np.concatenate([b, np.zeros((HEADS - 1) * b.shape[0], dtype="<f4")])
        bank[PREFIX_BANK(stem, "bias")] = ("F32", [HEADS * b.shape[0]], bias)
        for i, h in enumerate(heads):
            print(f"{stem} head{i}: |W|={np.abs(h).mean():.4f} "
                  f"delta_vs_base={np.abs(h - w).mean():.4f}")
    write_safetensors(args.bank, bank)
    print(f"wrote {args.bank}")

    # ---- 2) block LoRA -> mmh3 naming, fused qkv, alpha = rank
    pairs = {}
    for name in lora_header:
        if name == "__metadata__":
            continue
        if name.endswith(".lora_A.weight"):
            stem = name[: -len(".lora_A.weight")]
            pairs.setdefault(stem, {})[("A", name)] = name
        elif name.endswith(".lora_B.weight"):
            stem = name[: -len(".lora_B.weight")]
            pairs[stem][("B", name)] = name

    out = {}
    rank = None
    n_adapters = 0
    for stem, sides in sorted(pairs.items()):
        layer = mmh3_layer(stem)
        if layer is None:
            continue  # basis streams already materialized into the bank
        a_name = [v for (t, v) in sides if t == "A"]
        b_name = [v for (t, v) in sides if t == "B"]
        assert a_name and b_name, stem

        def lora2d(name):
            return lora(name).reshape(lora_header[name]["shape"]).astype("<f4")

        a = lora2d(a_name[0])
        b = lora2d(b_name[0])
        rank = a.shape[0]
        # fuse q/k/v into the engine's block-concatenated qkv_proj:
        # A = vstack([Aq; Ak; Av])  [3r, in]; B = blockdiag(Bq, Bk, Bv)
        # [out_total, 3r] so that B @ A == [Bq@Aq; Bk@Ak; Bv@Av] rows.
        # The engine checks up.shape == [weight.shape[0], down.shape[0]].
        if layer.endswith("attn.qkv_proj"):
            parts_a, parts_b = [], []
            for which in ("to_q", "to_k", "to_v"):
                qstem = f"{stem.rsplit('.', 1)[0]}.{which}"
                parts_a.append(lora2d(f"{qstem}.lora_A.weight"))
                parts_b.append(lora2d(f"{qstem}.lora_B.weight"))
            a = np.concatenate(parts_a, axis=0)
            out_total = sum(p.shape[0] for p in parts_b)
            r = parts_b[0].shape[1]
            b = np.zeros((out_total, 3 * r), dtype="<f4")
            row = 0
            for i, p in enumerate(parts_b):
                b[row:row + p.shape[0], i * r:(i + 1) * r] = p
                row += p.shape[0]
            rank = a.shape[0]  # fused rank; alpha must equal it for scale 1.0
        # diffusers GEGLU puts the up half first; the DiT's fc1 has the gate
        # half first (same swap as tools/models/diffusers_lora.py).
        if layer.endswith("mlp.fc1"):
            half = b.shape[0] // 2
            b = np.concatenate([b[half:], b[:half]])
        shape = base_header.get(f"diffusion_model.{layer}.weight") or \
            base_header.get(f"{layer}.weight")
        assert shape is not None, f"{layer}: not in checkpoint"
        assert b.shape[0] == shape["shape"][0], f"{layer}: B rows {b.shape[0]} != {shape['shape'][0]}"
        assert a.shape[1] == shape["shape"][1], f"{layer}: A cols {a.shape[1]} != {shape['shape'][1]}"
        pre = "diffusion_model."
        out[pre + f"{layer}.lora_A.weight"] = ("F32", list(a.shape), a.reshape(-1))
        out[pre + f"{layer}.lora_B.weight"] = ("F32", list(b.shape), b.reshape(-1))
        out[pre + f"{layer}.alpha"] = ("BF16", [], np.array([float(rank)], dtype="<f4"))
        n_adapters += 1
    write_safetensors(args.out, out)
    print(f"wrote {args.out}: {n_adapters} adapters (rank {rank}, alpha {rank} = scale 1.0)")


def PREFIX_BANK(stem, suffix):
    return f"diffusion_model.{stem}.{suffix}"


if __name__ == "__main__":
    main()