---
tags:
  - image-to-video
  - video-generation
  - audio-generation
  - autoregressive
  - sparkstreamer
  - minimax-h3
  - rola
  - few-step-distillation
  - quantization
  - mxfp8
  - fp8
  - arxiv:2609.23153
  - arxiv:2612.04263
library_name: pytorch
extra_gated_fields:
  First name: text
  Last name: text
  Email address: text
  Affiliation: text
  Country: country
  I have read the MiniMax H3 Community License Agreement and agree to its terms, including the Applicable Territory restrictions (no use or distribution in the EU, the UK, the Republic of Korea or the USA): checkbox
extra_gated_prompt: >-
  The weights in this repository are Model Derivatives of MiniMax-H3 and are
  distributed under the MiniMax H3 Community License Agreement (included in
  the repository root). The license restricts use and distribution to the
  Applicable Territory: worldwide excluding the European Union, the United
  Kingdom, the Republic of Korea and the United States of America. Downloading
  the files constitutes acceptance of the license terms.
---

<div align="center">

# SparkStreamer-H3-33B-158F-4Step-FP8

[Project Page](https://sparkdiffusion-ar.github.io/) · [GitHub](https://github.com/AlibabaResearch/SparkDiffusion) · [SparkDiffusion Collection](https://huggingface.co/collections/alibabagroup/sparkdiffusion) · [Paper](https://arxiv.org/abs/2612.04263)

</div>

SparkStreamer is part of [SparkDiffusion](https://github.com/AlibabaResearch/SparkDiffusion), a video-generation
acceleration framework. It generates long audio-video clips **chunk by chunk** from a text prompt, a first frame and a
camera trajectory, on the MiniMax-H3 33B base, with RoLA sparse attention, 4-step distillation and MXFP8
quantization-aware training. This repository contains the released SparkStreamer **stage-7** checkpoint
(`causal-few-rola-d2-dmd-cd-sgfplus-extrap`, step 600): 20-second, 768×1344 @ 24 fps audio-video generation with a
4-step SGF+ sampler, RoLA sparse attention (`topk=0.1`, 90% sparse) and MXFP8 QAT weights replayed as FP8 on
H100/H200 (native block-scaled MXFP8 on SM100/SM120). Of the seven training stages, **only stage 7 has released weights**.

## Checkpoint and support files

All release files are in the repository root. Stage 7 was trained with mixed-length rollouts up to 145 latents. Its expected checkpoint step is 600 (`inference.expected_step=600`).

| File | Purpose |
|---|---|
| `adapter.pt` | Live QAT adapter at step 600. Use this for inference with `--weights live` (vLLM-Omni) or `--set checkpoint.weight_source=live` (native). |
| `ema.pt` | FP32 rank-local EMA weights for comparison. Select `--weights ema` or `--set checkpoint.weight_source=ema`. |
| `encoder_contract.json` | Encoder contract for the checkpoint's pre-encoded data. |
| `h3_silence_153_158_170.safetensors`, `h3_silence_153_158_170.json` | Packaged silence latents and accompanying metadata. Use them with the encoder contract from this release. |
| `config.json` | Release index. Both the checkpoint and support paths resolve to the repository root. |
| `checkpoint-manifest.json`, `COMPLETE.json` | Checkpoint loading contract. |
| `merged/` | Single-card packed merged transformer serving package; see [`merged/README.md`](merged/README.md). |

The checkpoint uses 158-frame windows at 768×1344 and 24 fps, with 32 kHz stereo audio (`h3.158f.av1` encoder geometry). Each chunk takes four denoising steps and one commit forward pass. RoLA uses `topk=0.1` and `logd4` camera conditioning. The `h3-qat.v1` record uses MXFP8 block-32 scales and group size 128 on the LoRA / RoLA projections in attention and the FFN.

This inference release runs on multiple GPUs. The optimizer, scheduler and critic state needed to resume training are not included. Obtain the base weights separately from [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and convert them as described under [Inference](#inference).

## Single-card serving package (`merged/`)

For **single-card (32 GiB)** serving, the `merged/` subfolder contains the packed merged transformer: the MiniMax-H3
33B base with the released denoiser LoRA, RoLA and writer RoLA merged in, plus MXFP8 packed quantization on disk
(`weight_codes` / `weight_scales`), together with the merged-mode `config/` sidecar and the SGF+ writer correction
(`writer/`). Download it with

```bash
hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 \
  --include "merged/*" --local-dir /path/to/SparkStreamer-H3-33B-158F-4Step-FP8
```

and see [`merged/README.md`](merged/README.md) for usage. The adapter files at the repository root remain the source
of truth for the weights; `merged/` carries its own copy of the MiniMax-H3 Community License (`merged/LICENSE`) and
its modification notice (`merged/NOTICE`).

## Download

Accept the repository's access terms, then download the release into a local directory:

```bash
python -m pip install --upgrade huggingface_hub
hf auth login
export SPARKSTREAMER_ROOT=/path/to/SparkStreamer-models
hf download alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8 \
  --local-dir "$SPARKSTREAMER_ROOT"
```

The download includes the release index, checkpoint and support files. Pass this same directory as the checkpoint path.

## Inference

Install the [SparkDiffusion code base](https://github.com/AlibabaResearch/SparkDiffusion) (branch
`sparkdiffusion-ar`) and follow the
[SparkStreamer README](https://github.com/AlibabaResearch/SparkDiffusion/blob/sparkdiffusion-ar/sparkstreamer/README.md)
Quick Start and the
[Released weights](https://github.com/AlibabaResearch/SparkDiffusion/blob/sparkdiffusion-ar/docs/inference.md#released-weights)
guide. To run inference, follow these steps.

- Two environments: the **trainer** environment runs the native prepare phase and the **serving** environment
  (vLLM 0.31.0 + vLLM-Omni `639abb2a9`) generates.
- **Base model:** convert your own copy of the official MiniMax-H3 weights to the Diffusers layout once with
  `scripts/sparkstreamer/convert_h3_training_weights.py`; pass the result as `--bundle` (vLLM-Omni) or
  `model.checkpoint_path` (native).
- **Generate:** `scripts/sparkstreamer/vllm_infer.py --bundle <converted-base> --checkpoint "$SPARKSTREAMER_ROOT" --weights live --silence "$SPARKSTREAMER_ROOT/h3_silence_153_158_170.safetensors" --frames source --quant on --opt on --provider triton ...` on several GPUs. `h3_infer.sh` is for checkpoints of your own training runs, not for this package.

## Measured performance

481-frame (20.04 s) latent rollouts, 768×1344, 4-step SGF, TP4, vLLM-Omni,
4× H100/H200-class GPUs. The FP8 arm replays the same QAT weights through the
FP8 fast path.

| Arm | RoLA | Precision | Time (s) | vs dense-bf16 | Frames/s | Peak GPU mem (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| dense-bf16 | dense (topk 1.0) | BF16 | 52.4 | 1.000× | 9.18 | 58.13 |
| sparse-bf16 | topk 0.1 | BF16 | 38.2 | 1.372× | 12.59 | 58.13 |
| dense-fp8 | dense (topk 1.0) | MXFP8→FP8 (QAT) | 47.0 | 1.115× | 10.23 | 62.76 |
| **sparse-fp8** | topk 0.1 | MXFP8→FP8 (QAT) | **33.0** | **1.588×** | **14.58** | 62.76 |

Speedup decomposition: distillation (50-step native H3 → 4-step student) 13.87×,
RoLA sparsity 1.372×, quantization 1.115× — ≈ **22.0×** total over the native
50-step MiniMax-H3 pipeline. VBench-I2V window-wise evaluation: 0.7720
10-dimension mean (incl. camera motion) / 0.8241 9-dimension mean. FP8 vs BF16
parity on one 481-frame case: video SSIM 0.756, PSNR 18.76 dB, audio
correlation 0.933.

## License

The [MiniMax H3 Community License](./LICENSE) and [NOTICE](./NOTICE) in the repository root apply to the adapter weights. The [MiniMax H3 Community License](./merged/LICENSE) and modification [NOTICE](./merged/NOTICE) in the `merged/` subfolder apply to the merged transformer weights. The license restricts use and distribution in the EU, the UK, the Republic of Korea and the USA. The SparkDiffusion code, including SparkStreamer, is licensed separately under Apache-2.0. Review the applicable license before use or redistribution.

## Citation

```bibtex
@misc{liu2026sparkstreamer,
  title={SparkStreamer: A Unified Acceleration Framework for Streaming Audio-Visual Generation},
  author={Yuxi Liu and Zhengyang Huang and Haiming Sun and Shikun Ruan and Tengxu Sun and Tianle Liu and Baole Ai and Ang Wang and Haoyu Li and Jiamang Wang and Lin Qu and Yixiang Cai and Zekun Zhang and Kun Yuan},
  year={2026},
  eprint={2612.04263},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.04263},
}
```

See also the
[SparkDiffusion citations](https://github.com/AlibabaResearch/SparkDiffusion/blob/sparkdiffusion-ar/README.md#citation)
(SparkDiffusion, RoLA, CrossDistill, RoPeSLR).
