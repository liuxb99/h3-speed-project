# mmh3 模型下載.size 表（2026-12-10，Agent B）

來源：HF API `?blobs=true` 實查（非估算）。內部碟剩餘 211GB，全部放 `~/AI/h3-speed-project-20261210/agent-b/mmh3-src/models`。

## Comfy-Org/MiniMax-H3（base，make download-models 預設集）
| 檔案 | GB |
|---|---:|
| diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors | 20.97 |
| text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors | 27.14 |
| vae/minimax_h3_audio_vae_fp32.safetensors | 0.61 |
| 小計 | 48.72 |

## yniw/MiniMax-H3-mmh3（mmh3 自有：patches/loras/video VAE）
| 檔案 | GB | 用途 |
|---|---:|---|
| vae/minimax_h3_video_vae_int8_convrot.safetensors | 2.80 | video VAE（int8 ConvRot） |
| patches/minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors | 2.70 | FastH3 4-step（verify #3） |
| patches/minimax_h3_pih3_2step_dwd.safetensors | 2.19 | pi-H3 DWD 2-step（verify #1+#4 pixel refiner） |
| patches/minimax_h3_pih3_2step.safetensors | 0.50 | pi-H3 2-step（video-VAE 路徑，對照） |
| loras/minimax_h3_pdmd_2step_lora_rank128_bf16.safetensors | 1.24 | PDMD 2-step（verify #2） |
| 小計 | 9.43 |

## 總計
- 48.72 + 9.43 = **58.15 GB**（docs 宣稱 ~55GB，一致）
- 內部碟 211GB free → 下載無虞；不碰 SSD2T。
- 下載工具：repo 自帶 `tools/download-models.sh`（有 `hf` CLI 就用 hf，否則 curl resume）。HF_TOKEN 在 ~/.hermes/.env。
- 預估時間：依頻寬 100–500 MB/s 約 2–10 分鐘；實際記錄於 ROUNDS.md。