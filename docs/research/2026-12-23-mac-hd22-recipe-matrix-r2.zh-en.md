# Mac HD22 R2 — bounded native LoRA reuse and recipe matrix / 原生重用與配方矩陣

Parent: b3de7b9361a47be2ea312f038d7f5e07f501d90b. 2026-12-23 Mac Studio.
Runtime: 1344x768, 22 frames, 24 FPS; original verified 421-token INT8 context,
same source image, source pose f018–039 and seed 43; dense attention; native 23 GiB cap.
Turbo LightX2V 4-step RES and Pika 6-step LCM/renoise, 3x3 LoRA/Pose
multipliers 0.8/1.0/1.2 each. Two center baselines from R1, 16 new native videos.
Only one isolated process at a time. Each process reuses the same bounded DiT
and exactly 208 already-loaded LoRA adapters; only Pose strength changes.
The scope guard, strict source identity and non-overwrite output checks remain active.
No new weights. No change to production service or defaults.

| Family/LoRA multiplier | new outputs | actual group wall seconds | observed reuse count | control injections | lifetime footprint peak GiB | context Metal peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Turbo 1.0 | 2 | 159 | 1 | 80 | 10.50 | 8.63 |
| Pika 1.0 | 2 | 191 | 1 | 120 | 10.45 | 8.63 |
| Turbo 0.8 | 3 | 201 | 2 | 120 | 10.49 | 8.63 |
| Turbo 1.2 | 3 | 199 | 2 | 120 | 10.47 | 8.63 |
| Pika 0.8 | 3 | 248 | 2 | 180 | 10.45 | 8.63 |
| Pika 1.2 | 3 | 249 | 2 | 180 | 10.51 | 8.63 |

All six processes exit 0, 16/16 new + 2 prior center clips decode,
18/18 native 1344x768x22@24. Exactly six LoRA loads, ten actual reuse events.
Group-level lifetime peaks are not independent per-clip peaks. Wall time includes
cold load and is not comparable to per-step compute.
Every group Swapout counter 132566219 -> 132566219, actual pressure and
same Strata four 262144-context slots healthy during the monitored jobs.
The scope unit regression and native build PASS; full production deployment
and other platforms NOT_VERIFIED.

視覺：Turbo 金邊、臉髮及舞台光影較清晰。Pika裙擺動態較飽滿。
Pose 1.2 在部分畫面較接近參考，但原始骨架/ODA 的雙手高舉及旋轉時序
仍有明確差距。不能把MP4解碼或10層注入數當成姿態保真。
18/18 execution PASS; visual alignment PARTIAL, not a final recipe acceptance.
No automatic freeze or main merge. A separately user-selected new-image
Turbo4 RES full-length candidate is in progress and is not part of this matrix.

Gates: visual quality and motion 80%, speed 15%, memory 5%;
hard reject ghosting, extra subjects, severe anatomy or inadequate image quality;
do not compensate failure with speed. Original clips and synchronous grid
comparisons are kept privately, not committed. No model, source image or video
is included in the repository.
