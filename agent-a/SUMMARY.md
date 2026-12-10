# Agent A — h3-metal 驗證總結（SUMMARY）

日期：2026-12-11 ｜ 引擎：`~/AI/h3-metal/h3-metal`（HEAD 78b5c57，branch `agent-a/h3speed`，fork `liuxb99/h3-metal`）
規格：`~/AI/h3-speed-project-20261210/BENCH_SPEC.md` ｜ 量測記錄：`~/AI/h3-speed-project-20261210/RESULTS/a.jsonl`

> 狀態：草稿 — bench 結果欄位待 chain runner 完成後填入。证据路徑見各列。

## 1. 五情境驗證表

| # | 情境 | 判定 | 證據 | 量測 |
|---|---|---|---|---|
| 1 | FastH3 4-step | 源碼 PASS（h3.c:894-905 强制 steps=4/denoise_reuse=1/core_reuse=1/ssd_streaming=0；h3.c:984 自 FastH3-4step/transformer 載入）；執行：待定 | `agent-a/bench_t1-fasth3.log`、a.jsonl tier=T1 notes=fasth3 | cold/warm：待測 |
| 2 | Block-Sparse Attention (VSA) | 源碼 PASS（h3_dit.c:1400-1412 tile map、2441-2455 `h3_gpu_vsa_sparse_bf16`；fasth3 自動啟用，`H3_DISABLE_FASTH3_SPARSE=1` 還原 dense）；執行：待定 | 同上 + profile 行 | 待測 |
| 3 | INT8 TensorOps | 源碼 PASS（h3_gpu.m:457-467 int8 rows/groups kernels；`--use-int8-row-fc2` CLI；h3_dit.c:2435 int8 attention-out 預設開）。注意：實作為自製 Metal/MPS kernels，非 MTL4 TensorOps API — 記錄為「INT8 kernels PASS（custom Metal），MTL4 API 未用」 | `agent-a/build.log`、源碼行號 | 待測（可選 int8 變體） |
| 4 | BF16 VAE | 源碼 PASS（h3_video_vae.c:90,191,485,520 `H3_VAE_BF16=1` BF16 weights/activations + BF16 MPSGraph SDPA；tests/test_vae_bf16_real.c 存在）；所有 bench run 固定 H3_VAE_BF16=1 | bench 環境設定 | 待測 |
| 5 | DiT/VAE resident vs SSD streaming | 源碼 PASS（h3.h:98-99 ssd_streaming；h3_cli.c:196 顯示 resident/SSD BF16；fasth3 强制 resident h3.c:901；--ssd-streaming 與 int8-row-fc2 互斥 h3.c:586）。t1-ssd 情境對照：待定 | `agent-a/bench_t1-ssd.log` | 待測 |

## 2. T1 對比官方 README 數字

官方 README（M3 Ultra 512GB，README.md:97-101）：
- FastH3 4-step + block-sparse：cold **48.23s** / warm **18.20s**；原 20-step：cold 54.29s / warm 29.89s
- INT8 quantized：cold 45.23s / warm 15.44s
- task-context 提供之對比數字（FastH3 cold 21.75s / warm 18.20s；20-step cold 72.70s / warm 62.53s）與 README 現值不符 → 两者并列，以 README 檔內數字為準源。

本機量測（M3 Ultra 512GB 同款機型）：待測填入 a.jsonl cold_s/warm_s。

## 3. T2 / T3 結果

- T2（960x544x124f，seed 42124，fasth3）：待測
- T3（1344x768x124f 有聲 MP4，gate 允許時）：待測。1344x768 = 1,032,192 px 恰為 H3_MAX_PIXELS 上限，可跑不降規。

## 4. Strata 8080 保護與負載對照

- 每個 bench run 記錄 strata_before/strata_after（/v1/models health + model id + status），要求零變化。
- t1-lightload 情境：生成中打 3 次 8080 小 completions，比較 cold_s vs t1-fasth3（無負載）→ 結果待測。
- rgov gate：heavy 40GB /admit 觀測 DENY（swap 27.62/31.00 ≥ hard 25GB、wired 28.0 ≥ warn 24.0）→ 若持續 DENY，GPU 工作記 BLOCKED_GATE，不降安全門檻。

## 5. 限制與未測項（不 silently downgrade）

- （待補）若 gate 持續 DENY：T2/T3 記 BLOCKED_GATE。
- （待補）磁碟極緊（141.6 GiB manifest vs ~140 GiB free）：FL2VA/transformer 僅 inventory 最小 shard；必要時 placeholder 並記錄。
- INT8 TensorOps 名義：實作為 custom Metal kernels + MPSGraph，未用 MTL4 TensorOps API。