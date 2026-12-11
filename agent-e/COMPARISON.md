# 統一引擎比較表（Agent E）

更新時間：2026-12-12T02:31:22+08:00（自動彙整 RESULTS/*.jsonl，33 筆記錄）

規格來源：BENCH_SPEC v1。T1=768×448×49f、T2=960×544×124f、T3=1344×768×124f 有聲 MP4。標準 prompt=fox documentary、seed=42124。

## 一、歷史基線（引用既有報告，非本輪實測）

| 引擎 | 規格 | 端到端 | 暖啟動 | 來源 |
|---|---|---|---|---|
| vpipe Turbo FP8 (lightx2v 4-step) | 960×544×120f | 146s | — | vpipe-bench 2026-11-19 report (median of 147/146/139, QC 3/3) |
| vpipe 8bit prod 20-step | 960×544×120f | 581s | — | vpipe-bench 2026-11-19 report (median 579/582/581) |
| h3-metal FastH3 4-step | 768×448×49f | 48.23s | 18.2s | h3-metal README perf table (2026-10-28, M5 Max 128G) |
| h3-metal original H3 20-step | 768×448×49f | 54.29s | 29.9s | h3-metal README perf table |
| antirez/h3.c 20-step | 768×448×49f | 67.6s | 73.3s | h3-metal README perf table (vs column) |
| PipeNetwork/minimax-h3-mlx 4-bit 20-step | 768×448×49f | 153.1s | 134.6s | h3-metal README perf table (vs column) |
| Phosphene v5.2.2 MLX six-step (production) | 1344×768×124f | 766.2s | — | AI-Movies-go recipes/phosphene/pika-h3-flex/REMIX_20261210.md (~766s; 786s earlier production run cited in mission brief) |

## 二、本輪實測（RESULTS/*.jsonl）

| 引擎 | Tier | 模式 | prompt | seed | 冷啟動 | 暖啟動 | E2E | 峰值RSS(MB) | Swap峰(GB) | Strata前/後 | 判定 | 筆數 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cpu-python-port | PoC-1 | cold | standard | None | — | — | —s | — | — | ?/? | PASS | 1 |
| h3-metal | T1 | cold | official | 0 | — | — | —s | — | — | ok/ok | FAIL | 2 |
| h3-metal | T1 | cold | standard | 42124 | 59.5s | 18.0s | 59.5s | — | — | ok/ok | FAIL/PASS | 6 |
| h3-metal | T2 | cold | standard | 42124 | 107.8s | — | 107.8s | — | — | ok/ok | FAIL/PASS | 2 |
| h3-metal | T3 | cold | standard | 42124 | 188.2s | — | 188.2s | — | — | ok/ok | FAIL/PASS | 2 |
| mmh3 | T1 | cold | standard | None | — | — | 24.6s | — | — | qwen4-35b-a3b-abliterated-ud-iq4_xs-mac:loaded/? | PASS | 6 |
| mmh3 | T2 | cold | standard | None | 84.5s | — | 53.8s | 4065.3 | 27.5 | qwen4-35b-a3b-abliterated-ud-iq4_xs-mac:loaded/ok | PASS | 3 |
| mmh3 | T2 | warm | standard | 42124 | — | 91.4s | 91.4s | 3093.7 | 27.5 | ok/ok | FAIL/PASS | 2 |
| mmh3 | T3 | cold | standard | None | 200.6s | — | 0.2s | 21730.6 | 21.7 | qwen4-35b-a3b-abliterated-ud-iq4_xs-mac:loaded/ok | FAIL/PASS | 6 |
| mmh3 | T3 | warm | standard | 42124 | — | 201.1s | 201.1s | 20547.1 | 21.6 | ok/ok | PASS | 1 |
| mmh3 (Rust/Metal) | PoC-2 | cold | standard | None | — | — | 43.1s | — | — | ?/? | PASS | 1 |

## 三、領先候選 T2 連續穩定性（10 支協議）

### h3-metal（1/10 支）

| # | 時間 | E2E(s) | RSS峰(MB) | Swap(GB) |
|---|---|---|---|---|
| 1 | 2026-12-10T21:04:34+00:00 | 107.8 | — | — |

失敗率：0/1；min/median/max：108/108/108s

### mmh3（4/10 支）

| # | 時間 | E2E(s) | RSS峰(MB) | Swap(GB) |
|---|---|---|---|---|
| 1 | 2026-12-10T22:48:27 | 53.8 | — | — |
| 2 | 2026-12-11T00:54:34 | 69.6 | — | — |
| 3 | 2026-12-11T06:18:26+08:00 | 84.5 | 4065.3 | 27.5 |
| 4 | 2026-12-11T06:19:51+08:00 | 91.4 | 3093.7 | 27.5 |

失敗率：0/4；min/median/max：54/84/91s

## 四、Strata 負載影響

（本輪尚未執行「Strata 同時輕負載」对照组；BENCH_SPEC 要求每候選引擎至少 1 組）

前後 health check 零變化：CHECK（before ok=False, after ok=False）

## 五、T3 速度目標判定（≤180s / ≤120s / ≤90s / 挑戰 ≤60s）

| 引擎 | E2E(s) | 達成階段 |
|---|---|---|
| mmh3 | 0.2 | ≤60s 挑戰 |
| mmh3 | 45.1 | ≤60s 挑戰 |
| mmh3 | 68.7 | ≤90s 第三階段 |
| mmh3 | 125.2 | ≤180s 第一階段 |
| mmh3 | 145.2 | ≤180s 第一階段 |
| h3-metal | 188.2 | 未達標 |
| mmh3 | 200.6 | 未達標 |
| mmh3 | 201.1 | 未達標 |

---
*自動產生：agent-e/harness/collect.py。資料來源 RESULTS/*.jsonl；基線引用見各列來源欄。不得以降規（解析度/幀數/無聲）冒充達標。*
