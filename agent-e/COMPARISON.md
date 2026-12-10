# 統一引擎比較表（Agent E）

更新時間：2026-12-10T21:12:39+08:00（自動彙整 RESULTS/*.jsonl，3 筆記錄）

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
| mmh3 (Rust/Metal) | PoC-2 | cold | standard | None | — | — | 43.1s | — | — | ?/? | PASS | 1 |

## 三、領先候選 T2 連續穩定性（10 支協議）

（尚無 T2 PASS 記錄）
## 四、Strata 負載影響

（本輪尚未執行「Strata 同時輕負載」对照组；BENCH_SPEC 要求每候選引擎至少 1 組）

前後 health check 零變化：PASS（before ok=True, after ok=True）

## 五、T3 速度目標判定（≤180s / ≤120s / ≤90s / 挑戰 ≤60s）

（尚無 T3 實測）

---
*自動產生：agent-e/harness/collect.py。資料來源 RESULTS/*.jsonl；基線引用見各列來源欄。不得以降規（解析度/幀數/無聲）冒充達標。*
