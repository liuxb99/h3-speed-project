# Mac H3 高速影片生成專案 — 統一測試規格（BENCH_SPEC v1，2026-12-10）

所有引擎（h3-metal / mmh3 / vpipe / SparkStreamer移植 / 現有產線）必須在
**相同 Mac、相同提示詞、相同 seed、相同解析度及幀數**下比較。
引擎不支援指定尺寸或幀數時，如實記錄限制（UNSUPPORTED + 原因），不得偷偷降規。

## 測試層級

| Tier | 解析度 | 幀數 | 音訊 | 備註 |
|---|---|---|---|---|
| T1 | 768×448 | 49 | 有 | 重現社群公開跑分（用引擎官方 bench prompt/seed 各測一組，另加標準 prompt 一組） |
| T2 | 960×544 | 124 | 有 | 跨引擎比較層 |
| T3 | 1344×768 | 124 | 有聲 MP4（AAC 32kHz stereo 或同等） | 最終速度目標層 |

速度目標（T3，1344×768×124f 有聲 MP4，端到端）：
- 第一階段 ≤180s；第二階段 ≤120s；第三階段 ≤90s；第四階段挑戰 ≤60s。
- 不得以降解析度、減幀、取消音訊或明顯降品質冒充達標。

## 標準提示詞（跨引擎比較用）

標準 prompt（T2/T3 一律用此條，seed=42124）：

```
Nature documentary shot: a red fox trotting along a forest trail in golden
morning light, dappled sunlight through leaves, gentle handheld camera
following the fox, leaves drifting down, ambient forest sounds, birdsong,
cinematic shallow depth of field, 24fps.
```

T1 重現社群跑分時：另用各引擎官方 bench 腳本自帶的 prompt+seed（例如 h3-metal
`bench/` 的 fox 場景），記錄官方 prompt 原文與 seed，量測冷啟動與暖啟動各至少 1 次。

## 量測項目（每支影片必填）

- 模型載入時間（冷啟動含載入；暖啟動含常駐复用）
- TE 時間（text encoder）
- 每步 DiT 時間（逐步記錄；至少給 mean 與 per-step 清單）
- Attention 時間（若引擎有 instrumentation；無則標 UNKNOWN，不得估算冒充）
- Video VAE 時間
- Audio VAE / 音訊生成時間
- MP4 編碼（encode/mux）時間
- 端到端牆鐘時間
- GPU 使用率（能取則取；無權限標 UNKNOWN + 替代指標：process CPU%、RSS、Metal 配置）
- RAM / GPU Memory / Swap（起始與峰值；`vm_stat`、`sysctl vm.swapusage`、ps RSS）
- Strata 8080 狀態：前後 health check 結果（必須零變化）
- Strata 負載影響：每候選引擎至少 1 組「Strata 閒置」+ 1 組「Strata 同時輕負載」
  （負載方式：生成期間對 8080 發 2–3 個小 completion 請求；不得重啟/改設定）

## 穩定性協議

領先候選引擎做 **連續 10 支** T2（960×544×124f）生成：記錄每支時間、
RSS/swap 漂移、失敗率、是否需要重啟程序。任何中途失敗記 FAIL+原因。

## 環境紀律

- **Strata 8080 全程不得停止/重啟/改設定/kill**。 Heavy job 前後各做一次
  `curl -s http://localhost:8080/v1/models`（或 /health）並記錄結果。
- rgov governor :8095 — heavy/Metal 工作先 /admit（見 skill macos-unified-memory-governor）。
- 內部碟 /System/Volumes/Data 剩餘 ~211GB；SSD2T 98% 滿且目錄列舉慢（直接用完整路徑，避免全碟 du/ls）。
- swap 目前 ~15.4GB/16GB 已用 — 同時Heavy GPU 工作 ≤2 個；每個 benchmark 記錄當時 swap。
- HTTP 常駐服務埠：8096–8099 可用；避開 8080（Strata）、8091（director prod）、8095（rgov）。

## 結果登記

每個 agent 將每次量測以一行 JSON append 到
`~/AI/h3-speed-project-20261210/RESULTS/<agent>.jsonl`：

```json
{"ts":"...","agent":"a","engine":"h3-metal","git":"<sha>","tier":"T1",
 "prompt":"official|standard","seed":0,"cold_s":null,"warm_s":18.2,
 "load_s":null,"te_s":null,"dit_steps":[],"attn_s":null,"vae_s":null,
 "audio_s":null,"encode_s":null,"e2e_s":null,"gpu_util":"UNKNOWN",
 "ram_gb":null,"swap_gb":null,"strata_before":"ok","strata_after":"ok",
 "verdict":"PASS|FAIL|UNSUPPORTED","notes":"..."}
```

## Git 紀律

- 每輪：變更 → 測試 → commit（訊息含 round 編號與結果）→ push（可行時）。
- push 憑證：`git -C ~/AI/h3c_mac_20261125/h3c remote get-url fork` 內嵌的
  x-access-token，或 `~/.hermes/.env` 的 GH_TOKEN（API 用 `Authorization: token <t>`）。
  gh CLI 的預設 token 已失效，不要依賴 `gh auth`。
- 無 push remote 時：commit 留本地 + 在 ROUNDS.md 記 "push: BLOCKED(原因)"。
- git-over-HTTPS fetch 可能 hang → 優先用 REST API / codeload tarball 取原始碼。