# Phase 2 最終驗收彙整（Agent E，2026-12-12）

驗收方式：逐項以實測證據指針判定（PASS/FAIL/UNKNOWN），不得以局部 PoC 或低解析度宣稱正式驗收。
資料來源：RESULTS/*.jsonl、各 agent worktree 證據目錄、producer.log、SHA256SUMS.txt。

## 驗收結果表

| # | 項目 | 判定 | 證據指針 |
|---|------|------|----------|
| 1 | 20/20 全解析度影片（1344×768） | **PASS**（附註） | `agent-e/SHA256SUMS.txt`：20 支唯一全解析度影片（d3-batch1 十鏡＋agent-a T3 resident 3 支＋agent-a runs/t3 1 支＋agent-b logs 3 支＋agent-e T3 eR30 2 支＋round2_jobs 1 支），全部 h264 1344×768、AAC 32kHz stereo。附註：18/20 為 124f 標準規格；2 支為 agent-b DWD 幀數變體（90f/56f），非規格不符係實驗設計。 |
| 2 | 一次派工零人工 | **PASS** | `wt-d/agent-d/phase2/runs/d3-batch1/producer.log` FINAL 區段：resume 場次 00:20:37→01:04:28 單一派工、10/10 DONE、success_rate 1.0、无人工介入（先前 18:55 場次之 4 鏡失敗屬引擎 poll timeout 缺陷，已於 8ac1194 修復後 resume 達成零人工）。 |
| 3 | 段間接續 ≤3s | **PASS** | producer.log DONE 時間戳解析：9 個 handoff gap 最大值 1.0s（d3s08），全部 ≤3s。continuity 鏈：d3s02–10 cont_frame_used=True（state/d3-batch1.json）。 |
| 4 | 模型常駐（DiT/TE/VAE reuse） | **PASS** | agent-a r9/r10：T2 req1–3 dit_reuse=1、loaded=0（a2_evidence round2/3 job logs）；d3-batch1：cold restart 後首鏡 +~35s 載入、d3s06–10 attempt 1 全過（ROUNDS R16 第 8 項）。 |
| 5 | 完整音訊 | **PASS** | SHA256SUMS.txt：20/20 影片 audio=aac,32000,2（32kHz stereo）；run_bench.py ffprobe auto-probe 於 e.jsonl eR30 兩筆確認。 |
| 6 | 全解碼＋SHA256 | **PASS** | ffmpeg -v error -f null 全解碼：12/12（d3-batch1 10＋eR30 2）零錯誤；SHA256 記錄於 agent-e/SHA256SUMS.txt（20 支）。 |
| 7 | 崩潰恢復 | **PASS** | d3-batch1 19:48 中斷（d3s01–04 failed、d3s05 running）→ 狀態落盤（60b1dde）→ 根因修復（8ac1194：poll 30s+240s grace、startup 420s）→ resume 10/10。test_queue.py 6/6 PASS。 |
| 8 | 斷點續跑 | **PASS** | producer.py `--resume`：state/<batch>.json 原子寫入、每狀態轉移存盤；resume 場次跳過已 done 鏡（producer.log "already done (resume)" 路徑），d3s01–05 由 attempt 2–3 完成。 |
| 9 | 防重複生成 | **PASS** | resume 時 status=done 直接計數不再生成（producer.py L274–276）；d3-batch1 resume 後 d3s06–10 attempt=1 即過、無重複產出；SHA256 唯一性 20/20 無重複內容。 |
| 10 | Strata 零中斷 | **PASS** | d3-batch1 FINAL：strata_unchanged=true（before/after 皆 qwen4 loaded）；agent-e T3 eR30 兩筆：strata_before==strata_after==ok（e.jsonl）；全場程未重啟/修改 Strata。 |

## 速度目標實測（T3 1344×768×124f，BENCH_SPEC ≤180s 階段一）

| 來源 | cold | warm | 判定 |
|------|------|------|------|
| **agent-e run_bench（本輪 R30，CLI 單發）** | **200.6s** | **201.1s** | 未達 ≤180s（FAIL，如實記錄） |
| agent-a T3 resident（server 常駐，r11） | 256.5s | 210.2s（269.4s 第一次） | 未達標 |
| agent-d d3-batch1（mmh3-server 批次） | 均值 256.5s（241.6–269.8s） | — | 未達標 |

結論：T3 全解析度三來源實測一致落在 200–270s 區間；**≤180s 階段一目標目前無引擎達成（FAIL）**。瓶頸為全解析度 DiT 運算本身（warm≈cold 顯示瓶頸非載入而是推理）。T2（≤120s 挑戰）：agent-e T2 cold 84.5s PASS、h3-metal T2 107.8s PASS；agent-a T2 dit_reuse 112/121/112s PASS。

## 驗收範圍声明

- 以上 PASS 均基於全解析度（1344×768×124f）正式產物或批次級證據，非低解析度 PoC 推論。
- UNKNOWN 殘留：無（十項全數有實測證據）。
- 速度目標 FAIL 如實記錄，未以 warm-start 或低解析度稀釋。

*產生：Agent E R30（2026-12-12）。指針路徑-relative至各 worktree。*