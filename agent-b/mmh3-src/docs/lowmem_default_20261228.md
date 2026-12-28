# Mac H3 低記憶體正式預設配方（2026-12-28，Phase 1-4 實測閉環）

## 正式預設（所有新任務自動選擇，不需手動指定）
- 引擎：mmh3（原生 Metal，`target/release/mmh3`）
- 模型目錄：`~/AI/h3-speed-project-20261210/agent-b/mmh3-src/models`（symlink 至 ComfyUI-Shared 的 DiT + 本地 INT8 Video VAE）
- Video VAE：`minimax_h3_video_vae_int8_convrot.safetensors`，2,797,685,328 B，SHA256 `7c0b2e270d4b04923c7bbc07358a842b19255635fb08792210f36355e2c6adfd`（mmh3-src 本地版；ComfyUI-Shared 同名版 2,811,065,184 B / 52a2c8c7… 不同，禁止混用）
- DiT：`minimax_h3_fl2va_pruned_int8_convrot.safetensors`（INT8 weight products，attention Fp16，Metal 預設）
- TE：Qwen3VL INT8 convrot（mmh3 內建）
- 預設配方：**piH3 2-step**（`--schedule pih3 --steps 2 --attention sol --sparse-start 0 --patch minimax_h3_pih3_2step.safetensors`），1344×768×124f
- 預設規則：不帶 `--video-vae`（`video_vae_path()` 自動選 INT8）；禁止 `--video-vae fp16` 作為默認；無 INT8 時不靜默退回——先檢查 models 目錄有 INT8 檔才出片。

## Phase 2 實測（同 prompt fox、seed 42124、1344×768×124f、單路順序）
| 配方 | 耗時 | 最大 RSS | 畫質（frame62 人工） |
|---|---|---|---|
| AnyFlow2 4-step（baseline） | 220.03 s | 24,483,250,176 B (22.82 GiB) | 4/5，無鬼影/融合 |
| FastH3 4-step + VSA | 199.80 s | 26,473,021,440 B (24.65 GiB) | 4/5 |
| piH3 2-step | 108.01 s | 24,483,479,552 B (22.82 GiB) | 4/5 |
| PDMD 2-step | 114.01 s | 24,483,430,400 B (22.82 GiB) | 4/5 |

結論：峰值 RSS 由 DiT INT8 載入主導（~24.48 GB），步數不改變峰值；piH3 最快（108 s < 120 s 目標）。歷史「約 10 GB」來源：h3c M1 640×352×13f host max RSS 10.4 GB、mmh3 小尺寸 T1/T2（PDMD 8.5–10.9 GB），非 1344×768×124f 正式成果。
Turbo4：BLOCKED_ASSET（本機無 lightx2v Turbo LoRA 檔，禁止下載新模型）。sol_vae：僅 h3c 設計（tile ≤10GiB 目標），mmh3 無資產。Image INT8 VAE：BLOCKED_ASSET（本機無 h3_image DiT/VAE 正式權重，僅 tiny test fixture）。

## Phase 3 實測（piH3 2-step，全部 1344×768×124f）
- 圖生視頻（首幀=AnyFlow2 frame62）：125.32 s，最大 RSS 25,774,669,824 B，PASS
- 單人 Pose 舞蹈：105.86 s，24,483,004,416 B，PASS（1 人，無鬼影/融合/多肢）
- 雙人 Pose 舞蹈：128.06 s，24,482,758,656 B，PASS（2 人，distinct，separated）
- 批次 3 順序：136.61 / 131.25 / 125.28 s，最大 RSS 22,929,702,912 / 24,026,103,808 / 24,483,299,328 B，全部 rc=0
- 文生視頻：Phase 2 四配方全部 PASS

## Phase 4 入口核對
- Director：`director-h3-os-available-20261225/cmd/director-run/native_video_lease.go` — mmh3 generate 需 enrolled resource lease（MMH3_DIRECTOR_REQUIRE_LEASE=1），`BLOCKED_SAFETY` 防直跑。
- TELA：tela-mac-source-study 無 mmh3/anyflow/pih3/fasth3 命中（TELA 不直接選 H3 配方）。
- h3c：低記憶體串流設計 v4（TE bf16 串流 ≤4GiB → DiT ≤8GiB → VAE tile ≤10GiB），與 mmh3 INT8 體系並行。
- 配方選擇器：mmh3 generate 以 `--schedule`/`--patch`/`--lora` 顯式選擇；預設規則即本文件（不帶 `--video-vae`、piH3 2-step、1344×768×124f 前 rgov /admit）。

## 保護與回收
- 全程未停止 Strata / Hermes Gateway / RDC / Director；Phase 3 完成後 mmh3 進程數 0，記憶體回收確認。
- swap（全程後）：total 7168.00M used 6123.19M（Strata 常駐基線）。

## 匯報機制（永久）
- `~/.hermes/scripts/hermes_heartbeat.sh` + cron `hermes-5min-heartbeat`（job 8b32d996e9fc，每 5 分鐘寫 `~/AI/h3-speed-project-20261210/WORK_STATE.json`）
- cron `hermes-30min-progress-report`（job ec6d837d5716，每 30 分鐘，讀 WORK_STATE/run.log/phase3.log 並送繁體中文進度報告至 origin）
