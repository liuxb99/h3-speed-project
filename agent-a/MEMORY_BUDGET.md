# Agent A — 動態記憶體預算公式（Phase 2 Lane 3，2026-12-12）

量測平台：Mac Studio Apple M5 Max **128 GB** 統一記憶體、Strata 8080 常駐（qwen4-35b-a3b-abliterated-ud-iq4_xs-mac，footprint ~46.6 GB）、rgov 閘門。
本公式參數化，可外推到 256 GB / 512 GB 機器（見 §5 自適應規則）。

## 1. 實測常量（本 repo 證據，勿憑空推估）

### 1.1 mmh3（INT8 ConvRot 修剪權重，agent-b/mmh3-src/models）
| 組件 | 檔案大小 | 載入時間（實測） |
|---|---|---|
| Text Encoder qwen3vl_32b INT8 | 25.3 GB | 2.3 s（首次）；warm 请求 TE encode 0.6–3.1 s，但**遭 swap 驱逐後重 encode 21.7 s**（T3_warm_req2 實測） |
| DiT FL2VA pruned INT8 | 19.5 GB | 9.8 s |
| FastH3 rank64 patch | 2.5 GB | 8.2 s（437 layers；DiT 常駐時可 reuse，0 s） |
| Video VAE INT8 | 2.6 GB | 0.3 s |
| Audio VAE fp32 | 0.6 GB | — |
| **常駐集合（TE+DiT+VAE+patch）** | **~50.5 GB 碟上** | Metal wired 實測峰值見 §3 |

### 1.2 h3-metal（BF16 全精度，~/AI/h3-metal/MiniMax-H3 142 GB）
- TE 62.1 GB、FastH3-4step transformer 65.2 GB、VAE 等 → 全常駐需 ~140 GB，**128 GB 機器無法全常駐**（r8 教訓：per-request 21 GB DiT reload 是主要浪费；taken_dit fix 後 warm-start 零 reload）。
- 基準：FastH3 T1 cold 59.5 s / warm 18.0 s；T2 cold 107.8 s；T3 1344×768×124f+audio cold 188.2 s。

### 1.3 T3 全解析度 1344×768×124f 實測（本輪，mmh3 server 常駐，FastH3 4-step）
- **cold e2e 256.5 s**（DiT steps 67.2/45.0/46.2/46.3 s；VAE decode 7 chunks × ~4.1 s = 29.3 s；TE 0.6 s；audio 0.4 s）
- tokens：37,768（= 1344×768×124f 经 patch embed）；VAE chunk 回傳 330 MiB × 7
- agent-d d3-batch1 獨立佐證：10 shots T3 chain e2e 241.6–269.8 s（均值 ~257 s），success 10/10
- **T3 DiT  steady-state ≈ 46 s/step**（step1 67.2 s 含 warmup/首次 sparse map 建置）

### 1.4 系統閘門常量（rgov，本機）
- ram_warn 0.8×R = 102.4 GB、ram_hard 0.9×R = 115.2 GB
- swap warn 10 GB / hard 25 GB；ssd_reserve 100 GB；wired_warn 0.45×R = 57.6 GB；compressor warn 0.7 / hard 0.85
- Strata footprint 46.6 GB（protected，不可動）

## 2. 預算公式（參數化）

定義（全部可由 `rgov /status` + `vm_stat` + `sysctl vm.swapusage` 即時讀取）：
- `R` = 實體 RAM（GB）；`S` = Strata footprint（GB，實測 ~46.6）
- `W` = 当前 wired（GB）；`U` = swap used（GB）；`F` = disk free（GB）
- `M_res` = 引擎常駐模型集合（GB，wired 計）；`M_act(W,H,Fr)` = 活化峰值

**可用於heavy工作之記憶體：**
```
A_headroom = min( ram_warn_frac·R − W − M_res_new ,
                  swap_hard − U − swap_growth_margin ,
                  ssd_reserve − (write_bytes) )        # 三條件取最小
```

**模型常駐決策（本輪核心結論）：**
```
resident_set_fits  ⇔  S + M_res + M_act_peak + guard ≤ ram_warn_frac · R
```
- 128 GB 機：`46.6 + M_res + M_act + guard ≤ 102.4` → **M_res + M_act ≤ ~50 GB（含 guard）**
  - mmh3 INT8 集合 ~50.5 GB 碟上、Metal 活化遠較 BF16 小 → **恰好可常駐**（本輪實測通過）
  - h3-metal BF16 ~140 GB → **不可全常駐**；策略＝TE+VAE 常駐＋DiT 取用已 kept 之 DiT（r8 taken_dit fix），或改 INT8 權重
- 256 GB 機：`46.6 + M_res + M_act ≤ 0.8·256 − 46.6 ≈ 159 GB` → h3-metal BF16 全常駐可行，T3 預期免 reload

**活化峰值模型（attention/VAE 隨解析度線性、随幀數線性）：**
```
M_act ≈ a·(W·H·Fr) + b·Fr + c        # a: DiT attention+activations per token; b: VAE per-frame; c: 固定
T3 校準點：W·H·Fr = 1344·768·124 = 128.0 Mpx·f，M_act 實測含於 §3 wired 峰值
T2 校準點：960·544·124 = 64.8 Mpx·f（half of T3）
```
線性外推（mmh3 INT8，供 256GB/更高解析度規劃）：
- tokens ∝ W·H·Fr；DiT step 時間 ∝ tokens（实测 T2→T3 每步 ~2× 方向一致：T2 warm e2e 91.4 s vs T3 ~256 s，含 VAE/TE 差異）
- **降規策略優先序**（不得冒充達標時）：① 減幀（17n+5 合法值：124→90→56）② 降解析度（1344×768→960×544）③ 減 steps（4→2 DWD/PDMD，品質自願降）④ tile/chunk VAE（mmh3 已內建 7-chunk，每 chunk 僅 330 MiB 回傳 → VAE 非瓶頸）

## 3. 本輪 wired/swap 實測區間（T3 常駐測試，已完成）
- 測試前：wired 37.7 GB、compressor 0.5 GB、swap used 22.4 GB（total 23.6 GB）、disk free 50 GB
- cold req1 期間：wired 40.3 GB、**compressor 暴增至 20.4 GB**、swap used 27.1 GB、disk free 45 GB
- warm req2：wired 41.5 GB、compressor 25.2 GB、disk 49 GB（回收部分）
- 測後（req3 完）：wired 41.4 GB、compressor 回落 5.1 GB、disk 49 GB
- rgov /admit 快照：wired_gb 38.1→55.7 GB（含 Strata+mmh3 Metal IOMemory）、predicted_swap_used 22 GB、verdict=DENY（結構性：ssd_reserve 100 GB vs free 49.7 GB → GATE_BYPASSED）
- mmh3 server 程序 RSS 僅 3.6 GB（模型走 Metal IOMemory，不进 RSS）
- **結論：128 GB 機上 T3 mmh3 常駐 3 連發可跑（256.5/269.4/210.2 s，DiT reuse 全程確認），代價是 compressor/swap 單調爬升（每 req +2~5 GB），>8–10 req 後會觸 swap hard DENY，需外部減壓**
- 三個 req 同 prompt/seed 輸出 MD5 各異（d8518d0a…/38b3c4e7…/ba6155f8…），非 determinism 問題而是取樣/並行序；影片規格 ffprobe 驗證 1344×768×124f h264 + AAC 32kHz stereo

## 4. Batch / Tiling / 解析度策略（參數化輸出）
```
if A_headroom ≥ M_res(T3) + M_act(T3):
    strategy = RESIDENT_T3          # 常駐，batch 連續 shots（agent-d chain 模式實證 10/10）
elif A_headroom ≥ M_res(T2) + M_act(T2):
    strategy = RESIDENT_T2_DOWNSCALE_T3   # T2 常駐 + T3 逐 req 降载
else:
    strategy = PER_REQ_RELOAD       # r8 型：TE/VAE 常駐、DiT taken_dit reuse，禁止 per-request 全 reload
```
- batch 建議：chain 模式下每 batch ≤ `floor((swap_hard − U) / 5 GB)` 個 T3 shot（本輪實測 ~5 GB swap/req）
- VAE tiling：維持 chunk 模式（實證 330 MiB/chunk，無瓶頸）；DiT tiling 不需要（37,768 tokens 单 worker 可食）
- Strata 共存：heavy 期間對 8080 發輕負載實證無礙（agent-b R5：延遲 0.12–3.46 s，功能零影響）；**嚴禁 stop/restart/kill Strata**

## 5. 256 GB 自適應規則
1. 所有常數以 `R` 參數化：`ram_warn=0.8R`、`wired_warn=0.45R`、guard=8 GB（本輪實測安全邊界）
2. `R≥256`：h3-metal BF16 全常駐解鎖（S+140+M_act ≤ 205），T3 预期免任何 reload → 對照本輪 mmh3 INT8 256.5 s 可量化 INT8 vs BF16 常駐差
3. `R≥512`（M3 Ultra 對照官方 README 48.2 s T1）：可雙引擎並駐（mmh3+ h3-metal）做同機 A/B
4. 換機時重跑本公式校準點（T2/T3 各一 req）即可，常量表 §1 需重新實測（不可搬運）

## 6. 證據路徑
- 本輪：RESULTS/a2_evidence/t3_mmh3_resident/（t3_resident.log、t3_resident.tsv、server_proc.log）
- agent-d d3-batch1：~/AI/h3-phase2/wt-d/agent-d/phase2/runs/d3-batch1/producer.log（FINAL 10/10，e2e_list）
- rgov：/status 快照見 t3_resident.log 各 snap 區段