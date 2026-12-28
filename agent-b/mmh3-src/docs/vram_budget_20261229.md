# Mac H3 低記憶體機制：--vram-budget 實測（2026-12-29）

## 結論
`mmh3 generate --vram-budget 10`（GB）使 DiT/TE 改用分層串流（`load_fitting`：
`keeping 0 of 52 DiT blocks / 0 of 50 TE layers`，按需讀取），1344×768×124f
piH3 2-step + INT8 Video VAE 的最大 RSS 由 24.48 GB 降至約 6.07 GB，
耗時不增反略降，畫質 frame62 人工評估維持 4/5，無鬼影/融合。

## 機制
- `mmh3_metal::set_allocation_limit(budget)`（`src/resident.rs::take_budget`，
  `--vram-budget GB`，main.rs:64）：`free_bytes()` 受 LIMIT 約束，`load` 整體
  載入不合 → `load_fitting` 退回串流（`crates/mmh3-metal/src/dit.rs`）。
- 歷史 8–12 GB 紀錄（AI-Skills `h3-metal-fasth3-video` baseline-grid、
  AI-Movies-go `recipes/mmh3/fasth3-4step/README.md`、agent-a T1/T2）皆為
  小尺寸：768×448×56f / 960×544×124f / 640×352×22f / 832×480，**非**
  1344×768×124f。正式高清以前無 ≤10 GB 實測證據。
- DiT 檔案本身 20,971,520,000 B（`minimax_h3_fl2va_pruned_int8_convrot`），
  整體載入即 RSS 地板 ~24.5 GB。

## 實測（1344×768×124f，piH3 2-step，INT8 Video VAE，單路順序）

| 任務 | budget | real | 最大 RSS | peak footprint | 步耗時 | VAE 解碼 |
|---|---|---|---|---|---|---|
| 美女特寫 seed 73001 | 無（QC） | 130.35 s | 24,483,938,304 B | — | 43.7+43.9 | 39.1 |
| 美女特寫 seed 73001 | 10 | 114.32 s | 6,067,355,648 B | 18,981,015,656 B | 39.6+39.5 | 32.3 |
| 江南夜雨 seed 73002 | 10 | 99.12 s | 6,080,053,248 B | 18,975,936,544 B | 35.1+35.9 | 25.9 |
| 單人舞蹈 seed 73003 | 10 | 127.57 s | 6,066,307,072 B | 18,966,941,800 B | 35.0+37.1 | 52.3 |
| 雙人舞蹈 seed 73004 | 10 | 122.20 s | 6,071,222,272 B | 18,966,810,680 B | 41.3+42.8 | 35.2 |
| 圖生視頻 seed 73005 | 10 | 153.40 s | 6,689,488,896 B | 20,367,217,320 B | 44.2+44.9 | 59.4 |

- budget 16/12：RSS 6.06 GB，real 121.19 / 117.11 s。
- budget 9/8/6/4：`error: 812657664 bytes would take this process past its limit`，
  於 latent 分配階段失敗 → 可用下限 10 GB（此機台、此尺寸、Strata 常駐）。
- 階段耗時分解（QC 無 budget，piH3）：TE ~2–3 s、DiT 載入 0.8–18.6 s（冷啟動
  高）、2 步 ~88–94 s、VAE 解碼 34–39 s；Phase 1 108 s 批次（steps 43.7+43.9、
  VAE 25.9）vs QC 130–146 s 主差在 VAE 解碼 25.9→34–39 s 與冷載入/系統
  壓力（swap 常駐基線 6.1 GB），非配方差異。budget 10 後步耗時 35–44 s、
  VAE 26–59 s（內容相關）。
- 區分指標：RSS（進程最大，常駐基線含 Strata 影響不含）≈6.07 GB；
  peak memory footprint ≈18.97–20.37 GB（`time -l`，含 Metal IOMemory/
  系統回收區間，口徑不同於 RSS）；`vm_stat` 全機：Pages free 約 814–866k
  頁，wired 約 1.897M 頁，推理結束後 free 回升（swap 基線不變）。
- 品質：budget 10 五題 frame62 人工評估皆 4/5（美女 4/5、江南 4/5、
  單人 4/5 單人無融合、雙人 4/5 兩人 distinct、I2V 4/5）；與無 budget
  QC 版 frame62 同分。未自行宣稱電影級通過，待使用者觀看。

## 建議預設（待使用者確認後沉澱）
piH3 2-step + INT8 Video VAE + `--vram-budget 10`（Mac H3 正式高清）；
回滾：去掉 `--vram-budget` 即回整體載入 24.48 GB 版。
