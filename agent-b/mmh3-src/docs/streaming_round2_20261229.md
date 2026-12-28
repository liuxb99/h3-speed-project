# Mac H3 低記憶體串流配方 Round 2（2026-12-29，基線 87c1fb2）

## 1. VAE-PHASES profiling（實測）
`crates/mmh3-metal/src/vae.rs::decode_chunks` 每 chunk `fill_canvas` 計時：
- 批處理前（per_batch=1，video 逐 tile）：7 chunk × ~6.1 s → VAE 43.5 s，
  美女特寫 total 130.76 s（DiT 82.9 s / VAE 43.5 s / 其餘 ~3 s）。
- 批處理後（video tile 批至 BATCH_TOKENS=16384，與 picture 路徑同）：
  fill_canvas 3.8–4.3 s/chunk → VAE 22.7–29.7 s，total 99–114 s。

## 2. budget 下限根因（非安全限制）
`mmh3-metal::free_bytes()` = min(device free, LIMIT − ALLOCATED)；
`reserve()` 失敗即 `"{bytes} bytes would take this process past its limit"`。
美女特寫 piH3 seed 73001：
- budget 9.15 / 9.2 / 9.25：失敗，latent 分配 812,657,664 B（video latent，
  124f×1344×768 的 latent 張量）無法通過；此時 ALLOCATED 已 ≈8.45 GB
  （TE 串流緩衝 + DiT work buffer + HEADROOM）。
- budget 9.3：rc=0，110.54 s，RSS 6,070,894,592 B；9.4：110.98 s。
- 下限 ≈9.27 GiB（此機台、Strata 常駐、此尺寸）；PDMD streaming 需
  budget 12（LoRA + int8-fp16 attention）→ 99.32–101.65 s，RSS ~6.09 GB。

## 3. 五任務 streaming 實測（1344×768×124f，單路）

| 任務 | 配方 | real | 最大 RSS | peak footprint | DiT 步 | VAE 解碼 |
|---|---|---|---|---|---|---|
| 美女特寫 73001 | piH3 b10 | 112.89 s | 6,071,353,344 B | 18,977,771,552 B | 41.5+41.6 | 26.9 |
| 江南夜雨 73002 | piH3 b10 | 110.17 s | 6,080,692,224 B | 19,134,369,872 B | 39.7+40.4 | 27.0 |
| 單人舞蹈 73003 | piH3 b10 | 109.76 s | 6,082,592,768 B | 19,127,209,968 B | 40.0+40.1 | 26.4 |
| 雙人舞蹈 73004 | piH3 b10 | 114.29 s | 6,087,147,520 B | 19,595,956,256 B | 40.7+42.5 | 27.4 |
| 圖生視頻 73005 | piH3 b10 | 118.54 s | 6,700,793,856 B | 20,367,020,640 B | 44.7+45.7 | 24.1 |
| 美女特寫 73001 | PDMD b12 | 99.32 s | 6,087,475,200 B | 20,512,150,280 B | 36.2+36.1 | 22.7 |
| 江南夜雨 73002 | PDMD b12 | 100.52 s | 6,090,850,304 B | 20,504,990,328 B | 36.3+36.6 | 23.8 |
| 單人舞蹈 73003 | PDMD b12 | 100.83 s | 6,109,970,432 B | 20,498,092,664 B | 36.4+36.6 | 23.6 |
| 雙人舞蹈 73004 | PDMD b12 | 101.65 s | 6,096,928,768 B | 20,497,978,048 B | 37.0+37.4 | 22.7 |

常規（無 budget）對照：piH3 130.35–134.09 s，RSS 24.48 GB；
PDMD 125.60–136.37 s，RSS 23.68–24.48 GB。
指標口徑：RSS = `time -l` maximum resident set size；peak footprint =
`time -l` peak memory footprint（含 Metal IOMemory 區間，不同於 RSS）；
全機 `vm_stat` 在 streaming 前後 free 約 814–866k 頁、wired 約 1.897M 頁，
推理結束 free 回升；Swap 基線不變（全程未量測到 Swapout 增量需以
`vm_stat` pages reactivated / swapouts 差值確認，見待辦）。

## 4. 全影片畫質（不只 frame 62）
piH3 streaming 抽樣 t=0.25 / 1.3 / 2.5 / 3.8 / 5.1 s 人工評估：
單人舞蹈各時刻 4/5（單人全身、無多餘肢體、水袖/裙擺運動模糊為設計內
鬼影）；雙人舞蹈 t=2.5 4/5（兩人 distinct、遮擋自然）。未以自主評分
宣稱電影級通過，待使用者觀看。

## 5. 下一輪瓶頸
DiT 兩步 72–90 s 佔總耗時 65–75%；VAE 已壓至 22–27 s。
下一輪：DiT step 內部（attention routed 17–21% 的 dense 部分、
Metal kernel 同步、TE/DiT 串流預讀）與 VAE 23 s 內殘餘（write_frames
與 emit 寫入）。目標：一般/單人 ≤90 s。
