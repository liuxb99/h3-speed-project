# Streaming QC 五類任務畫質驗收（2026-12-29，HEAD 7abd936）

配方（全部）：`--schedule pih3 --steps 2 --attention sol --sparse-start 0
--patch minimax_h3_pih3_2step.safetensors --vram-budget 10`，
DiT `minimax_h3_fl2va_pruned_int8_convrot`，Video VAE
`minimax_h3_video_vae_int8_convrot`，1344×768×124f，24 fps，單路順序。
VAE 解碼含 batching（video tile 批至 BATCH_TOKENS=16384）。

## 9.27 GiB budget floor 含義
`mmh3-metal::free_bytes()` = min(裝置可用, LIMIT − ALLOCATED)；
`reserve()` 失敗即 `812,657,664 bytes would take this process past its limit`。
美女 piH3 seed 73001：budget 9.15/9.2/9.25 失敗（latent 分配 812,657,664 B
無法通過，ALLOCATED 已 ≈8.45 GB：TE 串流緩衝 + DiT work buffer + HEADROOM），
9.3 起通過（110.54 s，RSS 6,070,894,592 B）。故 floor ≈9.27 GiB，
係同時存活分配（latent + 串流緩衝）之和，非模型體積、亦非安全限制。

## 五任務實測（Streaming-QC，新跑）

| 任務 | seed | real | 最大 RSS | peak footprint | DiT 步 | VAE 解碼 |
|---|---|---|---|---|---|---|
| 美女特寫 | 73001 | 114.13 s | 6,072,516,608 B | 19,210,457,168 B | 40.5+41.5 | 29.1 |
| 江南夜雨 | 73002 | 112.54 s | 6,080,626,688 B | 18,973,511,784 B | 40.2+41.0 | 28.4 |
| 單人舞蹈 | 73003 | 113.08 s | 6,079,447,040 B | 18,966,401,056 B | 40.0+39.9 | 30.4 |
| 雙人舞蹈 | 73004 | 113.81 s | 6,075,908,096 B | 19,616,436,208 B | 40.0+40.1 | 30.8 |
| 首幀生視頻 | 73005 | 121.12 s | 6,700,515,328 B | 20,366,873,184 B | 43.6+44.2 | 28.7 |

非 Streaming 原配方（同 seed/prompt，2026-12-28）：piH3 美女 130.35 s /
RSS 24,483,938,304 B；江南 130.85 s / 24,479,580,160 B；單人 134.09 s /
24,483,397,632 B；雙人 ~136 s / 24.48 GB；圖生視頻 153.40 s /
6,689,488,896 B。Streaming 耗時 −12%~−20%，RSS −75%。

全機 `vm_stat`（pre→post，頁數）：五任務 Swapouts 全部不變
（136,955,000，零新增 Swapout）；Pages free 1,187,200→1,565,644（中間
波動 ±200k 頁）；Pages wired down 2,033,540–2,363,678（波動 ±160k 頁）；
compressor ~42.8–43.1k 頁。RSS 與 footprint 口徑分開：
RSS = `time -l` maximum resident set size（~6.07–6.70 GB）；
peak footprint = `time -l` peak memory footprint（~18.97–20.37 GB，
含 Metal IOMemory 區間，不同於 RSS）；Metal 記憶體未另以獨立計數器
量測，log 僅記錄 `Metal DiT INT8-weight products: Int8, attention: Fp16`。

## 畫質驗收（抽幀 t=0.25/1.3/2.5/3.8/5.1 s 人工評估，非 rc=0/ffprobe）
- 美女特寫 streaming：t=2.5 五官/皮膚/髮絲/表情 4.5/5，無鬼影；t=5.1
  身份鎖定、無 flicker/morph/ghost 4/5。
- 江南夜雨 streaming：燈籠 5/5、倒影 4/5、電影光影 5/5，整體 4/5；
  雨絲僅 2/5（以霧/濕地暗示雨，空氣中無明顯雨線）；遠景背景 3/5。
- 單人舞蹈 streaming：t=1.3 全身單人、無多餘肢體 4/5。
- 雙人舞蹈 streaming：t=3.8 兩人 distinct、4 肢、無融合 5/5。
- 首幀生視頻 streaming：t=2.5 身份 5/5；t=5.1 銀/金袍、額頭紅印、
  珍珠耳飾一致，無 identity drift/morph/ghost 4/5。
非 Streaming 同題 frame 62 對照：結構相同，Streaming 畫質無可見退化。
最終電影級判定由使用者親自觀看 MP4 決定。

產出：`~/Library/Mac-H3-Streaming-QC/{01_beauty,02_jiangnan,03_solo,
04_duo,05_i2v}_stream.mp4`（原始 MP4，未壓縮、未降解析度）。
