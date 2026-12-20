# Mac Metal 低記憶體文字塔（研究分支，不是正式配方）

- 預設不改。Metal 原生生成 CLI 在 `MMH3_METAL_BOUNDED_TE=1` 時，文字塔直接逐層串流、不先嘗試全載入、不保留舊層。最多一塊可循環讀檔區，而非三塊；只在既有同步／Metal 已放手後重用。代價是失去跨層讀取重疊；不修改模型、量化、取樣或 CUDA 路徑。
- R83 記錄最大文字層裸張量 487,896,056 B。以此粗估，3→1 少約 0.91 GiB 裸工作區；實際需計對齊。這不是整機 footprint 或完整 MP4 省用量，不能消除 R81 遇到的系統壓力。
- 實機 Metal 既有小型文字塔測試 3/3 PASS。新增受限模式在兩個輸入回合的逐層結果與常駐模式逐位元一致，印證兩層共用 196,608 B 工作區、0/2 層留駐。此 fixture 不是 H3 正式權重或影片驗收；現役 Strata 8080 不改，完整生成 0 次。
- 歷史快速出片於 `h3-speed-project@098af1753d98e5da9753acd85ad6fecc4ba71a8f`：C/Obj-C h3-metal `78b5c57d9b4a9995af10eaff640fa6c46616f128` 使用 FastH3 4 步、BF16 VAE、FC2 INT8 grouped、零參考、無 Pose，960×544／1344×768、124f 各 107.80／188.17 s。原始完整 footprint 35.20／38.05 GB，非 RSS 8.20／6.34 GB。量測標記 GATE_BYPASSED，不是正常安全閘下的共存驗收。
- 另一歷史案例 `17e8b4128580a1340e712915375838c9794d05f3` 是 mmh3（非 h3-metal 或 TELA）FastH3 INT8 ConvRot 常駐；全解析度三次 256.5／269.4／210.2 s，swap 22.4→27.1 GB，同樣 GATE_BYPASSED。兩套本機 checkout 無 Pose ControlNet CLI，不能直接當作原生 Pose production baseline。
- 測試：`cargo check --offline --features metal -p mmh3`；`cargo test --offline -p mmh3-metal --test text_encoder -- --test-threads=1 --nocapture`（執行環境必須可存取 Metal）。

## 歷史基準不能與 Metal Pose 共用驗收結論

| 證據 | 實際路徑與驗收邊界 |
|---|---|
| [12/06 h3.c lead R05/R07](https://github.com/liuxb99/h3.c/commit/da945e70ac72211bf30808a8a16b0c3790a1d798) | h3-unified IQ1_S GGUF Metal，外部 cond 檔（不計原生文字塔進峰值）；448×256×22f 六步 228.5 s、9.7 GB、swap 增量 0、Strata health 不變；兩步 124f 梯級 307 s、7.74 GB、swap +798 MB，但視覺仍是均勻紋理、無可辨識物體。不是正式舞片。 |
| [12/11 h3-metal T2/T3](https://github.com/liuxb99/h3-speed-project/commit/098af1753d98e5da9753acd85ad6fecc4ba71a8f) | 既有兩支 MP4 用 ffprobe 確認 960×544／1344×768，都是 124f/24 FPS。C/Obj-C FastH3 四步；原始 107.80／188.17 s 證據在 `agent-a/runs/t{2,3}/bench.log`。不含 Pose、無影像參考；GATE_BYPASSED。 |
| [12/12 mmh3 常駐 T3](https://github.com/liuxb99/h3-speed-project/commit/17e8b4128580a1340e712915375838c9794d05f3) | Rust/Swift FastH3 INT8 ConvRot；`agent-a/MEMORY_BUDGET.md` §3 記載 SSD 閘拒絕後 GATE_BYPASSED、compressor 升至 20–25 GB、swap 22.4→27.1 GB。不是低峰值的共存量測，也未驗 Pose。 |

以 [TELA 0.5.20 Pose CUDA baseline](https://github.com/liuxb99/tela/commit/181e218e45b15e0d383b516f39f5855f22948f0a) 為移植真值：`native/src/models/h3/pipeline/encode.cpp:337–350` 是控制輸入處理；`controlnet.cpp:142,192,237,256–309` 是權重標頭、載入、token 規則、prepare/begin/inject。規則可參考，模型與 runtime 路徑要求 CUDA streams、BF16 CUDA 介面、裝置複製；[TELA main](https://github.com/liuxb99/tela/commit/a4505ac8750b4db89b52a2adb906fae63c481898) 的 `native/CMakeLists.txt:16,40` 同樣明確要求 CUDA。

Mac 的既有 mmh3 可重用 `mmh3-input-videotoolbox/src/lib.rs:225` 影片解碼、`mmh3-metal/src/video_encoder.rs:416` clip VAE；`src/generation.rs:1308+` 現有 clip 條件使用 posterior sample 及噪聲，不能當作 ControlNet。實際缺口是 Union 2 載入與 Metal 控制分支前向、依 packed layout 把 skip 加回正確的影片 token；找不到已完成的 Metal ControlNet 實作或本機 Union 權重。這不是改 CLI 就能補，也不代表 mmh3 的有界文字塔改善已打通 Pose。**無新的完整生成，實際原生 Metal Pose 維持 NOT_VERIFIED。**

## 原生階段回收

單次 `mmh3 generate` 可搭配 `MMH3_METAL_BOUNDED_TE=1 MMH3_METAL_TRIM_PHASES=1`。後者在取樣開始、文字條件完成、取樣結束、影片解碼完成後等待既有 Metal queue，只放掉已退休的暫存配置，不釋放仍存活的權重或 tensor。預設關閉，不更改 fast/sparse/AnyFlow2 採樣，既有 `--vram-budget` 只計本程序配置、不可代替外部系統閘。CLI 依序列印 RSS、Mach physical footprint、Metal allocated、已釋放 pool、全系統 swap 和 Darwin pressure level；缺失值以 None 表示。

實機小型 fixture（非正式模型）：pool 精確釋放 4,194,304 B，Metal allocation 4,653,056→458,752 B；連續第二次 trim 釋放 0 B，live array 逐位元正確。系統 swap 23,996,596,224 B、Darwin pressure 1 不變；第一次 fence 周期 physical footprint 反而由 8,733,392→131,023,568 B（不得以 Metal bytes 回落聲稱整機 footprint 降低），RSS 17,596,416→17,858,560 B。既有 memory/budget/text_encoder Metal 測試 6/6、CLI check 通過，Strata 8080 前後 HTTP 200。真實 Pose 模型與完整 H3 新出片皆未測。

有界文字串流現檢查每個權重檔描述子的 F_NOCACHE 確實成功；拒絕時在首層前硬停，不悄悄走普通頁快取。只限 opt-in 有界模式；一般串流和 Linux O_DIRECT 語意不改。實機 Metal 有界文字塔等價測試、CPU 串流／DirectFile 4/4 均過。實際 TE INT8 和 FL2VA INT8 檔案在 Mac 本機確認存在，唯讀開啟設定 F_NOCACHE 回傳 0，未讀取權重資料；不代表 12/20 的 RAM 壓力源因已被證實。
