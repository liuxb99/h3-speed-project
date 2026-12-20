# Mac Metal 低記憶體文字塔（研究分支，不是正式配方）

- 預設不改。Metal 原生生成 CLI 在 `MMH3_METAL_BOUNDED_TE=1` 時，文字塔直接逐層串流、不先嘗試全載入、不保留舊層。最多一塊可循環讀檔區，而非三塊；只在既有同步／Metal 已放手後重用。代價是失去跨層讀取重疊；不修改模型、量化、取樣或 CUDA 路徑。
- R83 記錄最大文字層裸張量 487,896,056 B。以此粗估，3→1 少約 0.91 GiB 裸工作區；實際需計對齊。這不是整機 footprint 或完整 MP4 省用量，不能消除 R81 遇到的系統壓力。
- 實機 Metal 既有小型文字塔測試 3/3 PASS。新增受限模式在兩個輸入回合的逐層結果與常駐模式逐位元一致，印證兩層共用 196,608 B 工作區、0/2 層留駐。此 fixture 不是 H3 正式權重或影片驗收；現役 Strata 8080 不改，完整生成 0 次。
- 歷史快速出片於 `h3-speed-project@098af1753d98e5da9753acd85ad6fecc4ba71a8f`：C/Obj-C h3-metal `78b5c57d9b4a9995af10eaff640fa6c46616f128` 使用 FastH3 4 步、BF16 VAE、FC2 INT8 grouped、零參考、無 Pose，960×544／1344×768、124f 各 107.80／188.17 s。原始完整 footprint 35.20／38.05 GB，非 RSS 8.20／6.34 GB。量測標記 GATE_BYPASSED，不是正常安全閘下的共存驗收。
- 另一歷史案例 `17e8b4128580a1340e712915375838c9794d05f3` 是 mmh3（非 h3-metal 或 TELA）FastH3 INT8 ConvRot 常駐；全解析度三次 256.5／269.4／210.2 s，swap 22.4→27.1 GB，同樣 GATE_BYPASSED。兩套本機 checkout 無 Pose ControlNet CLI，不能直接當作原生 Pose production baseline。
- 測試：`cargo check --offline --features metal -p mmh3`；`cargo test --offline -p mmh3-metal --test text_encoder -- --test-threads=1 --nocapture`（執行環境必須可存取 Metal）。
