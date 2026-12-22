# R3 G4.1：統一 H3 實體空閒口徑 / Unified H3 strict-free accounting

**裁決 PARTIAL / Verdict: PARTIAL.** Exact R3 baseline: `5f44ca32691e38b19417d308c20d3adf2bdddff7`. The tested Swift blob is `38cb8982d0078a3d4f9859aa5f45bb7b505fe920`. No changes outside that product file.

## 中文

Darwin 的 Mach `free_count` 已含 speculative（預讀）頁。舊 H3 硬閘直接用了這個數字，動態監測則先扣除預讀頁。兩條原生路徑現共用同一種受檢查的快照與算法，只扣除一次；Mach 失敗、回覆太短或計數不合理時，仍回報未知並拒絕放行。Director 原先就讀取已扣除預讀頁的 `vm_stat`「Pages free」，不必再扣一次。

Mac 原生 Rust／Swift 編譯檢查 **PASS，5.77 秒，退出碼 0**。第一次監測包裝器誤讀 Swap 欄位，在編譯器產生任何輸出前停止自己的 Cargo（退出碼 143）；這是監測腳本錯誤，不是系統記憶體不足或編譯失敗。修正讀值並重新取得三筆前置資料後，第二次才真正完成編譯。五筆前置及期間觀測：實體空閒約 49.11–49.65 GiB、壓力等級 1、Swap 373.50 MiB、Swapout 無增量，Strata 健康檢查皆 HTTP 200。

未改 23 GiB 程序上限、36.22 GiB 安全門檻或 Director 政策。未啟動 GPU、影片或改動常駐服務。硬閘、動態監測與 Director 的實機同時取樣對照仍 **NOT_VERIFIED**。既有 22 幀腳本選的是 DiT INT8 ConvRot 權重，但沒指定線性精度或 packed FFN；實際 fused 路徑仍未驗證。

## English

Darwin Mach `free_count` includes speculative read-ahead pages. The old hard gate counted them, while dynamic monitoring already removed them. Both native call sites now share a guarded snapshot and exactly one subtraction. A failed or short Mach response or incompatible counters remain unknown and fail closed. Director already reads the adjusted `vm_stat` “Pages free” field; it must not subtract speculative pages again.

Native Mac Rust/Swift check **PASS**, 5.77 seconds, exit 0. An initial monitor-wrapper bug misread the swap field and terminated only its own Cargo process before compiler output (exit 143); this was not a compilation or memory-pressure finding. With the field extraction corrected and three fresh preflight samples, the check completed. Five preflight/in-run samples showed approximately 49.11–49.65 GiB strict free, pressure level 1, 373.50 MiB swap, no increase in swap-outs, and Strata health HTTP 200.

The 23 GiB process cap, 36.22 GiB safety threshold, and Director policy are unchanged. No GPU inference, video generation or persistent service change. A live three-way hard/dynamic/Director comparison remains **NOT_VERIFIED**. The prepared 22-frame script names DiT INT8 ConvRot weights but does not set linear precision or packed FFN flags; actual fused routing remains unverified.

## Evidence / 證據

- Command: `cargo check --locked --offline --jobs 1 --features metal-managed-video -p mmh3`
- Corrected native build log SHA-256: `80cf6eea5e4630466342f6b33a48ad598d02c86ac89b7129ca0bd00f0ad7da1a`
- Corrected wrapper status SHA-256: `6a508d881125cdcbdcf135d80eb7a8b6490ff3e8a83ed4d81109d0f6fd4a622a`
- Resource samples SHA-256: `a083727efb795f7a9ba04d20dc4824ccdd12a0af8559c739b71ee05e59f33987`
- Initial stopped wrapper status SHA-256: `5ee0789f0fbb53082ace6cc7175a47356164c34b9b8cac40931e9de8e5e4add5`
- Apple [XNU statistics contract](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h) and [vm_stat implementation](https://github.com/apple-oss-distributions/system_cmds/blob/main/vm_stat/vm_stat.c).
