# Mac NVFP4 tail precision experiment (rejected), 2026-12-23

Frozen fast path remains 91f2e875481ab564203a5e3546097a76650ab3c6. Independent cross-platform oracle evidence 1eb1696031c018223bd789f5897a3155774f5a0f. This explicit research-only path uses a matching INT8 checkpoint for a bounded final block range in the same encoder and existing stream/command lifecycle; it is not enabled by the normal generation path.

| 421-token Mac test | Elapsed s | Global cosine vs INT8 | Minimum token |
|---|---:|---:|---:|
| All packed tiled frozen | 8.562 | .999543 | .930078 (#81) |
| Final 1 block INT8 | 8.476 | .999576 | .930171 (#81) |
| Final 5 blocks INT8 | 7.812 | .999677 | .931510 (#81); #41=.947761 |

All three **FAIL** original minimum >.95, exit 101. Final 5 block test token81 at zero-based layers 39..49: .992014, .989139, .989198, .987827, .985142, .984250, .974418, .968447, .958885, .939909, .931510. Thus bias accumulates before the high-precision tail and is amplified there; replacing only the tail is insufficient, and is not adopted. No fair end-to-end throughput claim from cache-dependent timings. Mixed runs cumulative allocation peak 4107845632 B, final receipt Metal baseline 786432 B, normal pressure, Swap 406.56 MiB and swapout count 132566219 unchanged, 8080 four slots ×262144 healthy. Compile-only test for BF16 oracle added; actual BF16 sequential reference is currently RUNNING, not an acceptance result. It uses the existing BF16 file one uncached 975241216 B weight region, 4 GiB cap, no model download or production fallback. No video quality pass.

## 中文
保持原快速版與0.95門檻。最後1層與最後5層換回同模型INT8均未改善至0.95；尾端原生計算對前段累積差異敏感，不能宣稱單層 Metal 實作有錯或替換尾層已成功。保留失敗反例及可重複測試，不採用此研究版作正式配方。BF16基準只逐層串流、不全模型駐留，測試尚在進行；A/B影片仍未驗。
