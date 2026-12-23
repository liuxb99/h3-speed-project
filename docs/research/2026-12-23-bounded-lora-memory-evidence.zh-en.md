# Mac unified-memory evidence / 統一記憶體實測

## Observed, not attributed
A prior native 22-frame smoke completed and its process exited. Strict free changed 44.81→19.83 GiB; file-backed changed 34.63→59.69 GiB; swapouts did not increase. Subsequent ordinary Strata usage coincided with wired ~42 GiB and GPU resources ~38 GiB (overlapping, not additive). The deployed Reclaim action completed in 6.99 s: strict free 15.520→15.513 GiB, wired 42.003→41.989, anonymous 29.180→29.201, compressed 0.624→0.624, file-backed 39.881→39.882, swap 0.397→0.397, normal pressure; swapouts unchanged. No safe known target, no file invalidated, zero credited release. Global differences do not prove attribution or hardware capacity.

22 幀程序退出後 File-backed 增加，不代表 GPU 洩漏，也不能把 File-backed 全部計為可安全回收。後續 wired/GPU 重疊，不得相加。現役 Reclaim 已真正執行，無合格目標，回報 0 GiB。

## Scoped native change
The bounded Metal one-shot path now reads its own LoRA matrix payload through the existing macOS cache-bypass descriptor (F_NOCACHE accepted), at most 1 MiB read chunks, with the same FP32 conversion. It neither forces eviction nor changes the admission gate, model, sampler, or permanent services. It does NOT stream the GPU adapters themselves; resident adapters and cache avoided in real generation remain unquantified.

原生修正只減少一次性 LoRA 權重讀取造成的額外檔案快取，不代表已回收 7.3 GiB，也不代表 GPU adapter 已逐層卸載。拒絕 cache-bypass 或短讀會回報失敗。

## Native Mac CPU/build evidence
- `cargo test --offline --locked -j1 -p mmh3-core --lib uncached_tensor_matches_existing_checkpoint_bytes -- --nocapture`: exit 0; 1/1; 59 tensors, 2,630,628 source bytes, bit-exact FP32 values.
- `cargo build --offline --locked -j1 --features metal --bin mmh3`: exit 0; binary SHA256 a396b59a590e58c8615d6023e68792e7e797e0d6d045bdcc82d36abfa332394b.
- rustfmt unavailable in installed toolchain; no toolchain change.
- GPU A/B result, actual file-cache reduction, peak memory, generation time and service latency under coexistence: NOT_VERIFIED. No video run or service restart in this round.

Apple references: https://developer.apple.com/library/archive/documentation/Performance/Conceptual/FileSystem/Articles/FilePerformance.html ; https://developer.apple.com/documentation/metal/mtlresource/setpurgeablestate(_:) ; https://developer.apple.com/documentation/metal/mtlcommandbuffer
