# Mac 512×288 / 22-frame FL2VA Pose stage ownership

Source-only, independent of RGB borrow, after-encode trim, grouped canvas
and bounded DiT. No model tensor payload was loaded or device constructed.

| Phase | Active ownership and ceiling evidence |
|---|---|
| Text | Supplied context of six BF16 rows ×5120 = 61,440 bytes of tensor payload; no text tower, picture/reference or LoRA for this exact recipe. Mapping a safetensors header is not touching its whole payload. |
| Pose decode + encode | One RGB canvas payload 38,928,384 B on host at FP32 and separate upload to Metal; optional independent patches address extra upload copy and group size, not live VAE activations. Video VAE checkpoint encoder spans 360,742,336 B by header, not loaded packing/activation peak. Encode returns host latent 387,072 B; the clip and encoder explicitly drop in generation.rs before PreparedControl loads. |
| Control + sampling | PreparedControl retains projection/features and source metadata for ten slots. Union entire file 4,531,220,608 B; largest header block 504,728,352 B, DiT path largest block span 1,158,084,896 B of ~20.97 GB total, both before alignment/repack/dequant/workspace. Existing ControlNet/DiT blocks can overlap; streaming slab, driver allocation, retention and pool occupancy need native evidence. No claim those file bytes become independent physical allocations. |
| Video + MP4 | Existing default prepares VideoToolbox before sampling: hardware session preparation + shared NV12 conversion context persists across Pose and DiT. Opt-in native MP4 only `MMH3_METAL_POSE_DEFER_VT=1` leaves CPU spec/destination/AAC validation early, creates actual VT only after sample returns and original guard passes. No model math/output parameters change. Video VAE decoder header spans 2,450,217,088 B; streaming emits chunks to the same native encoder; decoder drops after last chunk. VT startup fault detection is delayed by this isolated option. |
| Audio/finalize | After video decoder drops, original phase sweep fences/returns idle Metal buffers, then audio VAE decodes and drops before AAC and finish. Audio decoder prefix 259,401,696 B excluding shared/other checkpoint entries. MP4 session owns compressed packets/media encoder until finish; actual encode/decode peaks and any Metal driver/IOSurface reservations are unmeasured. |

中文結論：提早準備硬體編碼器與採樣重疊是可由原碼直接證實的生命週期問題。
調整不涉及骨架、生成數學或已驗證的四項候選，並保留原預設與安全閘。
不能拿檔頭、malloc 理論值或 Metal 建議工作集直接當物理峰值；36.22 GiB 原入場條件不變。
本輪只有 CPU policy tests 和 Metal 原生路徑編譯，未做實片、未測節省量、未部署。
