# Mac actual BF16 baseline and same-layer operator evidence, Dec 23 2026

Independent original BF16 slab (existing 51.506 GB checkpoint, one uncached 975241216 B weight region, no full-model residency): all 50 blocks, 421×5120 finite output, exit 0, 1046.003 s. Metal peak 4107583488 B (3.825 GiB); observed per-layer physical footprint 1878345600..1882539928 B (max 1.753 GiB); release receipt leaves 9175040 B before test process exit. File-backed 67.559→67.923 GiB (+0.364), within-stage 67.570..67.935; strict free 4.296→3.957 GiB (within-stage 2.110..2.554); pressure normal, Swap 406.56 MiB and swapout 132566219 unchanged. The result establishes bounded streamed reference correctness and cache behavior, not visual acceptance.

| Actual reference | global cosine | min per-token | token 81 |
|---|---:|---:|---:|
| Metal BF16 vs Metal INT8 | .99993877 | .99585073 (row280) | .99734853 |
| Metal BF16 vs Metal NVFP4 tiled | .99962249 | .94927993 (row81) | .94927993 |

INT8 is the preferred numerically verified candidate; NVFP4 remains FAIL (< .95), not rounded to pass. Original BF16 slab alone is too slow for a 120-s entire video.

## Same exact zero-based block48 residual, original SHA9b8a1c1577f6856c9a23ec242fd7321601abf0d60ad523e4d00796def5196792 (421×5120)

Native GPU real Q weight MPP vs old slab (8192×5120 BF16, 2 rows): cosine 1.000000000, relL2 2.4e-7, max_abs 1.907e-6, peak105431040 B, exit0. First-use MPP 381ms vs ref140ms includes different warmup/library compile; not fair speed. Real same-input block replay:

| Mac block | elapsed incl load/trace | peak Metal B | footprint B |
|---|---:|---:|---:|
| NVFP4 tiled | 1.048s | 608223232 | 835224512 |
| BF16 original slab | 29.647s | 1326432256 | 1555154552 |
| BF16 direct MPP | 24.469s | 1221623808 | 1448150480 |

All exit 0 with health, pressure normal, no swapout. Same-input BF16 slab vs direct MPP output over all 2,155,520 values: cosine .9999999999998808, relative L2 1.578145e-7, max absolute .00010300. MPP preserves actual same-layer arithmetic to measured precision and reduces peak, but one slow streamed layer alone is not evidence of a fast full encoder. Need separate loader/compute timing before adoption.

Same ODA NVFP4 input replay by Mac NVFP4, selected row81: exact input cosine1/L2=0; input_norm .9999986370/L2=.001652; QKV .99944963/.033937 (layout not independently canonicalized, not sole verdict); attention .99775627/.070342; o_proj .99507660/.107836; after_attention .99966234/.027381; post_norm .99892323/.046617; swiglu .99449383/.104795; down_proj .99382483/.111204; after_mlp .99932796/.037103 max_abs1.32431030. Thus same-weight operator-level errors are far smaller than the cumulative final token difference. In the same Mac BF16/NVFP4 block, Q/K RoPE preserves the numerical similarity from preceding norms (cosine differ <3e-10; no rotary discontinuity). Raw input RMSNorm comparison between different checkpoint gammas appears large (.833208); independent actual CPU RMSNorm using exact input and each checkpoint gamma confirms Metal implementation: relative L2 BF16 input 5.45e-8, NVFP4 input 6.12e-8; BF16 postnorm 3.43e-8, NVFP4 postnorm 9.71e-8. Source gamma vectors genuinely differ: input relL2 1.924199331; postnorm .143810917. This is not evidence of a Metal norm bug; AWQ compensation likely involved. CPU test exit0. No claim that every discrepancy is inherent: differing CUDA activation quantization/rounding, fused projection scales, and cumulative behavior still matter.

## Complete 50-block traces

Mac INT8 1.878s, NVFP4 tiled 9.012s with trace; final F32 SHA exact match earlier uninstrumented context for both (INT8 e315c52dcf4d25afdd4ca666dadafdc43901c515ecdf030f1dad732d5b2fdcfd, NVFP4 6c1a28857df64215c58d6587128e59407658d83e047c9987509fb9441ca19f51). Same cumulative peak4107583488 B, release786432 B, pressure1, zero swapout, Strata four 256K slots healthy. File-backed changes INT8 +3651 pages=0.0557GiB; NVFP4 +4200 pages=.0641GiB using 16KiB pages. Cache states are different; no proof of cold model cache reclaim.

Token81 layer progression (zero-based): Mac INT8 vs NVFP4 L0 .99989094/L2 .020851, L19 .99662549/.082097, L39 .99201413/.131213, L44 .98424983/.190658, L45 .97281595/.234933, L47 .95755017/.299260, L48 .93793228/.348697, L49 .93007750/.367385 max abs14.567398. ODA NVFP4 vs Mac NVFP4 same starting full input but own independent residual histories: L0 .99991782/.016264, L39 .99616961/.087511, L44 .99372026/.114909, L45 .97114316/.242461, L47 .95288232/.319517, L49 .94342851/.334745. This identifies accumulation and late sensitivity, not a sole final-block arithmetic defect. Selected records 396 Mac comparison and 301 ODA comparison. Do not equate high overall cosine with min-token PASS. No footage claimed.

## 中文
全部真實 BF16 基準已完成；原始 INT8 通過 .95 最差 token、NVFP4 .94927993 仍失敗，不降標準。BF16 原始速度無法滿足120秒，MPP 同 residual 數值已通過，但仍需分離讀取／運算時間，所以不盲目替代正式配方。精確同 residual 指向跨平台 projection/量化差異逐層累積；RMSNorm 以兩套實際 gamma 和獨立 CPU 算式驗證皆正確，RoPE 亦沒有突然放大。INT8 全50層追蹤保持先前原始輸出完全相同、檔案快取增量很小，下一步以有界 INT8 正常 pipeline 作 A/B 候選，實際資源與畫質尚未放行。避免任何強制 purge、重啟或模型同時常駐。
