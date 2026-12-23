# Mac Metal / ODA CUDA NVFP4 same-input oracle, 2026-12-23

Frozen Mac implementation: 91f2e875481ab564203a5e3546097a76650ab3c6 (16 MiB decode tile, 8.562 s). This successor only adds reference-input export and cross-platform test evidence; no production numerical or quality threshold changes. Independent ODA TELA native engine source/worktree HEAD 050abf370b104236a7660d62bf310293a3fb7fa2, compiled oracle linked to existing build-sm120 native static libraries, not the exact historical R79 production executable. NVIDIA RTX 5060 Ti, CUDA 13.3. Mac native Metal and ODA use byte-identical explicit input: 421 IDs, 3 axis-major float32 positions, one 128×544 RGB picture, vision span [7,75), 8×34 patch grid, no final norm. 215660-byte input SHA256 6b012bc97cecf03a1a4804cf59e2d239816017cccc99ad4992460abe8df1d396. Private assets/output bytes not committed. Oracle executable SHA256 39b761ddb204ee83d7be5737f1e7a1a02a81ac76d4d4885ae98fefe08fc395b3.

| Actual measurement | Global cosine | Minimum token | Token 81 |
|---|---:|---:|---:|
| Mac tiled NVFP4 versus Mac INT8 | .999543 | .930078 (#81) | .930078 |
| ODA CUDA NVFP4 versus ODA INT8 | .99903011 | .62438670 (#18) | .92808619 |
| Mac INT8 versus ODA INT8 | .99993011 | .65131536 (#18) | .99854132 |
| Mac NVFP4 versus ODA NVFP4 | .99935513 | .93295718 (#41) | .94327381 |

ODA NVFP4 load 50.961 s (host spill), encode 6.069 s; INT8 load .092 s (mmap), encode 12.792 s. Each native oracle exited 0, exactly 2,155,520 finite BF16 values, GPU used/free 130/15921 MiB before/after; 11 GiB budget. NVFP4 context SHA 17a0a03766b8a4df35f96300bc05f360a804f1e15bce19c49a9cfaedd58681de; INT8 c409a672115171c0443e0c4fb0da3833368f725ac6174172f79267c4967bb72e. Mac rerun with cross-platform diagnostic: INT8 1.361 s, tiled NVFP4 8.716 s; same-context cumulative Metal peak 4107845632 B, pool release leaves 786432 B baseline, host normal pressure, Swap 406.56 MiB unchanged and swapout 132566219 unchanged; Strata health 200, four 262144-token slots. Existing 0.95 minimum gate failed, exit 101. Timings are not equal-cache end-to-end benchmarks.

Cross-platform token #81 reproduces on independent CUDA, so an exclusively Metal-specific defect is not established; quantization/activation precision and final-layer sensitivity remain plausible. Conversely token #18 is a major ODA INT8 discrepancy and is NOT shared by native NVFP4 (Mac vs ODA #18=.99340364). Do not infer all discrepancies are inherent model quantization. ODA source repacks Q/K/V and gate/up to a common global scale and native CUDA projection behavior differs from Mac full-precision reference/tiled path. The minimum gate is unchanged: **FAIL / formal picture-motion quality NOT_VERIFIED**. Further compare individual late-layer suboperations and selectively test higher-precision final layers; no approval based on global cosine alone.

## 中文
本輪以同一份421 token、人物RGB、位置編碼與視覺範圍跨機實測。Mac 第81 token 與 ODA 同樣明顯低於0.95（0.930078／0.92808619）；ODA 的第18 token 在 INT8 比較又有異常，不能把全部差異判為量化固有誤差。保留16MiB tile、原門檻與 frozen SHA。新測試只輸出診斷與證據，並未修改正式推理數學，未啟動 A/B 或正式影片。原圖、權重與實際 tensor 檔均不入 Git。Mac 原生測試仍 exit101，Strata四槽正常、Swapout 無增量。下一階段追查敏感末層、FP8/AWQ及累積差異，必要時局部混合精度，並以實際畫質驗收。
