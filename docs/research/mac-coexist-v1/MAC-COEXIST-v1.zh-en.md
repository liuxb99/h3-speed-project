# MAC-COEXIST-v1 — Mac resident coexistence baseline / Mac 常駐共存基準
Frozen 2026-12-24 (Taipei). This is a **resident coexistence and reproducibility evidence baseline**, not a claim of simultaneous active four-stream LLM inference or complete production validation. The successful recordings and exact private local snapshot are retained outside Git; no model weights, private reference pictures or videos are added.

## Measured successful native Metal clips / 已驗證實片
| Case | Native resolution / fps / frames | Time | Peak Metal context | Peak H3 physical footprint | scope |
|---|---|---:|---:|---:|---|
| Single tight BBox reference | 1344×768 /24/22 | 140 s wall | 6.64 GiB | 7.226 GiB | single dancer, visible turn and raised knee PASS |
| Two tight BBox references, different movements | 1344×768 /24/22 | 149 s wall | 6.80 GiB | 7.602 GiB | two visually distinct motions; exact binding PARTIAL |
| C, original R77 pose/ControlNet | 1344×768 /24/124 | 447.881 s measured before_sample→after_audio; isolated wall NOT_VERIFIED | 19.170 GiB | 19.675 GiB | one visible dancer in all 124 frames; 40/40 control injections; exact ODA alignment PARTIAL |

Original MP4 SHA256:
- single22: 5051f88475df67c1bc2ffe77b96908fe3df2ab272aa86348c6d4776ba888aed1
- dual22: f932baf3111bccbab30d3ec9084b0e63889c4f105e539daee5a76cdb06186b7e
- C124: 5d8374e36b92c57453a344860b2486ac6500f2c4ddf0a2aba9b76c6193bf10e1

All three are genuine native MP4s. The first two use separate reference-video canvases (352×608 and 256×576), Pose strength 0: they are not evidence of ControlNet injection. C uses Pose 1.2, RGB budget1536 MiB, block768MiB and original R77 pose. Output 22-f tests RGB budget320MiB. Shared recipe: Ref2VA pruned INT8 ConvRot DiT, bounded Qwen3VL 32B INT8, INT8 video VAE, FP32 audio VAE, seed43, dense attention, shift video12/audio3, LightX2V Turbo LoRA 1.0 /208 adapters, schedule lightx2v4, 4 steps, res_multistep, VRAM cap23 GiB. Measured dynamic pressure/paging/footprint safety retained; initial reference 20 GiB is not an unconditional running cutoff. Native macOS, no new weights.

## Runtime and source provenance / 執行版本
- H3 known source reference: 372fc82b18a2629c0b96fef2f9eeaed4dabbb624. Local current Cargo/src/crates audit: 222/223 tracked files match; local generate.rs differs (blob 632afc37ad28b6a0e8d096755633fa1a4dc22f25). Full exact current source snapshot SHA256 767dd154386e68bf76fd325ede17a0489be9ba943e31b33738ea269cc2ec8e21. Retained native binary SHA256 5f17b745dc462ef81874b4da404ef771bb08adc822228993db6368ab69f396a6. Exact historical build-time binary SHA receipt NOT_VERIFIED; current source snapshot and binary are preserved, not falsely attributed to this Git commit. Earlier recorded native compile command: cargo build --offline --locked -j1 -p mmh3 --features metal (earlier build only).
- Strata main as observed: 3066cd015288d66ca5580bb559300cd354543b1d. Actual resident native binary SHA256 034f65a38ccd96373783c0378d33aa26b4c8806ca57857ef07cd5b1dcd65b7c7; controller package 0.1.77 marker c6957016d3345de2c4e1c8121cbf5f11dc6e0250; actual patched controller runtime archive SHA256 325bd5e78e0e9641f196eec21cf1f1c032d06f3b6cdd18f6b7ca726ebb691c4f. Exact native compile source commit UNKNOWN; controller marker is not proof of all live patches. Actual reclaim code is not fully identical to latest main, preserved locally byte-exact. Qwen4-35B-A3B UD-IQ4_XS, metal, four slots262144, native-KV enabled, MTP mode on/spec3, spec2, prefill4096, reserve512MiB, expert-cache auto, vision; historical INT8 KV baseline, fresh dtype verification NOT_VERIFIED.
- Historical model integrity receipts (not newly rehashed): Turbo LoRA 5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c; Union2 INT8 890af58bb350f0c2f6c409b1c67ea8f4196654297d037769b72de1e6f504c612; video VAE 52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e; audio VAE 8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48; Strata trunk f623486a9c3676439a9a8d3923138d0ec3fc311739cc79fbbc239bd15d5d1f7d, PLE 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4; MTP.strata 33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248. H3 DiT and text encoder full SHA not available in historical receipts, existing local file identities retained; do not call complete hash verification PASS.

## Coexistence and recovery scope / 共存及恢復邊界
Strata showed four configured, idle 262144 slots and healthy API during the successful runs. Each archival recipe explicitly yielded its own H3 job if Strata became active or the measured resource guard failed. The H3 native phase record shows normal pressure, unchanged Swap 406.562 MiB and Swapouts 132566219 during single/dual/C. Example H3 phase telemetry (GiB; these are measured fields, not mutually additive categories):
| case | phase | Free | Wired | Anonymous | Compressed | File-backed | H3 footprint |
|---|---|---:|---:|---:|---:|---:|---:|
| single22 | gate | 10.053 | 4.035 | 32.112 | 5.545 | 75.463 | .002 |
| single22 | after audio | 5.320 | 4.678 | 36.158 | 5.544 | 75.509 | 3.946 |
| dual22 | gate | 9.824 | 4.036 | 32.291 | 5.542 | 75.516 | .002 |
| dual22 | after audio | 4.649 | 6.503 | 34.995 | 5.541 | 75.521 | 4.017 |
| C124 | gate | 19.049 | 4.176 | 43.472 | .623 | 59.888 | .002 |
| C124 | after audio | 10.756 | 5.234 | 50.097 | .939 | 60.182 | 6.827 |

Structured phase/monitor raw evidence, full visual contact sheets, prompts, input identity, model receipts, runtime whitelist and executable files are archived locally with SHA manifest. The preserved recovery utility verifies snapshot checksums and model file identity then stages a new isolated directory only; it does not reboot, kill, download, expose secrets, alter configuration or start services. Live boot/recovery, complete full model SHA, simultaneous active four-stream inference throughput/latency/error rate, long-duration or continuous multi-clip coexistence are NOT_VERIFIED. Subsequent experiments use independent recipes and no modifications to the frozen snapshot. Do not interpret the tag as an engine build or deployment result.

**Offline recovery staging acceptance (actual Mac 2026-12-24):** the local immutable snapshot manifest SHA256 is 3bc19426d5d3b7e7a24b9496718db3ce8964ffee17be137580fb70f4289ee566. The exact utility exited 0, verified all 103 archived file SHA entries, and verified existing identity (size, mtime, inode) for 17 local model/pack assets without redownloading them. It created a fresh isolated restore directory. Both staged native binaries matched the recorded SHA above; staged controller server.py matched actual  d7408af1cb4c650207b862be7f6192d75bbd8cb07e75d77e470de60f14a145f8. No inference or live service changes were made. Full SHA for model assets lacking historical receipts and live boot/cutover remain NOT_VERIFIED. 此為離線復原準備的實機 PASS，不是現役切換 PASS。
