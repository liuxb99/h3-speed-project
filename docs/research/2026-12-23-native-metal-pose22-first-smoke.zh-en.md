# First Mac native Metal Pose 22-frame smoke, 2026-12-23

**Ruling:** Native pipeline + file integrity PASS, visual/pose quality FAIL, ODA formal parity NOT_VERIFIED. User approved normal standalone native mode with real resource preflight, no synthetic managed receipt, no service changes.

Source candidate local 5f8ad5b (bounded DiT single region), binary SHA256 8c2a7b63fa5e016807a650a8cc9cc091f1b28f272e0456ada74323df1a13eaa9. 512x288, 22 frames, 24 fps, seed43, uniform4, dense, Pose control strength 1/start0/end1, 23 GiB device budget, 1 GiB pool, bounded TE/phase trim and one streamed DiT region. Existing FL2VA, INT8 video VAE, audio VAE and Union2. Input SHA check 4/4; pose excerpt d5d85651599047f01c21ff65e63e5a837db8d6357f2e4a842c5de361ece1ccdc, full input 4aa417dd583ccca9b3f2ec601bd47805f1872b41c6bb01a9e26433a7f8faf525. This functional smoke uses an existing six-token context fixture, not actual reference image/text encoding. Full weight digests remain incomplete; sizes and prior known assets not equivalent to hashes.

Exit 0; wall 21 s; Pose encoding 11.955 s (decode .227, VAE 11.728); step 1/2/3/4 3.1/1.3/1.3/1.3 s, sigma 1/.972973/.923077/.8. Every step 10 injected layers, total 40. Video decode 1.1 s, audio 0.1 s. Up to one region 770768896 bytes; resident blocks 0/52.

Output SHA256 ba034f371c26bde10be67d0d35f1d692a0e2c5ffa04a3f50609144d95e4c52cf (420706 bytes). ffprobe 22/22 H264 yuv420p 512x288 24/1 duration0.916667; AAC stereo 32kHz duration0.916656; full ffmpeg decode exit0. Private output and contact sheet delivered to user, not committed.

| Resource | Measured |
|---|---:|
| Initial strict free | 44.809 GiB |
| Minimum 3-second sampled strict free | 19.045 GiB |
| End strict free | 19.827 GiB |
| Highest reported phase footprint (not lifetime peak) | 5.163 GiB |
| Highest reported trim-before MTL allocation (not lifetime peak) | 1.000 GiB |
| Phase after sampling MTL before -> after | 1039368192 -> 3932160 B |
| Phase after video MTL before -> after | 1073840128 -> 4849664 B |
| Swap used | 406.56 MiB unchanged |
| Swapouts | 132566219 unchanged |
| Pressure | 1 throughout samples |
| Strata endpoint | HTTP200 throughout |

Raw render log SHA256 0f5ff3aae157c3cfa4b75ffa6ae059985b855e49b4db8723dbaf2bea70229426; 7 sampled telemetry rows SHA256 40434d42ca4ccca5b3b11fd446361d0a7426432e7cc1ef13ae3a7e6430effd8b. No OOM or safety stop. Not a lifetime peak measurement or proof of co-resident four simultaneous inference requests. Do not attribute file-backed cache changes as guaranteed reclamation.

Synchronized screen inspection at frames 0/7/14/21: input full-body dancing pose, output localized head-and-shoulder blur with little of required skeleton visible. Therefore visual FAIL, no identity/style/motion acceptance, not ODA parity. No 124-frame attempt. Next use actual ODA reference and prompt (both separately verified exact SHA), Ref2VA with existing Mac native INT8 text encoder, same LoRA adapter candidate, bounded streaming. Native CUDA ODA sampler/precision variants are not assumed equivalent; record differences. Source supports references alongside Pose parameters, but no real combined native run verified. Current strict free after smoke ~19 GiB; existing Monitor preview at 16:07 showed 0 clean eligible files, 16.90 GiB gap, protected/in-use 22.14 GiB. No safe eligible file-cache operation, no unsupported process termination. Retain existing admission and protected services; wait for safe capacity before next actual phase.

## 中文
Mac 第一支真正原生 22 幀 MP4 完成（21 秒），骨架注入 40/40、音畫完整解碼、全程壓力正常／Swapout 不增／8080 健康。四個同步幀實際畫面是局部特寫而非骨架全身動作，畫質及動作 FAIL；FL2VA 六 token 測試上下文不是 ODA 的 Ref2VA 正式同人物配方，不能把功能通過當作正式成果。下一支用真正人物參考圖、提示詞及既有權重驗證，不修改現役服務或降低硬體安全閘。原始素材、影片、模型、二進位不公開。