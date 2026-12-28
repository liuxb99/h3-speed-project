# Mac existing managed mmh3: same video checkpoint still compatibility (2026-12-28)

## Existing engine identity and source
Prior actual binary b50f6522b30b348f2ecc26878b71c21815ab563d4660fb81c4fcb3eb95061ea0, evidence parent 95aae5b2baad7d5b66335bcc043b99c17ec4bf89, actual native build source ff48c8a4ee68031487b5f03ce51d0e0297e5f828. Earlier offline native managed build was 26.69s and lease negative controls. Existing mmh3 uses native INT8 convrot checkpoint, not the alternate h3-metal BF16/F32 sharded model. Actual historical mmh3 weight metadata: text 27,141,342,152B, diffusion 20,970,379,616B, video VAE 2,797,685,328B, audio 605,254,808B. No payload read, no new weights. Current h3-metal HF shard root incomplete; not used here. Existing production binary and managed Director one-shot remains unmodified.

## Actual source candidate aaafc0ae55a8ff737ee4ea50733390353b2be529
- core explicit frames=1/image-vae=off T1/audio0 and square512/768/1024, old GenerationShape::new(...,1) still snaps to 5; video shape old22→7/audio37,124→37/audio207 untouched.
- Native Metal PreparedText explicit forward video still uses the same loaded full-video checkpoint, prompt-only dense, no refs/sparse/shard/stream/control/image checkpoint. Audio target empty, no audio patch projection or output loop/unpack, one video timestep; shared joint model AdaLN projection can still hold unused modality entries. No claim all model math is literally without any audio-related parameter.
- Existing MetalVideoDecoder already recognizes latent T1, one chunk and last pixel frame, uses original video VAE. Explicit wrapper refuses image VAE or lazy load, fences both actual canvas/weight queues.
- ResidentVideoPair moves actual pre-existing MetalDit/decoder ownership without reloading, explicit same video model sampler and decoder; fence success permitted future owner use, failed fence retains owner; drop on unresolved fence quarantines resources until process exit. No cancellation-time or global GPU release proof.
- No public CLI/HTTP/Director task activation. Managed video capability is deliberately one-shot `mmh3 generate`, not a process-scoped session. Existing exact native runner protocol requires matching enrolled binary SHA/argv and actual accepted/terminal GPU release evidence; do not fake `metal_allocated_bytes=0`, use generic unleased path or start another runtime. Process-scoped lease integration must be independently designed and admitted; defaults stay unchanged.

## Actual Mac source and model-free test receipt
Isolated ~/AI/mmh3-native-still-compat.YXA4LAeb. Existing exact local Git archive parent95aae + six exact changed files from Git connector, recomputed 301 Git blobs, manifest SHA88080c12e8b51c95625a93f950807aeeec9e42f69dec20d9d10495f8651b935b. Existing cargo/rustc1.100.1 toolchain, existing 172M registry cache APFS clone into isolated CARGO_HOME, fresh target, Cargo.lock SHAed336cc753f78e4924e83cfe69a958c320e699e8e7e6d0a4cd9106d3b53bfefe. Offline locked CPU1. No model/weight/GPU or engine invocation.

- `cargo test --offline --locked --jobs 1 -p mmh3-core --lib generation::tests -- --test-threads=1`: actual **2 PASS** (explicit geometry+legacy), rc0, 2.928s, group37223 no-live. stdout cd49026c46d9858f571124b2f69743ecc8f4d353fdb6469d2802c09ec3ea293c.
- same command filter `dit::timestep::same_video_still_tests`: actual **1 PASS**, rc0,0.427s, group37274 no-live. stdout 1d3d98c8726dade495fbd6f5073bd62e807907d793ae3030eb7816c317f5d810.

## Native managed build HOLD
`cargo build --offline --locked --jobs 1 --release --features metal-managed-video --bin mmh3` actual started, reached mmh3-metal compile. Pressure-free dipped90→89 (fresh start83.26 GiB available, after80.375GiB, Swapout135291360 unchanged); existing supervisor TERM only its own group37291, rc−15 after23.992s, wrapper94 `OWNERSHIP_OR_WAIT`, original no_live=false. **No generated binary; source exact after; resource/ownership HOLD not compiler verdict.** Separate read-only own-group killpg(0) afterwards returned ProcessLookupError (no-live now), no signal. Native stderr includes a rust-objcopy warning missing libLLVM.dylib, not proven fatal and not reason to restart or install. Original resource stop receipt remains unchanged. No retry.
- Receipt SHAcd181c4787b37899738d46b0e32eab7519f8af658a5b9d6c5f18f72f1869a7dd
- Resource SHA6a60889528a10a2e3113c6935d83325fb6a5790eefd8713c889617b095b52f19
- Native stderr SHA8b68e68507bb6090edc3d074e87fff2fcb699bc6da180ad5730a3a8f1ed7ed53
- Supervisor SHA0c8529a8719c5ccf419d9e6e750ede66c95b70098419ab3c2b86c61fdb3678d8

Real native build, process-scoped Director lease, actual 512/768/1024 PNG+video, model checkpoint read counters/terminal fence, OS/GPU peak and no-reload mixed throughput not verified.
