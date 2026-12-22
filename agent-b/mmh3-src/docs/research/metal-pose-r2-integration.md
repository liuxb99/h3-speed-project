# Mac Metal Pose R2: O1 local integration

Basis: Strata research R1 `2b40af047064065ede635c7ac5ef9c1ca37c1abe` and R2 `40f0f34d59e05bf663dd69950f7a634833664ab7`, especially R2-06 T-A. H3 starts from the managed-video/deferred VideoToolbox baseline `95aae5b2baad7d5b66335bcc043b99c17ec4bf89`.

| Order | Original commit | Local integration | Result |
|---|---|---|---|
| 1 | `7f4d92ab2866cbd3477408ef64d0c94cb23adcbf` | `ef3926b` | RGB borrowing, no conflict |
| 2 | `5087a24c437af7a5233e2a8daa44fe922694210b` | `25fbe2a` | After-encode trim, no conflict |
| 3 | `9dbebefb3b324fd921a625cc89f7c4ea3142abe4` | `739b42c` | Bounded DiT; adjacent insertion conflict in metal.rs resolved by retaining both the baseline phase observer and the experimental guarded loader |
| 4 | `a68c1e7c3b06fd19919b6dc6b1c739ffcb985c2e` | `f7b7d55cc91e5c0f3ea1199784c2f4d07a56628c` | Region selector and streaming, clean apply |

The source tree after step 4 is `9cb280dccc34d75edd420ccffb7c14f8db874ad1`; scoped Git diff check passed. The Pose guard block from the constants through the snapshot checks is byte-identical to the baseline: SHA256 `97fb3583e857ff68fc9f95c722213e3ae1ec47e1ec9980d6398146834b4b49ca`. The process cap remains 23 GiB and internal resource guard remains 8 GiB. Admission source, managed-video terminal receipt, Swift runtime, Cargo manifest and lockfile are unchanged. Director and its existing 36.22 GiB gate were not modified.

Bounded DiT is opt-in and requires the eligible dense, single-shot Pose route; all other paths use their existing loader. Once bounded mode is enabled, region selection defaults to 1; 2 and 3 are explicit. The baseline observer remains before downstream allocations according to the existing route. Group-canvas is not included; its RGB path overlaps the borrowed RGB candidate. No model weight, build product, or production config is changed by this source integration.

**Evidence status:** Source integration PASS; Cargo and Metal **NOT_VERIFIED** on this exact result. The connected Cloud workspace lacked Cargo/Rust/Swift; exact locked Debian dependencies are not confirmed cached, and mmh3-metal is Mac-only. No CPU or Metal run result, resource savings, 22f/124f output, or co-residency is asserted. O2 FFN chunking and O3 accounting remain separate; no fused fallback or pool change is included here.
