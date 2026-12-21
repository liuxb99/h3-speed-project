# Dedicated Director-managed Metal executable

`cargo build --offline --release --features metal-managed-video --bin mmh3`
selects the managed appliance policy. Use a separate target directory and
pin this exact binary's SHA-256 in the existing Director native-video
enrollment. Do not replace the ordinary mmh3 executable on other nodes.
Supply the existing private, offline-provisioned C57 journal and private
receipt root to the enrolled `director-run` command; consistently bind all
enrolled large-video work on that Mac to the same operator resource key.
Keep the original H3 resource gates and independent Strata supervisor.

With the feature, invoking the binary without the Director receipt and intent
pair is refused before any model or Metal entry. Unsetting the environment
marker does not undo that policy. This binary cannot serve, run a worker or
generate images, even with the receipt pair. Ordinary `--features metal`
retains its original policy.

This change is **not** an authentication boundary against shell access or
forged receipt environment values; the Director parent is the trusted holder
of the real C57 lease. Deployment must restrict managed dispatch to that
enrolled parent, keep the binary/digest and journal protected, and move any
remaining competing heavy-video launch paths to the same authority. The
legacy mmh3 HTTP daemon, Comfy, unmanaged binaries, direct shell and DirectWork
routes do not become covered. Do not claim machine-wide exclusive video
admission until those launch paths have been audited and migrated.

受管版未帶 Director 配對參數直接呼叫會拒絕，取消環境旗不會退回舊模式；
但旗與參數本身不是租約證明。必須由既有可信 Director 父程序與 C57 持久租約
管理，不應向任意 shell 開放受管執行權。現役 Strata 仍維持服務。
