#!/bin/bash
# Stage an archival MAC-COEXIST-v1 snapshot; never modify or restart production.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd -P)
cd "$base"
test -f SNAPSHOT.sha256
/usr/bin/shasum -a 256 -c SNAPSHOT.sha256
# Only check model identities, not full large-file SHA during live service.
for manifest in manifests/h3-models-local.tsv manifests/strata-models-local.tsv; do
  {
    IFS= read -r header
    while IFS=$'\t' read -r label bytes mtime inode digest provenance path; do
      [[ "$label" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Invalid asset label"; exit 1; }
      test -f "$path" || { echo "MISSING: $label"; exit 1; }
      test "$(stat -f %z "$path")" = "$bytes" && test "$(stat -f %m "$path")" = "$mtime" &&
        test "$(stat -f %i "$path")" = "$inode" || { echo "IDENTITY_CHANGED: $label"; exit 1; }
      printf 'MODEL_IDENTITY_MATCH %s %s (full SHA may be historical or UNKNOWN)\n' "$label" "$bytes"
    done
  } < "$manifest"
done
# Stage into a freshly-created private directory; never overwrite a live path.
umask 077
dest=$(mktemp -d "$HOME/AI/MAC-COEXIST-v1-restore.XXXXXX")
mkdir -p "$dest"/{bin,recipes,manifests,mmh3-source,strata-controller,strata-pack,strata-small-assets,refs}
cp -p bin/mmh3-current bin/strata-native "$dest/bin/"
cp -p recipes/* "$dest/recipes/"
cp -p refs/* "$dest/refs/"
cp -p manifests/* "$dest/manifests/"
tar -xzf evidence/mmh3-local-source-snapshot.tar.gz -C "$dest/mmh3-source"
tar -xzf evidence/strata-controller-runtime-snapshot.tar.gz -C "$dest/strata-controller"
tar -xzf evidence/strata-pack-small-metadata.tar.gz -C "$dest/strata-pack"
tar -xzf evidence/strata-tokenizer-mtp-small.tar.gz -C "$dest/strata-small-assets"
# No model copy/download, secret copy, process start/stop or live config change.
echo "STAGED_ONLY: $dest"
echo "Review the archived whitelist, actual native/model identity, and existing trusted configuration before a separately authorized live cutover."
echo "Full model SHA and boot/recovery runtime are NOT_VERIFIED by staging."
