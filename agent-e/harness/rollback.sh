#!/bin/bash
# rollback.sh — phase2 版本回滾機制（Agent E R30）
# 用法:
#   ./rollback.sh list              列出發布 tags
#   ./rollback.sh <tag>             checkout 至 tag（detached HEAD，安全觀察）
#   ./rollback.sh reset <tag>      主線 hard reset 至 tag（需乾淨工作樹）
set -euo pipefail
REPO="${ROLLBACK_REPO:-$HOME/AI/h3-speed-project-20261210}"
cd "$REPO"
cmd="${1:-list}"
case "$cmd" in
  list)
    echo "== 發布 tags（按時間）=="
    git tag --sort=-creatordate | head -20
    echo "== 主線 HEAD =="
    git log --oneline -1 agent-a/h3speed 2>/dev/null || git log --oneline -1
    ;;
  reset)
    tag="${2:?usage: rollback.sh reset <tag>}"
    if ! git diff --quiet || ! git diff --cached --quiet; then
      echo "ERROR: 工作樹不乾淨，先 commit 或 stash（git 追蹤內容才會被 reset）" >&2
      exit 1
    fi
    git show-ref --verify --quiet "refs/tags/$tag" || { echo "ERROR: tag $tag 不存在" >&2; exit 1; }
    cur=$(git rev-parse --short HEAD)
    git checkout agent-a/h3speed 2>/dev/null || true
    git reset --hard "$tag"
    echo "OK: mainline ${cur} -> ${tag} (rollback done)"
    ;;
  *)
    tag="$cmd"
    git show-ref --verify --quiet "refs/tags/$tag" || { echo "ERROR: tag $tag 不存在" >&2; exit 1; }
    git checkout "$tag"
    echo "OK: detached HEAD -> ${tag} (observe mode; back to mainline: git checkout agent-a/h3speed)"
    ;;
esac