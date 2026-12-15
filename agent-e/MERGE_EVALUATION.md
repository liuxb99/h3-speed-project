# 分支 Merge 評估＋版本發布＋回滾機制（Agent E，2026-12-12）

主線候選：`agent-a/h3speed`（主 repo `~/AI/h3-speed-project-20261210` HEAD，db5dad6）。
評估方法：`git merge-base --is-ancestor`＋`git rev-list --count`＋`git merge --no-commit --no-ff` 試跑。

## 分支狀態表

| 分支 | HEAD | 狀態 | ahead | 判定 |
|------|------|------|-------|------|
| phase2/agent-a | 17e8b41 | NOT_IN | 8 | **可 merge**（試跑乾淨無衝突） |
| phase2/agent-b | 3ffcab9 | IN | 0 | 已在主線 |
| phase2/agent-c | 3ffcab9 | IN | 0 | 已在主線 |
| phase2/agent-d | 8accba5 | NOT_IN | 5 | **可 merge**（試跑乾淨無衝突） |
| phase2/agent-e | 3ffcab9 | IN | 0 | 已在主線（R30 Products 除外，見下） |
| agent-b/mmhspeed | 164a53c | IN | 0 | 已在主線（fork HEAD） |
| agent-d/sparkstreamer-metal | 5c61b0c | IN | 0 | 已在主線 |
| agent-c/sparkstreamer | — | 不存在 | — | 略過（phase2/agent-c 已取代） |

## 建議 merge 順序

1. `phase2/agent-a`（8 commits：agent-a r1–r8，含 DiT warm-start/taken_dit 修復＋a2_evidence T2/T3 實測）→ merge 至 agent-a/h3speed。注意：agent-a/h3speed 已含 r6/r8 等價 commit（1d80911、db5dad6），merge 時可能產生重複變更——實測無衝突，因 git 以內容層級合并。
2. `phase2/agent-d`（5 commits：d3-batch producer/continuity/QC＋8ac1194 poll 修復）→ merge。
3. R30 產品化（h3bench.py/api_server.py/mcp_server.py、ACCEPTANCE.md、SHA256SUMS.txt、ROUNDS.md）自 phase2/agent-e cherry-pick 或再 merge phase2/agent-e（ahead 0 表示 fork 上 phase2/agent-e=3ffcab9 已在主線；R30 新 commit 需先 push fork 再 merge）。

## 版本發布

- Merge 完成後打 tag：`phase2-v1.0`（發布點）。
- Release 備註：20 支全解析度影片驗收 PASS（ACCEPTANCE.md）、T2 速度 PASS（84.5/91.4s）、T3 速度 FAIL（200.6/201.1s，如實記錄）。

## 回滾機制

- Tag 锚點：`phase2-v1.0-pre-merge`（merge 前 db5dad6）與 `phase2-v1.0`（merge 後）。
- 回滾脚本 `agent-e/harness/rollback.sh`：
  - `rollback.sh list`：列出 tags。
  - `rollback.sh <tag>`：`git checkout` 至指定 tag（detached，安全觀察）。
  - `rollback.sh reset <tag>`：`git reset --hard <tag>`（主線回滾，需乾淨工作樹）。
- 回滾原則：只回滾 git 追蹤內容；RESULTS/videos/ 產物與 gpu.lock 為執行態，不回滾。

## 風險與限制

- agent-a/h3speed 工作樹目前有未 commit 變更（RESULTS/e.jsonl、COMPARISON.md、videos、gpu.lock）——merge 前须先 commit 或 stash，否則 merge 被拒。
- merge 後需重跑 collect.py 確認 COMPARISON.md 不因 merge 失真。
- Strata 8080 不受 merge 影響（純 git 操作）。