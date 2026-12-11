# 批次佇列協議（Phase2 Agent D）

## 元件

| 檔案 | 職責 |
|------|------|
| `engines.py` | 引擎適配層：`EngineAdapter` 介面（start/generate/stop/health）。實作：`MMH3ServerAdapter`（HTTP 常駐）、`H3MetalCLIAdapter`（單發 CLI）、`FakeEngine`（測試） |
| `producer.py` | 批次佇列生產器：佇列迴圈、重試、checkpoint、GPU 鎖、rgov、Strata 護衛、QC、d2.jsonl |
| `continuity.py` | 末幀→首幀抽取（ffmpeg -sseof）、prompt 銜接矩陣（prompt_suffix） |
| `verify.py` | ffprobe QC：h264 影片軌 + aac 音訊軌 + 尺寸 + 時長（±0.75s） |
| `shots_10.jsonl` | 10 鏡 manifest（標準 prompt、seed 42124、960×544×124f、FastH3 rank64 4-step） |
| `test_queue.py` | 6 個 fake-engine 單元測試（不碰 GPU） |

## 佇列協議

1. **Manifest**：JSONL，每鏡一筆 spec：
   `shot_id, prompt, seed, width, height, frames, steps, patch, chain(bool), prompt_suffix(可选)`。
2. **順序執行**：依 manifest 順序逐鏡生成；`--resume`（預設）時 checkpoint 中
   `status=done` 的鏡跳過，`skipped` 的鏡跳過，其餘重新排队。
3. **自動接續（continuity chain）**：
   - 每鏡成功後恆抽末幀 PNG（`runs/<batch>/frames/<sid>_last.png`）。
   - 下一鏡若 `chain=true`，以上一鏡末幀作為 `first-frame` 條件
     （mmh3：multipart `first-frame` 欄位；h3-metal：`--first-frame`）。
   - 鏈斷（某鏡最終 failed 或抽幀失敗）→ 下一鏡 `chain` 輸入自動降級為無條件，
     如實記錄 `cont_frame_used=false`。
4. **重試**：每鏡 `max_attempts`（預設 3）。失敗/逾時/QC 失敗 → 記錄 →
   **重啟引擎**（server stop+start，清除可能卡死的 worker/queue）→ 下一 attempt。
   耗盡 → `status=failed`，批次繼續下一鏡（不中斷、不自旋等待）。
5. **逾時**：每鏡 `shot_timeout_s`（預設 900s）。mmh3-server 路徑逾時後回
   rc=-94；producer 記錄 TIMEOUT 並走重試路徑。引擎啟動逾時 180s。
6. **GPU 鎖**：批次級持有 `~/AI/h3-speed-project-20261210/RESULTS/gpu.lock`
   （dir + owner.json 含 pid/batch/ts）。busy 時 sleep 60s 重試 ≤60 次；
   owner pid 死亡 → stale 接管。批次結束（finally）釋放。
7. **rgov**：批次開始前 POST `:8095/admit`（class=heavy）。DENY/ERR →
   `gate=GATE_BYPASSED` 如實記錄並繼續（開發量測先例）；`--gate-bypass 0` 時 BLOCKED 中止。
8. **Strata 8080 護衛**：批次前後 GET `/v1/models`，記錄 models 列表比對
   （`strata_unchanged`）。全程不 touch Strata。
9. **計時**：每鏡 e2e＝從 generate 呼叫到 mp4 落盤+QC 通過（含 server  poll）。
   不得以 video-only 冒充（QC 驗 audio 軌存在）。

## Checkpoint 格式（`agent-d/phase2/state/<batch>.json`，原子寫入 tmp+rename）

```json
{
  "batch_id": "d2-batch1",
  "manifest": "…/shots_10.jsonl",
  "engine": "mmh3-server",
  "created_ts": "…", "updated_ts": "…",
  "shots": {
    "d2s01": {
      "status": "done|pending|running|failed|skipped",
      "attempts": 1, "max_attempts": 3,
      "e2e_s": 95.3,
      "output": "RESULTS/videos/d2-batch1/d2s01.mp4",
      "qc": {"video": {...}, "audio": {...}, "duration_s": 5.167, "reasons": []},
      "error": null,
      "cont_frame": "runs/d2-batch1/frames/d2s01_last.png",
      "cont_frame_used": null,
      "updated_ts": "…"
    }
  }
}
```

每次狀態轉移立即存盤；`--fresh` 刪 checkpoint 重來。

## 結果記錄（`RESULTS/d2.jsonl`，每 attempt 一筆）

```json
{"ts","agent":"d2","engine","git","batch_id","shot_id","tier":"T2",
 "prompt":"standard","seed","width","height","frames","steps",
 "e2e_s","rc","attempt","qc":"pass|fail|not_run","qc_details",
 "chain_from","cont_frame_used","gate","verdict":"PASS|FAIL","notes"}
```

## 執行

```bash
cd agent-d/phase2
python3 test_queue.py                                    # 6/6 單元測試
python3 producer.py --batch-id d2-batch1 --engine mmh3-server \
  [--resume|--fresh] [--limit N] [--max-attempts 3] [--shot-timeout 900]
python3 producer.py --batch-id X --engine h3-metal-cli  # 備援引擎（同一佇列層）
```