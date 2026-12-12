# Phase 3 正式版（phase3-v1.0）— 原生 Metal 全解析度產線

引擎：mmh3（Rust + Metal，原生 C/Metal，無 Python/PyTorch/ComfyUI 執行期依赖）。
規格：1344×768×124f、AnyFlow2 四步、完整有聲 MP4（H264+AAC，VideoToolbox 硬體編碼）。
硬體：Mac Studio M5 Max 128GB（與 Strata 8080 共存，單路推理纪律）。

## 效能（實測，evidence/ 可追溯）

| 配置 | 情境 | E2E | 判定 |
|---|---|---|---|
| QUALITY 1344×768×124f | server warm | **132–138s（median 133s）** | Stage 2 ≤150s **PASS** |
| QUALITY 40鏡壓力測試 | R19 | 40/40 成功，median 133s，零 OOM | **PASS** |
| QUALITY（內部工作帳） | server warm | ~129.5–130.7s | Stage 3 ≤120s **未達**（結構地板 ~128–131s，如實標記） |
| QUALITY 冷擊（含模型載入） | server cold | ~156–176s | — |
| FAST 960×544×124f | phase2-v1.0 凍結 | 108–116s | 維持 |

Stage 3 差距根因（R15 SYNC 審計）：33B DiT × 37,774 tokens × 4 步的 GEMM 工作量已達 M5 int8
硬體天花板 ~81%（~103 TFLOP/s）；TE+VAE+音訊固定開銷 ~28s。剩餘槓桿不足以補 ~10s，未虛報。

## 正式生产指令（PROD_QUALITY）

```
mmh3 server --listen 127.0.0.1:7839 --jobs <dir> --models <models-dir> --idle-unload 900
# 環境：MMH3_POOL_LIMIT_GB=3（與 Strata 共存的必要設定）；MMH3_WARM_SWEEP 預設 ON
```

單擊 API（_async_ 流程）：
1. `POST /v1/generations`（multipart：prompt-file、width=1344、height=768、frames=124、
   steps=4、schedule=anyflow2、attention=sol、sparse-start=0、sparse-tau=1.6、seed、
   patch=anyflow2_4head_bank.safetensors、lora=anyflow2_h3_t2va_33b_4step_mmh3.safetensors）
   → 回傳 `Location: /v1/generations/<id>`
2. 輪詢 `GET /v1/generations/<id>` 至 done/failed
3. `GET /v1/generations/<id>/video` 下載 MP4

批次生成＝上述 POST 迴圈（参考 phase3/evidence/r19/r19_40shot.sh，40 鏡零失敗）。
斷點續跑＝job 目錄（prompt+video.mp4）持久化於 --jobs，server 重啟不清除（R19 實測）；
重送未完成 job 即為續跑，已完成 job 由目錄直接取回。
CLI 單擊備援：`mmh3 generate`（旗標同 PROD_QUALITY.json；無 POOL_LIMIT 效果，僅單擊備用）。

## 关键最佳化（全部有實測證據，LEDGER.md R01–R19）

- R07 fused GEMM epilogue：−58s/step（最大单项）
- R08/R10 tau=1.6 稀疏路由：−1.85s/step，dance 品質閘 PASS
- R09 int8 linear（MPP）：GEMM 1.7× fp16，硬體天花板
- R11 VAE tile-batching b12：−3.4s，PSNR=inf
- R15b warm-sweep（預設 ON，MMH3_WARM_SWEEP=0 可關）：TE 2.5→0.3s、warm E2E −10s
- 確定性：同 seed 位元組級一致；與 R12 基準 PSNR=inf（零品質回归）

## 回滾

- Release tag：`phase3-v1.0`（本文件所在 commit）；前一穩定版：`phase2-v1.0`。
- 回滾＝`git checkout phase2-v1.0`＋使用 phase2 樹之二進位/配置；phase3 不覆蓋 phase2 產線樹。
- warm-sweep 獨立回滾：`MMH3_WARM_SWEEP=0`（無需重建）。

## 已知限制（如實標記）

- 四足動物高速步態（狐狸腿部融合）＝基線模型既有行為（非 Phase 3 回归，R17 視覺驗證記錄）。
- Stage 3 ≤120s 未達：結構地板 ~128–131s；如需 120s 內需換硬體或降 GEMM 工作量（非本輪範圍）。
- server RSS 暖機升至 ~6.4GB 後平台（R19 40 鏡實測：shot30=6.19→shot40=6.40GB，無持續性洩漏）。
- MCP 介面＝Hermes 工具層經 CLI/API 操作引擎（repo 內無獨立 MCP server 二進位；phase2-v1.0 同形式，已保留）。