#!/usr/bin/env python3
"""Agent E collector: merge RESULTS/*.jsonl into agent-e/COMPARISON.md.

Reads every *.jsonl under RESULTS/ (a.jsonl, b.jsonl, c.jsonl, d.jsonl,
e.jsonl, and any other agent files), normalizes to the BENCH_SPEC schema,
and renders a Traditional-Chinese unified comparison table:
same-machine same-spec cold/warm/e2e, verdict, Strata load impact,
10-consecutive-T2 stability.

Usage: python3 collect.py [--out COMPARISON.md]
"""
import json, sys, glob, os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(os.path.expanduser("~/AI/h3-speed-project-20261210"))
RESULTS = ROOT / "RESULTS"

# Known baselines from prior reports (source-cited, not measured this round)
BASELINES = [
    {"engine": "vpipe Turbo FP8 (lightx2v 4-step)", "spec": "960×544×120f",
     "e2e_s": 146, "source": "vpipe-bench 2026-11-19 report (median of 147/146/139, QC 3/3)",
     "tier": "T2"},
    {"engine": "vpipe 8bit prod 20-step", "spec": "960×544×120f",
     "e2e_s": 581, "source": "vpipe-bench 2026-11-19 report (median 579/582/581)",
     "tier": "T2"},
    {"engine": "h3-metal FastH3 4-step", "spec": "768×448×49f",
     "e2e_s": 48.23, "warm_s": 18.20,
     "source": "h3-metal README perf table (2026-10-28, M5 Max 128G)",
     "tier": "T1"},
    {"engine": "h3-metal original H3 20-step", "spec": "768×448×49f",
     "e2e_s": 54.29, "warm_s": 29.89,
     "source": "h3-metal README perf table",
     "tier": "T1"},
    {"engine": "antirez/h3.c 20-step", "spec": "768×448×49f",
     "e2e_s": 67.6, "warm_s": 73.3,
     "source": "h3-metal README perf table (vs column)",
     "tier": "T1"},
    {"engine": "PipeNetwork/minimax-h3-mlx 4-bit 20-step", "spec": "768×448×49f",
     "e2e_s": 153.1, "warm_s": 134.6,
     "source": "h3-metal README perf table (vs column)",
     "tier": "T1"},
    {"engine": "Phosphene v5.2.2 MLX six-step (production)", "spec": "1344×768×124f",
     "e2e_s": 766.2,
     "source": "AI-Movies-go recipes/phosphene/pika-h3-flex/REMIX_20261210.md "
               "(~766s; 786s earlier production run cited in mission brief)",
     "tier": "T3"},
    # mmh3 PoC-2 (agent-c) 已入實測表（c.jsonl timings_s 正規化為 e2e_s），不再重複列基線
]


def load_records():
    recs = []
    for f in sorted(glob.glob(str(RESULTS / "*.jsonl"))):
        if Path(f).stem == "qc":  # QC verdicts are tracked separately
            continue
        agent = Path(f).stem
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # normalize foreign schemas (e.g. agent-c timings_s)
            if "e2e_s" not in r and isinstance(r.get("timings_s"), dict):
                vals = [v for v in r["timings_s"].values() if isinstance(v, (int, float))]
                if vals:
                    r["e2e_s"] = round(sum(vals), 1)
            if "spec" not in r and isinstance(r.get("cmd"), str):
                import re as _re
                m = _re.search(r"--width\s+(\d+)\s+--height\s+(\d+)\s+--frames\s+(\d+)", r["cmd"])
                if m:
                    r["spec"] = f"{m.group(1)}\u00d7{m.group(2)}\u00d7{m.group(3)}f"
            if "seed" not in r:
                r["seed"] = None
            r.setdefault("_file", os.path.basename(f))
            r.setdefault("_agent", agent)
            recs.append(r)
    return recs


def fmt(v, suffix=""):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.1f}{suffix}"
    return f"{v}{suffix}"


def main():
    out = Path(sys.argv[sys.argv.index("--out") + 2] if "--out" in sys.argv
               else ROOT / "agent-e" / "COMPARISON.md")
    recs = load_records()
    now = datetime.now().astimezone().isoformat(timespec="seconds")

    # group measurements by (engine, tier, prompt, mode)
    groups = defaultdict(list)
    for r in recs:
        if r.get("verdict") in ("PASS", "FAIL"):
            key = (r.get("engine", "?"), r.get("tier", "?"),
                   r.get("prompt", "standard"), r.get("mode", "cold"))
            groups[key].append(r)

    lines = []
    lines.append("# 統一引擎比較表（Agent E）")
    lines.append("")
    lines.append(f"更新時間：{now}（自動彙整 RESULTS/*.jsonl，{len(recs)} 筆記錄）")
    lines.append("")
    lines.append("規格來源：BENCH_SPEC v1。T1=768×448×49f、T2=960×544×124f、"
                 "T3=1344×768×124f 有聲 MP4。標準 prompt=fox documentary、seed=42124。")
    lines.append("")

    # --- baseline table ---
    lines.append("## 一、歷史基線（引用既有報告，非本輪實測）")
    lines.append("")
    lines.append("| 引擎 | 規格 | 端到端 | 暖啟動 | 來源 |")
    lines.append("|---|---|---|---|---|")
    for b in BASELINES:
        lines.append(f"| {b['engine']} | {b['spec']} | {b['e2e_s']}s "
                     f"| {fmt(b.get('warm_s'),'s')} | {b['source']} |")
    lines.append("")

    # --- measured table ---
    lines.append("## 二、本輪實測（RESULTS/*.jsonl）")
    lines.append("")
    if not groups:
        lines.append("（尚無實測記錄；harness: agent-e/harness/run_bench.py）")
    else:
        lines.append("| 引擎 | Tier | 模式 | prompt | seed | 冷啟動 | 暖啟動 | E2E | "
                     "峰值RSS(MB) | Swap峰(GB) | Strata前/後 | 判定 | 筆數 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for key in sorted(groups):
            engine, tier, prompt, mode = key
            rs = groups[key]
            e2es = [r.get("e2e_s") for r in rs if r.get("e2e_s")]
            e2e = f"{min(e2es):.1f}" if e2es else "—"
            cold = [r.get("cold_s") for r in rs if r.get("cold_s")]
            warm = [r.get("warm_s") for r in rs if r.get("warm_s")]
            rss = [r.get("rss_peak_mb") for r in rs if r.get("rss_peak_mb")]
            swap = [r.get("swap_peak_gb") for r in rs if r.get("swap_peak_gb")]
            verdicts = set(r.get("verdict") for r in rs)
            v = "/".join(sorted(verdicts))
            sb = rs[0].get("strata_before", "?")
            sa = rs[-1].get("strata_after", "?")
            sb_ok = "ok" if sb and sb.startswith("ok") else str(sb)
            sa_ok = "ok" if sa and sa.startswith("ok") else str(sa)
            lines.append(
                f"| {engine} | {tier} | {mode} | {prompt} | {rs[0].get('seed')} "
                f"| {fmt(min(cold) if cold else None,'s')} "
                f"| {fmt(min(warm) if warm else None,'s')} | {e2e}s "
                f"| {fmt(max(rss) if rss else None)} | {fmt(max(swap) if swap else None)} "
                f"| {sb_ok}/{sa_ok} | {v} | {len(rs)} |")
    lines.append("")

    # --- T2 stability (10 consecutive) ---
    lines.append("## 三、領先候選 T2 連續穩定性（10 支協議）")
    lines.append("")
    t2 = [r for r in recs if r.get("tier") == "T2" and r.get("verdict") == "PASS"]
    if not t2:
        lines.append("（尚無 T2 PASS 記錄）")
    else:
        by_engine = defaultdict(list)
        for r in t2:
            by_engine[r.get("engine", "?")].append(r)
        for eng, rs in sorted(by_engine.items()):
            rs.sort(key=lambda r: r.get("ts", ""))
            lines.append(f"### {eng}（{len(rs)}/10 支）")
            lines.append("")
            lines.append("| # | 時間 | E2E(s) | RSS峰(MB) | Swap(GB) |")
            lines.append("|---|---|---|---|---|")
            for i, r in enumerate(rs[-10:], 1):
                lines.append(f"| {i} | {r.get('ts','')} | {fmt(r.get('e2e_s'))} "
                             f"| {fmt(r.get('rss_peak_mb'))} | {fmt(r.get('swap_peak_gb'))} |")
            e2es = [r["e2e_s"] for r in rs if r.get("e2e_s")]
            if e2es:
                lines.append("")
                lines.append(f"失敗率：{sum(1 for r in rs if r.get('verdict')!='PASS')}/{len(rs)}；"
                             f"min/median/max：{min(e2es):.0f}/"
                             f"{sorted(e2es)[len(e2es)//2]:.0f}/{max(e2es):.0f}s")
            lines.append("")

    # --- strata load impact ---
    lines.append("## 四、Strata 負載影響")
    lines.append("")
    strata_recs = [r for r in recs if r.get("strata_load") or "strata_concurrent" in str(r.get("notes", ""))]
    if not strata_recs:
        lines.append("（本輪尚未執行「Strata 同時輕負載」对照组；BENCH_SPEC 要求每候選引擎至少 1 組）")
    else:
        for r in strata_recs:
            lines.append(f"- {r.get('engine')} {r.get('tier')}：{r.get('notes','')}")
    before_ok = all(str(r.get("strata_before", "")).startswith("ok")
                    for r in recs if r.get("strata_before"))
    after_ok = all(str(r.get("strata_after", "")).startswith("ok")
                   for r in recs if r.get("strata_after"))
    if recs:
        lines.append("")
        lines.append(f"前後 health check 零變化：{'PASS' if before_ok and after_ok else 'CHECK'}"
                     f"（before ok={before_ok}, after ok={after_ok}）")
    lines.append("")

    # --- speed target verdict ---
    lines.append("## 五、T3 速度目標判定（≤180s / ≤120s / ≤90s / 挑戰 ≤60s）")
    lines.append("")
    t3 = [r for r in recs if r.get("tier") == "T3" and r.get("e2e_s")]
    if not t3:
        lines.append("（尚無 T3 實測）")
    else:
        lines.append("| 引擎 | E2E(s) | 達成階段 |")
        lines.append("|---|---|---|")
        for r in sorted(t3, key=lambda x: x["e2e_s"]):
            e = r["e2e_s"]
            stage = ("≤60s 挑戰" if e <= 60 else "≤90s 第三階段" if e <= 90
                     else "≤120s 第二階段" if e <= 120 else "≤180s 第一階段"
                     if e <= 180 else "未達標")
            lines.append(f"| {r.get('engine')} | {e:.1f} | {stage} |")
    lines.append("")
    lines.append("---")
    lines.append("*自動產生：agent-e/harness/collect.py。資料來源 RESULTS/*.jsonl；"
                 "基線引用見各列來源欄。不得以降規（解析度/幀數/無聲）冒充達標。*")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(recs)} records, {len(groups)} measured groups)")


if __name__ == "__main__":
    main()