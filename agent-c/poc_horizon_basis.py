#!/usr/bin/env python3
"""Agent C PoC (2026-12-10): port tela AnyFlow2 horizon-basis coefficient math
to pure Python (portable to Metal host-side) and validate on official knots.

Source of truth: ~/tools/tela commit 43a1af3
  native/src/models/common/horizon_basis.cu  (coeffs/segment_integral/raw_time)
  native/presets/anyflow2-{t2va,ref2va}.txt  (official knots)

Checks:
  1. Sum of coefficients ~= 1 (partition-of-unity projection of shifted-sigma
     segment onto triangular basis) -- the mathematical invariant that makes
     per-step dynamic output heads well-defined.
  2. Non-negativity / smoothness across steps.
  3. Coefficient computation cost (host-side, no GPU) -> porting-cost evidence.
"""
import json, math, time

def raw_time(s, shift):
    return s / (shift - (shift - 1.0) * s)

def segment_integral(l, r, slope, vl, shift, k):
    ln = r - l
    if not (ln > 0.0):
        return 0.0
    zl = 1.0 + k * (1.0 - l)
    zr = zl - k * ln
    mass = (shift * ln) / (zl * zr)
    beta = (k * ln) / zl
    if abs(beta) < 1e-3:
        f = 0.5 + beta * (1.0/6.0 + beta * (1.0/12.0 + beta * (1.0/20.0)))
    else:
        f = (beta + (1.0 - beta) * math.log(1.0 - beta)) / (beta * beta)
    return mass * (vl + slope * ln * f)

def coeffs(sigma, sigma_next, shift_from, basis_count, shift_to=0.0):
    s_cur = min(max(sigma, 0.0), 1.0)
    s_next = min(max(sigma_next, 0.0), s_cur)
    u0 = min(max(1.0 - raw_time(s_cur, shift_from), 0.0), 1.0)
    u1 = min(max(1.0 - raw_time(s_next, shift_from), u0), 1.0)
    shift = shift_to if (shift_to > 0.0 or shift_to == 0.0 and False) else shift_from
    shift = shift_to if shift_to and shift_to > 0.0 else shift_from
    if basis_count == 1:
        return [1.0], 1.0
    h = 1.0 / (basis_count - 1)
    inv_h = 1.0 / h
    out = []
    if u1 - u0 < 1e-6:
        for i in range(basis_count):
            out.append(max(0.0, 1.0 - abs(u0 - i * h) * inv_h))
        return out, sum(out)
    k = shift - 1.0
    delta = (shift * (u1 - u0)) / ((1.0 + k * (1.0 - u0)) * (1.0 + k * (1.0 - u1)))
    for i in range(basis_count):
        mu = i * h
        lp, rp = max(u0, mu - h), min(u1, mu)
        lm, rm = max(u0, mu), min(u1, mu + h)
        v = (segment_integral(lp, rp, inv_h, 1.0 + (lp - mu) * inv_h, shift, k) +
             segment_integral(lm, rm, -inv_h, 1.0 - (lm - mu) * inv_h, shift, k)) / delta
        out.append(v)
    return out, sum(out)

# Official AnyFlow2 knots (tela presets at 43a1af3)
CASES = {
    "anyflow2-ref2va": {"knots": [1.0, 0.968944, 0.905660, 0.705882, 0.0], "shift_video": 12.0, "shift_audio": 3.0},
    "anyflow2-t2va":   {"knots": [1.0, 0.967742, 0.9, 0.666667, 0.0],       "shift_video": 12.0, "shift_audio": 3.0},
}
BASIS_COUNT = 128  # k_basis_count default in tela step_head.h / horizon_basis.h

results = []
t_all0 = time.perf_counter()
for name, case in CASES.items():
    knots, sf = case["knots"], case["shift_video"]
    rows = []
    t0 = time.perf_counter()
    for i in range(len(knots) - 1):
        c, s = coeffs(knots[i], knots[i + 1], sf, BASIS_COUNT)
        rows.append({"step": i + 1, "sigma": [knots[i], knots[i + 1]], "sum": s,
                     "min": min(c), "max": max(c),
                     "argmax": max(range(len(c)), key=lambda j: c[j]),
                     "coeffs_head": [round(x, 6) for x in c[:8]]})
    dt = (time.perf_counter() - t0) * 1000.0
    sums_ok = all(abs(r["sum"] - 1.0) < 1e-3 for r in rows)
    nonneg_ok = all(r["min"] > -1e-6 for r in rows)
    results.append({"case": name, "basis_count": BASIS_COUNT, "shift_from": sf,
                    "coeff_compute_ms_total": round(dt, 4),
                    "coeff_compute_ms_per_step": round(dt / (len(knots) - 1), 4),
                    "partition_of_unity": sums_ok, "nonnegative": nonneg_ok,
                    "steps": rows})
    print(f"{name}: sums={[round(r['sum'],6) for r in rows]} pu={sums_ok} nn={nonneg_ok} "
          f"argmax={[r['argmax'] for r in rows]} compute={dt:.3f}ms total")

# sanity: 6-step variant (tela: AnyFlow2 supports --steps 6/8)
# 6-step sanity: midpoint-inserted variant of official t2va knots
k6s = [1.0, 0.983871, 0.967742, 0.9333335, 0.9, 0.666667, 0.0][:6]
c6, s6 = coeffs(k6s[0], k6s[1], 12.0, BASIS_COUNT)
print(f"6-step sanity: sum={s6:.6f} ok={abs(s6-1)<1e-3}")

dt_all = time.perf_counter() - t_all0
out = {"ts": "2026-12-10", "agent": "c", "poc": "horizon_basis_coeffs_python_port",
       "source": "tela@43a1af3 native/src/models/common/horizon_basis.cu",
       "basis_count": BASIS_COUNT, "results": results,
       "six_step_sum": s6, "total_ms": round(dt_all * 1000, 2),
       "verdict": "PASS" if all(r["partition_of_unity"] and r["nonnegative"] for r in results) else "FAIL"}
with open("/Users/cyliu99/AI/h3-speed-project-20261210/agent-c/poc_horizon_basis.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({"verdict": out["verdict"], "total_ms": out["total_ms"]}))