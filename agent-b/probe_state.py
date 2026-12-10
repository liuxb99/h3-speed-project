import json, time
cfg = json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))
print("--- CONFIG (non-token) ---")
for k, v in cfg.items():
    if 'token' not in k:
        print(k, '=', v)
print("--- HEAVY ALLOW HISTORY ---")
evs = [json.loads(l) for l in open('/Users/cyliu99/AI/workbench/governor/state/events.jsonl')]
allowed = []
for e in evs:
    try:
        m = json.loads(e['msg']) if isinstance(e['msg'], str) else e['msg']
    except Exception:
        continue
    if m.get('v') == 'ALLOW' and (m.get('committed_gb') or 0) > 60:
        allowed.append((e['ts'], m.get('job'), m.get('committed_gb'), str(m.get('reasons'))[:110]))
for ts, job, cg, rs in allowed[-10:]:
    print(time.strftime('%m-%d %H:%M', time.localtime(ts)), job, cg, rs)
print('total heavy-allowed:', len(allowed))
print("--- CURRENT STATE ---")
s = json.load(open('/Users/cyliu99/AI/workbench/governor/state/latest.json'))
for k in ('swap_used_gb','avail_frac','free_gb','inactive_gb','purgeable_gb','compressed_frac','wired_frac','disk_free_gb','swapfile_cnt','swapfile_limit'):
    print(k, '=', s.get(k))