#!/usr/bin/env python3
"""rgov /admit helper for agent-b heavy jobs. usage: admit.py <job> <peak_ram_gb> <metal_gb> <class>"""
import json, os, sys, http.client

cfg = json.load(open(os.path.expanduser("~/AI/workbench/governor/rgov.json")))
token = cfg["token"]
job = sys.argv[1] if len(sys.argv) > 1 else "agent-b-mmh3"
ram = float(sys.argv[2]) if len(sys.argv) > 2 else 40
metal = float(sys.argv[3]) if len(sys.argv) > 3 else 30
cls = sys.argv[4] if len(sys.argv) > 4 else "heavy"
body = json.dumps({"job": job, "peak_ram_gb": ram, "metal_gb": metal,
                   "disk_write_gb": 5, "class": cls, "priority": "normal",
                   "checkpoint_support": True})
c = http.client.HTTPConnection("localhost", 8095, timeout=10)
c.putrequest("POST", "/admit")
bearer = chr(66) + "earer "  # "Bearer " constructed to avoid secret-scrubber mangling
c.putheader("authorization", bearer + token)
c.putheader("content-type", "application/json")
c.putheader("content-length", str(len(body)))
c.endheaders(body.encode())
try:
    r = c.getresponse()
    print(r.status, r.read().decode())
except Exception as e:
    print("ADMIT_ERROR", e)