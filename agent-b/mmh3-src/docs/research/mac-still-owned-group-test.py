"""Actual model-free owned-group regression. Only self-created sleep children."""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import time

base=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("owned",base/"mac-still-owned-group.py")
owned=importlib.util.module_from_spec(spec);spec.loader.exec_module(owned)
assert len(sys.argv)==2
out=pathlib.Path(sys.argv[1])
assert out.is_dir()
def run_normal():
    start=time.monotonic()
    p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(.15)"],
                       start_new_session=True)
    r=owned.observe_owned(p,start,lambda:True,bool,start+5,poll_seconds=.05)
    assert r["status"]=="PASS" and r["no_live"] and not r["term_sent"],r
    return r

def run_resource_stop():
    marker=out/"own-child.json"
    assert not marker.exists()
    child_code="""import os,sys,subprocess,signal,json,time
child=subprocess.Popen(['/bin/sleep','20'])
stopping=False
def stop(*_):
    global stopping
    stopping=True
signal.signal(signal.SIGTERM,stop)
with open(sys.argv[1],'x') as f:
    json.dump({'leader':os.getpid(),'pgid':os.getpgrp(),'sid':os.getsid(0),
               'child':child.pid,'child_pgid':os.getpgid(child.pid),
               'child_sid':os.getsid(child.pid)},f)
while child.poll() is None:
    time.sleep(.025)
sys.exit(143 if stopping else child.returncode)
"""
    start=time.monotonic()
    p=subprocess.Popen([sys.executable,"-c",child_code,str(marker)],
                       start_new_session=True)
    until=time.monotonic()+2
    while not marker.exists() and p.poll() is None and time.monotonic()<until:
        time.sleep(.02)
    # Trigger exactly one resource stop even if marker failed, so no
    # model-free child is intentionally left running on a test failure.
    r=owned.observe_owned(p,start,lambda:False,bool,start+5,poll_seconds=.05)
    assert r["trigger"]=="RESOURCE" and r["term_sent"] and r["no_live"] and r["leader_rc"]==143 and r["status"]=="HOLD",r
    m=json.loads(marker.read_text())
    assert m["leader"]==m["pgid"]==m["sid"]==m["child_pgid"]==m["child_sid"]==p.pid
    return {"membership":m,"stop":r}

r={"normal":run_normal(),"synthetic_resource_stop":run_resource_stop()}
(out/"owned-test-receipt.json").write_text(json.dumps(r,sort_keys=True,indent=2))
print(json.dumps(r,sort_keys=True))
