"""Research supervisor helper, NOT engine runtime. No network, model or GPU.
Preserves stop cause and refuses unknown group; never signals after reaping
the leader or a PID not obtained from our own start_new_session Popen.
"""
import os
import signal
import subprocess
import time

def group_status(pgid):
    try:
        os.killpg(pgid, 0)  # presence only
        return "PRESENT"
    except ProcessLookupError:
        return "ABSENT"
    except PermissionError:
        return "UNKNOWN"

def owned_alive(p, birth):
    # The Popen belongs to this single monitor. No other wait/reap thread.
    # Until it reaps its child, the original pid cannot be reused. A
    # monotonic spawn timestamp is evidence, not a system-wide birth query.
    if p.pid != birth["pid"] or p.poll() is not None:
        return False
    try:
        return (os.getpgid(p.pid) == birth["pgid"] == p.pid and
                os.getsid(p.pid) == birth["sid"] == p.pid and
                group_status(p.pid) == "PRESENT")
    except (PermissionError, ProcessLookupError):
        return False

def observe_owned(p, spawned_at, resource_sample, safe, deadline,
                  stop_wait=5.0, poll_seconds=0.4):
    result={"pid":p.pid,"spawn_monotonic":spawned_at,"trigger":None,
            "exception_stage":None,"exception_type":None,"term_sent":False,
            "leader_rc":None,"group_final":"UNKNOWN","no_live":False}
    birth=None
    try:
        if p.poll() is None:
            birth={"pid":p.pid,"pgid":os.getpgid(p.pid),"sid":os.getsid(p.pid)}
            result["birth"]=birth
            if not owned_alive(p,birth):
                result["trigger"]="OWNERSHIP_UNVERIFIED"
    except (PermissionError,ProcessLookupError) as e:
        result["exception_stage"]="birth"
        result["exception_type"]=type(e).__name__
        if p.poll() is None:
            result["trigger"]="OWNERSHIP_UNVERIFIED"
    while result["trigger"] is None and p.poll() is None:
        try:
            sample=resource_sample()
            if not safe(sample):
                result["trigger"]="RESOURCE"
            elif time.monotonic()>=deadline:
                result["trigger"]="TIME"
        except Exception as e:
            result["trigger"]="RESOURCE_UNKNOWN"
            result["exception_stage"]="sample"
            result["exception_type"]=type(e).__name__
        if result["trigger"] is not None:
            # Only signal exact own newly spawned session while leader is
            # still our unreaped child. Never send a later group kill.
            if birth is not None and owned_alive(p,birth):
                try:
                    os.killpg(p.pid,signal.SIGTERM)
                    result["term_sent"]=True
                except (PermissionError,ProcessLookupError) as e:
                    result["exception_stage"]="term"
                    result["exception_type"]=type(e).__name__
            else:
                result["exception_stage"]="term_owner_not_verified"
            break
        time.sleep(poll_seconds)
    until=time.monotonic()+stop_wait
    try:
        result["leader_rc"]=p.wait(timeout=max(0.0,until-time.monotonic()))
    except (PermissionError,ProcessLookupError,subprocess.TimeoutExpired) as e:
        result["exception_stage"]="leader_wait"
        result["exception_type"]=type(e).__name__
        result["leader_rc"]=p.poll()
    # Reaping the parent does not imply descendants have exited. Observe
    # only, under the same bounded deadline. UNKNOWN never becomes PASS.
    # If a numeric id is later reused, PRESENT is conservative HOLD.
    while True:
        result["group_final"]=group_status(p.pid)
        if result["group_final"]=="ABSENT":
            break
        if result["group_final"]=="UNKNOWN" or time.monotonic()>=until:
            break
        time.sleep(min(poll_seconds,max(0.0,until-time.monotonic())))
    result["no_live"]=result["leader_rc"] is not None and result["group_final"]=="ABSENT"
    result["status"]="PASS" if (result["trigger"] is None and
        result["exception_stage"] is None and result["leader_rc"]==0 and
        result["no_live"]) else "HOLD"
    return result
