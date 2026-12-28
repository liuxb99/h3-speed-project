// Source-only candidate for an isolated Director runner. No server or
// credential acquisition, no subprocess, no resource reservation here.
package admission

import (
    "bytes"
    "encoding/json"
    "errors"
    "fmt"
    "io"
)

const (
    maxStatusBytes = 64 * 1024
    minAvailableBytes uint64 = 28 << 30
)

type Status struct {
    Version string
    Active, Waiting, Loading, Loaded, MemoryUsed, MemoryMax uint64
    MemoryMaxKnown bool
}

// ParseOMLXStatus consumes only the response of the existing authorized local
// GET /api/status. Raw caller-provided bytes are NOT a trusted authority.
// No fallback to /health or another service when access is denied.
func ParseOMLXStatus(httpCode int, body []byte) (Status,error) {
    var s Status
    if httpCode != 200 || len(body)==0 || len(body)>maxStatusBytes {
        return s,errors.New("oMLX status unavailable")
    }
    d:=json.NewDecoder(bytes.NewReader(body))
    t,e:=d.Token()
    if e!=nil || t!=json.Delim('{') {return s,errors.New("status not object")}
    seen:=map[string]bool{}
    fields:=map[string]json.RawMessage{}
    for d.More() {
        key,e:=d.Token(); k,ok:=key.(string)
        if e!=nil || !ok || seen[k] {return s,errors.New("duplicate or malformed status field")}
        seen[k]=true
        var raw json.RawMessage
        if e=d.Decode(&raw);e!=nil{return s,e}
        fields[k]=raw
    }
    if end,e:=d.Token();e!=nil||end!=json.Delim('}') {return s,errors.New("status object incomplete")}
    if _,e=d.Token();e!=io.EOF{return s,errors.New("trailing status value")}
    str:=func(name string)(string,error){
        var v *string
        if e:=json.Unmarshal(fields[name],&v);e!=nil||v==nil||*v=="" {return "",fmt.Errorf("missing %s",name)}
        return *v,nil
    }
    state,e:=str("status")
    if e!=nil||state!="ok"{return s,errors.New("oMLX not ok")}
    if s.Version,e=str("version");e!=nil{return Status{},e}
    if s.Version!="0.8.9"{return Status{},errors.New("unqualified oMLX status schema version")}
    number:=func(key string)(uint64,error){
        var v *uint64
        if e:=json.Unmarshal(fields[key],&v);e!=nil||v==nil{return 0,fmt.Errorf("missing or invalid %s",key)}
        return *v,nil
    }
    for _,f:=range []struct{k string;p *uint64}{
        {"active_requests",&s.Active},{"waiting_requests",&s.Waiting},{"models_loading",&s.Loading},
        {"models_loaded",&s.Loaded},{"model_memory_used",&s.MemoryUsed},
    }{
        if *f.p,e=number(f.k);e!=nil{return Status{},e}
    }
    if raw,ok:=fields["model_memory_max"];ok && !bytes.Equal(bytes.TrimSpace(raw),[]byte("null")) {
        if s.MemoryMax,e=number("model_memory_max");e!=nil{return Status{},e}
        s.MemoryMaxKnown=true
    } else {
        return Status{},errors.New("oMLX model memory ceiling unknown")
    }
    if s.MemoryMax==0||s.MemoryUsed>s.MemoryMax{return Status{},errors.New("oMLX model memory outside ceiling")}
    return s,nil
}

// Snapshot from the actual native OS and protected-owner checks in the
// existing Director runner. Not exported as a caller-supplied admission JSON.
type Snapshot struct {
    FreePages,InactivePages,PageBytes uint64
    PressureLevel int
    SwapUsed,SwapLimit,SwapOut,PriorSwapOut uint64
    ProtectedIdentityOK,UnmanagedListenersClosed,OwnerIdle bool
}
type Verdict struct {
    SnapshotEligible bool
    Reason string
    AvailableBytes uint64
    // No authorization/fence/lease represented by this diagnostic.
    Lease string
}
func Evaluate(s Status,n Snapshot,need uint64) Verdict {
    v:=Verdict{Lease:"NOT_ACQUIRED"}
    deny:=func(reason string) Verdict {v.Reason=reason;return v}
    if s.Version!="0.8.9"||!s.MemoryMaxKnown||s.MemoryMax==0||s.MemoryUsed>s.MemoryMax{return deny("telemetry unknown")}
    if s.Active!=0||s.Waiting!=0||s.Loading!=0{return deny("oMLX busy or loading")}
    if n.PressureLevel!=1||n.PageBytes!=16384||n.SwapLimit==0||n.SwapUsed>=n.SwapLimit||n.SwapOut!=n.PriorSwapOut {
        return deny("native OS pressure/swap gate")
    }
    if !n.ProtectedIdentityOK||!n.UnmanagedListenersClosed||!n.OwnerIdle{return deny("protected owner/backend unknown or busy")}
    if need<minAvailableBytes{return deny("need below existing Director floor")}
    if n.FreePages>^uint64(0)-n.InactivePages{return deny("native page count overflow")}
    sum:=n.FreePages+n.InactivePages
    if sum>^uint64(0)/n.PageBytes{return deny("native byte count overflow")}
    v.AvailableBytes=sum*n.PageBytes
    if v.AvailableBytes<need{return deny("native Free+Inactive below approved need")}
    v.SnapshotEligible=true
    v.Reason="SNAPSHOT_ELIGIBLE_NOT_LEASED"
    return v
}
