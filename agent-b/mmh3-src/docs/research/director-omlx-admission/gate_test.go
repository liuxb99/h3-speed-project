package admission

import ("strings";"testing")

const good = `{"status":"ok","version":"0.8.9","active_requests":0,"waiting_requests":0,"models_loading":0,"models_loaded":1,"model_memory_used":23182309967,"model_memory_max":51539607552}`

func snap() Snapshot {return Snapshot{FreePages:2000000,InactivePages:2000000,PageBytes:16384,PressureLevel:1,SwapUsed:4<<30,SwapLimit:5<<30,SwapOut:7,PriorSwapOut:7,ProtectedIdentityOK:true,UnmanagedListenersClosed:true,OwnerIdle:true}}

func TestStatusAdmissionSnapshots(t *testing.T){
    s,e:=ParseOMLXStatus(200,[]byte(good));if e!=nil{t.Fatal(e)}
    v:=Evaluate(s,snap(),36<<30);if !v.SnapshotEligible||v.Lease!="NOT_ACQUIRED"||v.AvailableBytes!=65536000000{t.Fatal(v)}
    for _,bad:=range []string{
        `{"status":"healthy"}`,
        strings.Replace(good,`"version":"0.8.9"`,`"version":"0.9.0"`,1),
        strings.Replace(good,`"active_requests":0,`,"",1),
        strings.Replace(good,`"active_requests":0`,`"active_requests":0,"active_requests":1`,1),
        strings.Replace(good,`"waiting_requests":0`,`"waiting_requests":null`,1),
        strings.Replace(good,`"models_loading":0`,`"models_loading":-1`,1),
        strings.Replace(good,`"model_memory_max":51539607552`,`"model_memory_max":null`,1),
        strings.Replace(good,`"model_memory_max":51539607552`,`"model_memory_max":1`,1),
        good+"{}",
    } {if _,e:=ParseOMLXStatus(200,[]byte(bad));e==nil{t.Fatalf("accepted %s",bad)}}
    for _,code:=range []int{401,403,404,429,500}{if _,e:=ParseOMLXStatus(code,[]byte(good));e==nil{t.Fatal(code)}}
    for _,field:=range []string{"active_requests","waiting_requests","models_loading"}{
        raw:=strings.Replace(good,`"`+field+`":0`,`"`+field+`":1`,1)
        x,e:=ParseOMLXStatus(200,[]byte(raw));if e!=nil||Evaluate(x,snap(),36<<30).SnapshotEligible{t.Fatal(field,e)}
    }
}
func TestNativeOSAndOwnerNegative(t *testing.T){
    s,e:=ParseOMLXStatus(200,[]byte(good));if e!=nil{t.Fatal(e)}
    for _,mutate:=range []func(*Snapshot){
        func(n *Snapshot){n.PressureLevel=2},
        func(n *Snapshot){n.PageBytes=4096},
        func(n *Snapshot){n.SwapUsed=n.SwapLimit},
        func(n *Snapshot){n.SwapOut++},
        func(n *Snapshot){n.ProtectedIdentityOK=false},
        func(n *Snapshot){n.UnmanagedListenersClosed=false},
        func(n *Snapshot){n.OwnerIdle=false},
        func(n *Snapshot){n.FreePages=0;n.InactivePages=0},
        func(n *Snapshot){n.FreePages=^uint64(0)},
        func(n *Snapshot){n.FreePages=^uint64(0)/16384;n.InactivePages=1},
    }{
        n:=snap();mutate(&n);if v:=Evaluate(s,n,36<<30);v.SnapshotEligible||v.Lease!="NOT_ACQUIRED"{t.Fatal(n,v)}
    }
    if Evaluate(s,snap(),27<<30).SnapshotEligible{t.Fatal("lowered floor")}
    if Evaluate(Status{},snap(),36<<30).SnapshotEligible{t.Fatal("unknown status")}
}
