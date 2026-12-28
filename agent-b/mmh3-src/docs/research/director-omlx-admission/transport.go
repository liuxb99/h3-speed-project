package admission

import (
    "context"
    "errors"
    "io"
    "net"
    "net/http"
    "time"
)

const (
    localStatusURL = "http://127.0.0.1:8080/api/status"
    localStatusAddress = "127.0.0.1:8080"
    statusTimeout = 3*time.Second
)

func validScopedCredential(credential []byte) bool {
    if len(credential)<16||len(credential)>4096{return false}
    for _,b:=range credential {
        if b<'!'||b>'~'{return false}
    }
    return true
}

// Dormant invocation-only transport. The trusted operator must supply an
// already-authorized, locally scoped status credential explicitly. This
// function never looks up a key, reads a file/environment, starts a listener,
// calls a different route, or treats transport success as a resource lease.
func fetchLocalStatus(ctx context.Context, credential []byte) (Status,error) {
    transport:=&http.Transport{
        Proxy:nil,
        DisableKeepAlives:true, // no reused connection, hence no GET retry on stale connection
        DisableCompression:true,
        MaxResponseHeaderBytes:16*1024,
        ResponseHeaderTimeout:statusTimeout,
        DialContext:func(ctx context.Context,network,address string)(net.Conn,error){
            if network!="tcp"||address!=localStatusAddress {
                return nil,errors.New("status destination denied")
            }
            d:=net.Dialer{Timeout:statusTimeout}
            return d.DialContext(ctx,"tcp4",localStatusAddress)
        },
    }
    defer transport.CloseIdleConnections()
    return fetchStatusOnce(ctx,credential,transport)
}

// Internal seam allows an in-memory fake RoundTripper for model-free tests.
// No runtime caller selects transport, URL, method, proxy, or credentials.
func fetchStatusOnce(ctx context.Context, credential []byte, transport http.RoundTripper)(Status,error) {
    if ctx==nil||transport==nil||!validScopedCredential(credential){
        return Status{},errors.New("status authority unavailable")
    }
    ctx,cancel:=context.WithTimeout(ctx,statusTimeout)
    defer cancel()
    req,e:=http.NewRequestWithContext(ctx,http.MethodGet,localStatusURL,nil)
    if e!=nil{return Status{},errors.New("status request invalid")}
    req.Header.Set("Accept","application/json")
    req.Header.Set("Authorization","Bearer "+string(credential))
    req.Close=true
    client:=http.Client{Transport:transport,Timeout:statusTimeout,
        CheckRedirect:func(*http.Request,[]*http.Request)error{return http.ErrUseLastResponse},
    }
    resp,e:=client.Do(req)
    if e!=nil{return Status{},errors.New("status transport failed")}
    defer resp.Body.Close()
    if resp.StatusCode!=http.StatusOK{
        return Status{},errors.New("oMLX status access denied or unavailable")
    }
    // Strict bounded body; no response/error text or private material logged.
    raw,e:=io.ReadAll(io.LimitReader(resp.Body,maxStatusBytes+1))
    if e!=nil||len(raw)>maxStatusBytes||ctx.Err()!=nil{
        return Status{},errors.New("status response incomplete")
    }
    return ParseOMLXStatus(resp.StatusCode,raw)
}
