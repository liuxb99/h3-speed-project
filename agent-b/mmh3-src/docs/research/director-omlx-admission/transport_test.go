package admission

import (
    "context"
    "errors"
    "io"
    "net/http"
    "strings"
    "testing"
)

type fakeRoundTrip func(*http.Request)(*http.Response,error)
func(f fakeRoundTrip)RoundTrip(r *http.Request)(*http.Response,error){return f(r)}
const fakeCredential="synthetic-test-authority-0001"
func reply(code int,body string)*http.Response{
    return &http.Response{StatusCode:code,Header:make(http.Header),Body:io.NopCloser(strings.NewReader(body))}
}

func TestTransportExactOneRequest(t *testing.T){
    calls:=0
    fake:=fakeRoundTrip(func(r *http.Request)(*http.Response,error){
        calls++
        if r.URL.String()!=localStatusURL||r.Method!="GET"||r.Body!=nil||
           r.Header.Get("Authorization")!="Bearer "+fakeCredential||
           r.Header.Get("Accept")!="application/json"||!r.Close{
            t.Fatalf("wrong request method/destination/body/header")
        }
        if _,ok:=r.Context().Deadline();!ok{t.Fatal("missing deadline")}
        return reply(200,good),nil
    })
    s,e:=fetchStatusOnce(context.Background(),[]byte(fakeCredential),fake)
    if e!=nil||s.Version!="0.8.9"||calls!=1{t.Fatal(s,e,calls)}
}

func TestTransportDeniedAndNoRetry(t *testing.T){
    for _,c:=range []int{301,302,307,308,401,403,404,429,500}{
        calls:=0
        f:=fakeRoundTrip(func(r *http.Request)(*http.Response,error){
            calls++
            response:=reply(c,good)
            response.Header.Set("Location","http://example.invalid/")
            return response,nil
        })
        if _,e:=fetchStatusOnce(context.Background(),[]byte(fakeCredential),f);e==nil||calls!=1{t.Fatal(c,calls,e)}
    }
    for _,body:=range []string{"null","",strings.Repeat("x",maxStatusBytes+1),`{"status":"ok"}`}{
        calls:=0
        f:=fakeRoundTrip(func(*http.Request)(*http.Response,error){calls++;return reply(200,body),nil})
        if _,e:=fetchStatusOnce(context.Background(),[]byte(fakeCredential),f);e==nil||calls!=1{t.Fatal(calls,e)}
    }
    calls:=0
    f:=fakeRoundTrip(func(*http.Request)(*http.Response,error){
        calls++;return nil,errors.New("synthetic transport error "+fakeCredential)
    })
    if _,e:=fetchStatusOnce(context.Background(),[]byte(fakeCredential),f);e==nil||calls!=1||strings.Contains(e.Error(),fakeCredential){t.Fatal(calls,e)}
}

func TestTransportNoAuthorityAndCancelled(t *testing.T){
    calls:=0
    f:=fakeRoundTrip(func(*http.Request)(*http.Response,error){calls++;return reply(200,good),nil})
    for _,credential:=range [][]byte{nil,[]byte("short"),[]byte(fakeCredential+"\r\n"),[]byte(strings.Repeat("x",4097))}{
        if _,e:=fetchStatusOnce(context.Background(),credential,f);e==nil||calls!=0{t.Fatal(calls,e)}
    }
    if _,e:=fetchStatusOnce(nil,[]byte(fakeCredential),f);e==nil||calls!=0{t.Fatal(calls,e)}
    ctx,cancel:=context.WithCancel(context.Background());cancel()
    if _,e:=fetchStatusOnce(ctx,[]byte(fakeCredential),f);e==nil||calls!=0{t.Fatal("cancelled accepted or touched transport")}
    var typedNil fakeRoundTrip
    if _,e:=fetchStatusOnce(context.Background(),[]byte(fakeCredential),typedNil);e==nil{t.Fatal("typed nil accepted")}
}
