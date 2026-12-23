#include "models/qwen3vl/qwen3vl.h"
#include "models/h3/prompt_format.h"
#include <fstream>
#include <cstdio>
#include <stdexcept>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <array>
namespace te=h3::text_encoder;
template<class T> void read_exact(std::ifstream &f,T* p,size_t n){if(!f.read(reinterpret_cast<char*>(p),n*sizeof(T)))throw std::runtime_error("short input");}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char**argv){
 try{
  if(argc!=6)throw std::runtime_error("usage: oracle input checkpoint tokenizer precision output");
  std::ifstream f(argv[1],std::ios::binary);std::array<uint32_t,7> hdr;read_exact(f,hdr.data(),hdr.size());
  auto [n,w,h,gw,gh,b,e]=hdr;if(n!=421||w!=128||h!=544||gw!=8||gh!=34||b!=7||e!=75)throw std::runtime_error("input contract");
  std::vector<int32_t> ids(n);std::vector<float> pos(3*n);std::vector<uint8_t> rgb(w*h*3);
  read_exact(f,ids.data(),ids.size());read_exact(f,pos.data(),pos.size());read_exact(f,rgb.data(),rgb.size());if(f.peek()!=EOF)throw std::runtime_error("trailing input");
  if(ids[81]!=220)throw std::runtime_error("token identity mismatch");
  const te::Picture pic{.rgb=rgb.data(),.h=int(h),.w=int(w)};const te::Grid grid{int(gh),int(gw)};const std::pair<int,int> span{int(b),int(e)};
  const te::TokenBatch batch{.ids=ids,.positions=pos,.pictures=std::span(&pic,1),.grids=std::span(&grid,1),.vision_spans=std::span(&span,1),.apply_final_norm=false};
  auto mode=std::string(argv[4]);auto precision=mode=="nvfp4"?te::WeightPrecision::nvfp4:mode=="int8"?te::WeightPrecision::int8:throw std::runtime_error("invalid precision");
  size_t free0,total;ck(cudaMemGetInfo(&free0,&total));if(free0<(12ull<<30))throw std::runtime_error("GPU not idle enough for oracle");
  std::printf("input=%u tokens vision=%u..%u token81=%d gpu_free_before=%zu\n",n,b,e,ids[81],free0);std::fflush(stdout);
  auto t0=std::chrono::steady_clock::now();cudaStream_t st;ck(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
  te::OpenOptions opts{.precision=precision,.allow_pin=false,.load_vision=true,.vram_budget_bytes=11ull<<30,.added_tokens=h3::model::prompt_format::added_tokens()};
  auto enc=te::open(argv[2],argv[3],opts);
  auto t1=std::chrono::steady_clock::now();auto out=te::encode(*enc,batch,st);ck(cudaStreamSynchronize(st));auto t2=std::chrono::steady_clock::now();
  if(out.size()!=421*5120)throw std::runtime_error("wrong output size");
  for(auto v:out)if(!std::isfinite(__bfloat162float(v)))throw std::runtime_error("nonfinite context");
  if(std::filesystem::exists(argv[5]))throw std::runtime_error("output exists");
  std::ofstream os(argv[5],std::ios::binary);os.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(out[0]));os.close();if(!os)throw std::runtime_error("write failed");
  enc.reset();ck(cudaStreamDestroy(st));size_t free1;ck(cudaMemGetInfo(&free1,&total));
  std::printf("precision=%s shape=421x5120 finite=%zu load_s=%.3f encode_s=%.3f free_after=%zu\n",mode.c_str(),out.size(),std::chrono::duration<double>(t1-t0).count(),std::chrono::duration<double>(t2-t1).count(),free1);return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
