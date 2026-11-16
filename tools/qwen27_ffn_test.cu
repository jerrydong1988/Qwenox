#define main qwenox_engine_main
#include "../src/gpu/qwenox.cpp"
#undef main
#include "../src/gpu/qwen27_ffn.h"
static void verifyhip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<int C,int E>void product(const uint16_t* x,const uint16_t* w,float* y,int p,int n,int k){
  if constexpr(C==0)k_gemm_wmma<64,128,2,4,2,2,32,256,E><<<((p+63)/64)*((n+127)/128),256>>>(x,w,y,p,k,n,8);
  if constexpr(C==1)k_gemm_wmma<64,128,2,2,2,4,64,128,E><<<((p+63)/64)*((n+127)/128),128>>>(x,w,y,p,k,n,8);
  if constexpr(C==2)k_gemm_wmma<128,256,2,4,4,4,32,256,E><<<((p+127)/128)*((n+255)/256),256>>>(x,w,y,p,k,n,4);
  if constexpr(C==3)k_gemm_wmma<128,128,4,2,2,4,32,256,E><<<((p+127)/128)*((n+127)/128),256>>>(x,w,y,p,k,n,4);
}
template<int C>void pair_product(const uint16_t* hi,const uint16_t* lo,const uint16_t* w,float* y,int p,int n,int k){
 if constexpr(C<4){product<C,0>(lo,w,y,p,n,k);product<C,3>(hi,w,y,p,n,k);}
 if constexpr(C==4)qwen27_ffn::product<64,128,2,4,2,2><<<((p+63)/64)*((n+127)/128),256>>>(hi,lo,w,y,p,n,k);
 if constexpr(C==5)qwen27_ffn::product<128,128,4,2,2,4><<<((p+127)/128)*((n+127)/128),256>>>(hi,lo,w,y,p,n,k);
 if constexpr(C==6)qwen27_ffn::product<64,256,2,4,2,4><<<((p+63)/64)*((n+255)/256),256>>>(hi,lo,w,y,p,n,k);
}
template<int C,int D>void packed_product(const uint16_t* hi,const uint16_t* lo,const uint8_t* w,float* y,int p,int n,int k){
 if constexpr(C==7)qwen27_ffn::product<64,128,2,4,2,2,D><<<((p+63)/64)*((n+127)/128),256>>>(hi,lo,w,y,p,n,k);
 if constexpr(C==8)qwen27_ffn::product<128,128,4,2,2,4,D><<<((p+127)/128)*((n+127)/128),256>>>(hi,lo,w,y,p,n,k);
}
template<class F>double bench(F f){for(int i=0;i<2;++i)f();verifyhip(hipDeviceSynchronize());auto start=std::chrono::steady_clock::now();for(int i=0;i<7;++i)f();verifyhip(hipDeviceSynchronize());return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/7;}
int main(int argc,char** argv){try{
 if(argc<2)return 2;hgn::Checkpoint file(argv[1]);qwen27_gemm::Lt lt;int count=0;
 for(const char* name:{"layers.0.mlp.gate_proj.weight","layers.0.mlp.down_proj.weight","layers.56.mlp.gate_proj.weight","layers.56.mlp.down_proj.weight"})for(int p:{37,511,512}){
  const auto& t=file.at(name);qwen27::validate(t);int n=int(t.dims[0]),k=int(t.dims[1]);constexpr size_t guard=64;
  uint8_t* w;uint16_t *factor,*hi,*lo;float *x,*y;size_t input=size_t(p)*k,output=size_t(p)*n;
  verifyhip(hipMalloc(&w,t.data_size));verifyhip(hipMemcpy(w,t.data,t.data_size,hipMemcpyHostToDevice));verifyhip(hipMalloc(&factor,size_t(n)*k*2));verifyhip(hipMalloc(&hi,input*2));verifyhip(hipMalloc(&lo,input*2));verifyhip(hipMalloc(&x,input*4));verifyhip(hipMalloc(&y,(output+2*guard)*4));
  std::vector<float> values(input),reference(output),actual(output+2*guard,-12345.f);for(size_t i=0;i<input;++i)values[i]=sinf(float(i%199)*.071f)*.43f+cosf(float(i%127)*.031f)*.37f;
  verifyhip(hipMemcpy(x,values.data(),input*4,hipMemcpyHostToDevice));verifyhip(hipMemcpy(y,actual.data(),actual.size()*4,hipMemcpyHostToDevice));
  if(t.dtype==5)qwen27_gemm::factor<5><<<(size_t(n)*k+255)/256,256>>>(w,factor,n,k);else qwen27_gemm::factor<6><<<(size_t(n)*k+255)/256,256>>>(w,factor,n,k);
  qwen27_gemm::split<<<(input+255)/256,256>>>(x,hi,lo,input);
  auto baseline=[&]{lt.product(factor,lo,y+guard,n,p,k,0);lt.product(factor,hi,y+guard,n,p,k,1);};baseline();verifyhip(hipMemcpy(reference.data(),y+guard,output*4,hipMemcpyDeviceToHost));double baseline_ms=p==512?bench(baseline):0;
  for(int config=0;config<9;++config){
   auto run=[&]{switch(config){case 0:pair_product<0>(hi,lo,factor,y+guard,p,n,k);break;case 1:pair_product<1>(hi,lo,factor,y+guard,p,n,k);break;case 2:pair_product<2>(hi,lo,factor,y+guard,p,n,k);break;case 3:pair_product<3>(hi,lo,factor,y+guard,p,n,k);break;case 4:pair_product<4>(hi,lo,factor,y+guard,p,n,k);break;case 5:pair_product<5>(hi,lo,factor,y+guard,p,n,k);break;case 6:pair_product<6>(hi,lo,factor,y+guard,p,n,k);break;
    case 7:if(t.dtype==5)packed_product<7,5>(hi,lo,w,y+guard,p,n,k);else packed_product<7,6>(hi,lo,w,y+guard,p,n,k);break;
    case 8:if(t.dtype==5)packed_product<8,5>(hi,lo,w,y+guard,p,n,k);else packed_product<8,6>(hi,lo,w,y+guard,p,n,k);break;}};
   run();verifyhip(hipGetLastError());verifyhip(hipMemcpy(actual.data(),y,actual.size()*4,hipMemcpyDeviceToHost));double aa=0,ee=0,maxe=0,maxref=0;bool guards=true;
   for(size_t i=0;i<guard;++i)guards&=actual[i]==-12345.f&&actual[guard+output+i]==-12345.f;
   for(size_t i=0;i<output;++i){double a=actual[guard+i],r=reference[i],d=a-r;if(!std::isfinite(a))throw std::runtime_error("nonfinite FFN output");aa+=r*r;ee+=d*d;maxe=std::max(maxe,std::abs(d));maxref=std::max(maxref,std::abs(r));}
   double rel=sqrt(ee/std::max(aa,1e-30));bool ok=guards&&rel<2e-5&&maxe/std::max(maxref,1e-20)<5e-5;double ms=p==512?bench(run):0;
   if(config>=4 && p==512){
    std::vector<float> replay(actual.size());
    for(int repeat=0;repeat<16;++repeat){
     if(config>=7)verifyhip(hipMemset(w,0,t.data_size));else verifyhip(hipMemset(factor,0,size_t(n)*k*2));run();
     verifyhip(hipMemcpy(replay.data(),y,replay.size()*4,hipMemcpyDeviceToHost));
     for(size_t i=guard;i<guard+output;++i)if(replay[i]!=0)throw std::runtime_error("stale FFN weight buffer");
     if(config>=7)verifyhip(hipMemcpy(w,t.data,t.data_size,hipMemcpyHostToDevice));
     else if(t.dtype==5)qwen27_gemm::factor<5><<<(size_t(n)*k+255)/256,256>>>(w,factor,n,k);else qwen27_gemm::factor<6><<<(size_t(n)*k+255)/256,256>>>(w,factor,n,k);
     verifyhip(hipMemset(y+guard,255,output*4));run();
     verifyhip(hipMemcpy(replay.data(),y,replay.size()*4,hipMemcpyDeviceToHost));
     if(memcmp(replay.data(),actual.data(),actual.size()*4))throw std::runtime_error("nondeterministic FFN buffer reuse");
    }
   }
   printf("{\"case\":%d,\"name\":\"%s\",\"dtype\":%u,\"rows\":%d,\"cols\":%d,\"batch\":%d,\"config\":%d,\"relative_l2\":%.9g,\"max_abs\":%.9g,\"baseline_ms\":%.6f,\"wmma_ms\":%.6f,\"guards\":%s,\"pass\":%s}\n",count,name,unsigned(t.dtype),n,k,p,config,rel,maxe,baseline_ms,ms,guards?"true":"false",ok?"true":"false");fflush(stdout);if(!ok)return 1;++count;
  }
  for(void* z:{(void*)w,(void*)factor,(void*)hi,(void*)lo,(void*)x,(void*)y})verifyhip(hipFree(z));
 }
 printf("{\"cases\":%d,\"pass\":true}\n",count);return 0;
 }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 2;}}
