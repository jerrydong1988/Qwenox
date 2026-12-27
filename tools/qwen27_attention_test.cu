#define main qwenox_engine_main
#include "../src/gpu/qwenox.cpp"
#undef main
#include <random>
static void testcheck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* upload(const std::vector<T>& v){T* p;testcheck(hipMalloc(&p,v.size()*sizeof(T)));testcheck(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
template<class F>double timed(F f,int repeats){testcheck(hipDeviceSynchronize());auto start=std::chrono::steady_clock::now();for(int i=0;i<repeats;++i)f();testcheck(hipDeviceSynchronize());return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/repeats;}
int main(int argc,char** argv){
 try{
  std::mt19937 random(17319);int cases=0,variant=argc>1?atoi(argv[1]):0;double worst_abs=0,worst_rel=0,worst_cpu=0;
  const std::vector<std::pair<int,int>> sizes={{1,0},{3,0},{15,5},{16,0},{17,0},{31,33},{37,11},{63,2048},{64,2048},{65,2048},{129,8192},{512,7680},{17,32751},{512,32256}};
  for(const auto& size:sizes)for(float scale:{0.f,1.f,3.f}){
   const int p=size.first,base=size.second;
   int total=base+p;size_t qn=size_t(p)*24*256,kn=size_t(total)*4*256;constexpr int guard=64;
   std::vector<float> q(qn),k(kn),v(kn),sentinel(qn+2*guard,-12345.f);
   auto value=[&]{return (int(random()%20001)-10000)*.0001f;};
   for(auto& x:q)x=value()*scale;for(auto& x:k)x=value()*scale;for(auto& x:v)x=value();
   auto* dq=upload(q);auto* dk=upload(k);auto* dv=upload(v);auto* old=upload(sentinel);auto* candidate=upload(sentinel);
   float *part,*stat;size_t slots=size_t(p)*24*((base+p+4095)/4096);testcheck(hipMalloc(&part,slots*256*4));testcheck(hipMalloc(&stat,slots*2*4));
   auto a=[&]{k_qsa_flash<false,false,float><<<dim3((p+15)/16,24),128>>>(dq,dk,dv,old+guard,p,256,4,24,nullptr,0,nullptr,nullptr,nullptr,base,nullptr);};
   auto b=[&]{if(variant==1)qwen27_attention::launch<8,false>(dq,dk,dv,candidate+guard,p,base,part,stat);else if(variant==2)qwen27_attention::launch<8,true>(dq,dk,dv,candidate+guard,p,base,part,stat);else qwen27_attention::launch(dq,dk,dv,candidate+guard,p,base,part,stat);};
   a();b();testcheck(hipDeviceSynchronize());testcheck(hipGetLastError());
   std::vector<float> ha(sentinel.size()),hb(sentinel.size());testcheck(hipMemcpy(ha.data(),old,ha.size()*4,hipMemcpyDeviceToHost));testcheck(hipMemcpy(hb.data(),candidate,hb.size()*4,hipMemcpyDeviceToHost));
   double squared=0,denom=0,maxabs=0,cpuerr=0;bool guards=true;
   for(size_t i=0;i<ha.size();++i){if(i<guard||i>=qn+guard){guards&=ha[i]==sentinel[i]&&hb[i]==sentinel[i];continue;}if(!std::isfinite(ha[i])||!std::isfinite(hb[i]))throw std::runtime_error("nonfinite output");double d=double(ha[i])-hb[i];maxabs=std::max(maxabs,std::abs(d));squared+=d*d;denom+=double(ha[i])*ha[i];}
   for(int row:{0,p-1})for(int head:{0,23}){
    int n=base+row+1;std::vector<double> prob(n);double m=-1e100,sum=0;
    for(int key=0;key<n;++key){double dot=0;for(int d=0;d<256;++d)dot+=double(q[(size_t(row)*24+head)*256+d])*k[(size_t(key)*4+head/6)*256+d];prob[key]=dot*.0625;m=std::max(m,prob[key]);}
    for(auto& x:prob){x=std::exp(x-m);sum+=x;}
    for(int d=0;d<256;++d){double ref=0;for(int key=0;key<n;++key)ref+=prob[key]*v[(size_t(key)*4+head/6)*256+d];ref/=sum;cpuerr=std::max(cpuerr,std::abs(ref-hb[guard+(size_t(row)*24+head)*256+d]));}
   }
   double rel=std::sqrt(squared/std::max(denom,1e-30));worst_abs=std::max(worst_abs,maxabs);worst_rel=std::max(worst_rel,rel);worst_cpu=std::max(worst_cpu,cpuerr);
   bool ok=guards&&maxabs<5e-4&&rel<5e-4&&cpuerr<5e-4;
   printf("{\"case\":%d,\"rows\":%d,\"base\":%d,\"scale\":%.2f,\"max_abs\":%.9g,\"relative_l2\":%.9g,\"cpu64_max_abs\":%.9g,\"guards\":%s,\"pass\":%s}\n",cases,p,base,scale,maxabs,rel,cpuerr,guards?"true":"false",ok?"true":"false");fflush(stdout);
   if(!ok)return 1;
   if(p==512&&scale==1){double am=timed(a,3),bm=timed(b,5);printf("{\"benchmark\":true,\"variant\":%d,\"rows\":%d,\"base\":%d,\"reference_ms\":%.6f,\"wmma_ms\":%.6f,\"speedup\":%.6f}\n",variant,p,base,am,bm,am/bm);fflush(stdout);
     for(int repeat=0;repeat<32;++repeat){testcheck(hipMemset(candidate+guard,255,qn*4));b();std::vector<float> actual(hb.size());testcheck(hipMemcpy(actual.data(),candidate,actual.size()*4,hipMemcpyDeviceToHost));if(memcmp(actual.data(),hb.data(),hb.size()*4))throw std::runtime_error("non-deterministic reused output");}
   }
   for(void* x:{(void*)dq,(void*)dk,(void*)dv,(void*)old,(void*)candidate,(void*)part,(void*)stat})testcheck(hipFree(x));++cases;
  }
  printf("{\"cases\":%d,\"worst_abs\":%.9g,\"worst_relative_l2\":%.9g,\"worst_cpu64_abs\":%.9g,\"pass\":true}\n",cases,worst_abs,worst_rel,worst_cpu);return 0;
 }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 2;}
}
