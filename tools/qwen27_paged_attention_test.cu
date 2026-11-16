#include "../src/gpu/qwen27_attention.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* upload(const std::vector<T>& v){T* p;check(hipMalloc(&p,v.size()*sizeof(T)));check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
int main(){try{
 std::mt19937 rng(17821);int cases=0;
 for(auto dims:std::vector<std::pair<int,int>>{{17,240},{512,7680},{37,8191},{512,32256},{9,32767}}){
  int rows=dims.first,base=dims.second,total=base+rows,np=(total+255)/256;
  size_t qn=size_t(rows)*24*256,kn=size_t(total)*1024;
  std::vector<float> q(qn),k(kn),v(kn),pk(size_t(np+3)*256*1024,12345),pv(pk.size(),-12345);
  for(auto* a:{&q,&k,&v})for(float& x:*a)x=(int(rng()%20001)-10000)*.0001f;
  std::vector<int> table(np);for(int i=0;i<np;++i)table[i]=i+1;
  for(int repeat=0;repeat<3;++repeat){
   std::shuffle(table.begin(),table.end(),rng);
   for(int t=0;t<total;++t){size_t dst=(size_t(table[t/256])*256+t%256)*1024;std::copy_n(k.data()+size_t(t)*1024,1024,pk.data()+dst);std::copy_n(v.data()+size_t(t)*1024,1024,pv.data()+dst);}
   auto* dq=upload(q);auto* dk=upload(k);auto* dv=upload(v);auto* dpk=upload(pk);auto* dpv=upload(pv);auto* dt=upload(table);
   std::vector<float> guard(qn+128,-99999);auto* a=upload(guard);auto* b=upload(guard);
   size_t slots=size_t(rows)*24*((total+4095)/4096);float *partial,*stats;
   check(hipMalloc(&partial,slots*256*4));check(hipMalloc(&stats,slots*2*4));
   qwen27_attention::launch(dq,dk,dv,a+64,rows,base,partial,stats);
   qwen27_attention::launch(dq,dpk,dpv,b+64,rows,base,partial,stats,dt);
   check(hipDeviceSynchronize());std::vector<float> ha(guard.size()),hb(guard.size());
   check(hipMemcpy(ha.data(),a,ha.size()*4,hipMemcpyDeviceToHost));check(hipMemcpy(hb.data(),b,hb.size()*4,hipMemcpyDeviceToHost));
   if(memcmp(ha.data(),hb.data(),ha.size()*4))throw std::runtime_error("paged/contiguous mismatch");
   for(size_t i=0;i<ha.size();++i)if((i<64||i>=qn+64)?ha[i]!=guard[i]:!std::isfinite(ha[i]))throw std::runtime_error("guard/nonfinite");
   for(void* p:{(void*)dq,(void*)dk,(void*)dv,(void*)dpk,(void*)dpv,(void*)dt,(void*)a,(void*)b,(void*)partial,(void*)stats})check(hipFree(p));
   printf("PASS base=%d rows=%d permutation=%d bitwise=true\n",base,rows,repeat);fflush(stdout);++cases;
  }
 }
 printf("PASS %d paged attention cases\n",cases);return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
