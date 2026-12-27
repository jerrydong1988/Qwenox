// Qwen27 dense causal prefill. FP32 KV storage and compensated BF16 WMMA.
// No sparse selection, truncated history, or reduced-precision persistent KV.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
namespace qwen27_attention {
__device__ __forceinline__ int physical(int pos,const int* ptab){return ptab?(ptab[pos>>8]<<8)|(pos&255):pos;}
using B16 = __attribute__((ext_vector_type(16))) short;
using F8 = __attribute__((ext_vector_type(8))) float;
__device__ __forceinline__ uint16_t round_bf(float x) {
  uint32_t b=__float_as_uint(x);return uint16_t((b+0x7fff+((b>>16)&1))>>16);
}
__device__ __forceinline__ float expand(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
__device__ __forceinline__ B16 load16(const uint16_t* p){B16 v;__builtin_memcpy(&v,p,sizeof(v));return v;}
__device__ __forceinline__ void split16(const float* p,B16& hi,B16& lo){
  #pragma unroll
  for(int j=0;j<16;++j){float x=p[j];uint16_t h=round_bf(x);hi[j]=short(h);lo[j]=short(round_bf(x-expand(h)));}
}
__device__ __forceinline__ F8 mma(B16 a,B16 b,F8 c){return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c);}
__device__ __forceinline__ void transpose16(unsigned a[8]){
  unsigned lane=threadIdx.x&15,q=lane>>1;
  #pragma unroll
  for(int mask=2;mask<=8;mask*=2){unsigned tmp[8];for(int j=0;j<8;++j)tmp[j]=a[j];
    #pragma unroll
    for(int j=0;j<8;++j){unsigned peer=__shfl_xor(tmp[j^(mask>>1)],mask,32);if((unsigned(j)&(mask>>1))!=(q&(mask>>1)))a[j]=peer;}
  }
  #pragma unroll
  for(int j=0;j<8;++j){unsigned peer=__shfl_xor(a[j],1,32);a[j]=(lane&1)?((peer>>16)|(a[j]&0xffff0000u)):((a[j]&0xffffu)|(peer<<16));}
}
__device__ __forceinline__ void packed_split16(const float* p,unsigned hi[8],unsigned lo[8]){
  #pragma unroll
  for(int j=0;j<4;++j){float4 f=*reinterpret_cast<const float4*>(p+4*j);float v[4]={f.x,f.y,f.z,f.w};
    #pragma unroll
    for(int pair=0;pair<2;++pair){uint16_t a=round_bf(v[2*pair]),b=round_bf(v[2*pair+1]);hi[2*j+pair]=unsigned(a)|(unsigned(b)<<16);lo[2*j+pair]=unsigned(round_bf(v[2*pair]-expand(a)))|(unsigned(round_bf(v[2*pair+1]-expand(b)))<<16);}
  }
}

// Waves score disjoint 16-key stripes. All 16 rows are independent query
// positions of one Q head; output dimensions are partitioned across waves.
// Each product uses hi*hi + hi*lo + lo*hi + lo*lo with FP32 accumulation.
template<int Waves=4,bool TransposeV=false,bool Split=false>
__global__ void __launch_bounds__(Waves*32)
prefill(const float* __restrict__ q,const float* __restrict__ keys,
        const float* __restrict__ values,float* __restrict__ out,int rows,int base,
        float* __restrict__ partial=nullptr,float* __restrict__ statistics=nullptr,const int* ptab=nullptr){
  static_assert(Waves==4||Waves==8,"supported wave geometry");
  constexpr int DH=256,HQ=24,HKV=4,KT=Waves*16,DT=16/Waves;
  const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,col=lane&15;
  const int first=int(blockIdx.x)*16,head=blockIdx.y,kvhead=head/6;
  const int ntok=min(base+rows,base+first+16);
  const int halfrow=lane>>1;
  const int arow=(lane&1)?((lane&16)?halfrow:((halfrow+4)&7)):
                         ((lane&16)?8+((halfrow+4)&7):halfrow);
  __shared__ uint16_t qhi[16][264],qlo[16][264];
  __shared__ uint16_t phi[16][KT+8],plo[16][KT+8];
  __shared__ float maxima[Waves][16],sums[Waves][16];
  for(int i=tid;i<16*DH;i+=Waves*32){
    int r=i/DH,d=i%DH;float x=first+r<rows?q[(size_t(first+r)*HQ+head)*DH+d]:0;
    uint16_t h=round_bf(x);qhi[r][d]=h;qlo[r][d]=round_bf(x-expand(h));
  }
  __syncthreads();
  float running_m[8],running_l[8];F8 acc[DT];
  #pragma unroll
  for(int e=0;e<8;++e){running_m[e]=-1e30f;running_l[e]=0;}
  #pragma unroll
  for(int d=0;d<DT;++d)acc[d]=F8{};
  #pragma unroll 1
  for(int keybase=Split?int(blockIdx.z)*4096:0;keybase<(Split?min(ntok,(int(blockIdx.z)+1)*4096):ntok);keybase+=KT){
    const int key=keybase+wave*16+col;
    const float* kp=keys+(size_t(physical(key<ntok?key:0,ptab))*HKV+kvhead)*DH;
    F8 high{},low{};
    #pragma unroll 1
    for(int d=0;d<DH;d+=16){
      B16 ah=load16(&qhi[arow][d]),al=load16(&qlo[arow][d]),bh,bl;
      split16(kp+d,bh,bl);
      high=mma(ah,bh,high);low=mma(ah,bl,low);low=mma(al,bh,low);low=mma(al,bl,low);
    }
    F8 score,maximum;
    #pragma unroll
    for(int e=0;e<8;++e){
      const int row=(lane<16?0:8)+e;
      float s=(key>=ntok||key>base+first+row||first+row>=rows)?-1e30f:(high[e]+low[e])*.0625f;
      score[e]=s;
      #pragma unroll
      for(int mask=1;mask<16;mask*=2)s=fmaxf(s,__shfl_xor(s,mask,32));
      maximum[e]=s;
    }
    if(lane<8)maxima[wave][lane]=maximum[lane];
    else if(lane>=16&&lane<24)maxima[wave][8+lane-16]=maximum[lane-16];
    __syncthreads();
    float rowmax=-1e30f;
    if(lane<16){rowmax=maxima[0][lane];for(int k=1;k<Waves;++k)rowmax=fmaxf(rowmax,maxima[k][lane]);}
    #pragma unroll
    for(int e=0;e<8;++e){
      const int row=(lane<16?0:8)+e;
      float m=fmaxf(running_m[e],__shfl(rowmax,row,32));
      float p=score[e]<=-1e29f?0.f:expf(score[e]-m);
      float correction=expf(running_m[e]-m),ls=p;
      #pragma unroll
      for(int mask=1;mask<16;mask*=2)ls+=__shfl_xor(ls,mask,32);
      running_l[e]=running_l[e]*correction+ls;running_m[e]=m;
      #pragma unroll
      for(int d=0;d<DT;++d)acc[d][e]*=correction;
      uint16_t h=round_bf(p);phi[row][wave*16+col]=h;plo[row][wave*16+col]=round_bf(p-expand(h));
    }
    __syncthreads();
    #pragma unroll 1
    for(int stripe=0;stripe<Waves;++stripe){
      B16 ah=load16(&phi[arow][stripe*16]),al=load16(&plo[arow][stripe*16]);
      if constexpr(TransposeV){
        #pragma unroll
        for(int d=0;d<DT;d+=2){
          int pos=keybase+stripe*16+col;
          const float* vp=values+(size_t(physical(pos<ntok?pos:0,ptab))*HKV+kvhead)*DH+wave*(DT*16)+(d+(lane>>4))*16;
          unsigned vh[8],vl[8],oh[8],ol[8];packed_split16(vp,vh,vl);transpose16(vh);transpose16(vl);
          #pragma unroll
          for(int j=0;j<8;++j){oh[j]=__shfl_xor(vh[j],16,32);ol[j]=__shfl_xor(vl[j],16,32);}
          #pragma unroll
          for(int half=0;half<2;++half){
            unsigned h[8],l[8];
            #pragma unroll
            for(int j=0;j<8;++j){h[j]=(lane>>4)==half?vh[j]:oh[j];l[j]=(lane>>4)==half?vl[j]:ol[j];}
            B16 bh,bl;__builtin_memcpy(&bh,h,32);__builtin_memcpy(&bl,l,32);
            F8 correction{};correction=mma(ah,bl,correction);correction=mma(al,bh,correction);correction=mma(al,bl,correction);
            acc[d+half]=mma(ah,bh,acc[d+half]);acc[d+half]+=correction;
          }
        }
      }else{
      #pragma unroll
      for(int d=0;d<DT;++d){
        B16 bh,bl;
        #pragma unroll
        for(int k=0;k<16;++k){
          int pos=keybase+stripe*16+k;
          float v=values[(size_t(physical(pos<ntok?pos:0,ptab))*HKV+kvhead)*DH+wave*(DT*16)+d*16+col];
          uint16_t h=round_bf(v);bh[k]=short(h);bl[k]=short(round_bf(v-expand(h)));
        }
        F8 correction{};
        correction=mma(ah,bl,correction);correction=mma(al,bh,correction);correction=mma(al,bl,correction);
        acc[d]=mma(ah,bh,acc[d]);acc[d]+=correction;
      }
      }
    }
    // The next maxima barrier completes all PV reads before reusing phi/plo.
  }
  if(lane<8)sums[wave][lane]=running_l[lane];
  else if(lane>=16&&lane<24)sums[wave][8+lane-16]=running_l[lane-16];
  __syncthreads();
  #pragma unroll
  for(int e=0;e<8;++e){
    int row=(lane<16?0:8)+e;
    if(first+row<rows){
      float total=0;for(int k=0;k<Waves;++k)total+=sums[k][row];
      size_t tokenhead=size_t(first+row)*HQ+head;
      if constexpr(Split){
        size_t slot=size_t(blockIdx.z)*rows*HQ+tokenhead;
        if(wave==0&&col==0){statistics[slot*2]=running_m[e];statistics[slot*2+1]=total;}
        #pragma unroll
        for(int d=0;d<DT;++d)partial[slot*DH+wave*(DT*16)+d*16+col]=acc[d][e];
      }else{
      float inv=1.f/total;
      #pragma unroll
      for(int d=0;d<DT;++d)out[(size_t(first+row)*HQ+head)*DH+wave*(DT*16)+d*16+col]=acc[d][e]*inv;
      }
    }
  }
}
__global__ void combine(const float* __restrict__ partial,const float* __restrict__ statistics,
                        float* __restrict__ out,int rows,int splits){
  const size_t tokenhead=blockIdx.x;const int d=threadIdx.x*4;
  float maximum=-1e30f,total=0;
  for(int s=0;s<splits;++s){const float* ml=statistics+(size_t(s)*rows*24+tokenhead)*2;if(ml[1]>0)maximum=fmaxf(maximum,ml[0]);}
  float4 sum=make_float4(0,0,0,0);
  for(int s=0;s<splits;++s){size_t slot=size_t(s)*rows*24+tokenhead;const float* ml=statistics+slot*2;float factor=ml[1]>0?expf(ml[0]-maximum):0;total+=factor*ml[1];float4 v=*reinterpret_cast<const float4*>(partial+slot*256+d);sum.x+=factor*v.x;sum.y+=factor*v.y;sum.z+=factor*v.z;sum.w+=factor*v.w;}
  const float inv=1.f/total;sum.x*=inv;sum.y*=inv;sum.z*=inv;sum.w*=inv;
  *reinterpret_cast<float4*>(out+tokenhead*256+d)=sum;
}
template<int Waves=4,bool TransposeV=false>
inline void launch(const float* q,const float* keys,const float* values,float* out,
                   int rows,int base,float* partial,float* statistics,const int* ptab=nullptr){
  const int splits=(base+rows+4095)/4096;
  if(splits==1)prefill<Waves,TransposeV,false><<<dim3((rows+15)/16,24),Waves*32>>>(q,keys,values,out,rows,base,nullptr,nullptr,ptab);
  else{
    prefill<Waves,TransposeV,true><<<dim3((rows+15)/16,24,splits),Waves*32>>>(q,keys,values,out,rows,base,partial,statistics,ptab);
    combine<<<rows*24,64>>>(partial,statistics,out,rows,splits);
  }
}
} // namespace qwen27_attention
