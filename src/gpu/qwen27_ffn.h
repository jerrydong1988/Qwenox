// Compensated Qwen27 FFN: reuse each weight tile for both input planes.
// Included after the common WMMA fragment helpers. Persistent weights and
// scale factoring is unchanged; both dot products accumulate in FP32. Direct
// packed loads reproduce factor<5/6> exactly and avoid a full BF16 scratch write.
#pragma once
namespace qwen27_ffn {
template<int Dtype>
__device__ __forceinline__ uint4 factor8(const uint8_t* weights, int row, int col, int depth) {
  uint16_t result[8];
  if constexpr(Dtype==5){
    constexpr float fp4[16]={0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
    const uint8_t* packed=weights+64+size_t(row)*(depth/2+depth/16);
    const uint32_t codes=*reinterpret_cast<const uint32_t*>(packed+col/2);
    const float scale=qwen27_fast::e4m3(packed[depth/2+col/16]);
    #pragma unroll
    for(int i=0;i<8;++i)result[i]=qwen27_gemm::round_bf16(fp4[(codes>>(i*4))&15]*scale);
  }else{
    static_assert(Dtype==6,"supported direct weight type");
    const uint2 codes=*reinterpret_cast<const uint2*>(weights+size_t(row)*depth+col);
    #pragma unroll
    for(int i=0;i<8;++i)result[i]=qwen27_gemm::round_bf16(qwen27_fast::e4m3(uint8_t((i<4?codes.x:codes.y)>>(8*(i%4)))));
  }
  uint4 result4;__builtin_memcpy(&result4,result,sizeof(result4));return result4;
}

template<int BM, int BN, int MW, int NW, int RM, int RN, int Dtype=-1>
__global__ void __launch_bounds__(256)
product(const uint16_t* __restrict__ high, const uint16_t* __restrict__ low,
        const void* __restrict__ weights, float* __restrict__ output,
        int rows, int columns, int depth) {
  constexpr int NT=256, KS=32, STRIDE=40, BREG=8*STRIDE+8;
  constexpr int AL=BM*4/NT, BL=BN*4/NT;
  static_assert(MW*NW==8 && BM==MW*RM*16 && BN==NW*RN*16, "tile geometry");
  static_assert(BM*4%NT==0 && BN*4%NT==0, "staging geometry");
  __shared__ uint16_t ah[2][BM*STRIDE], al[2][BM*STRIDE];
  __shared__ uint16_t bw[2][(BN/8)*BREG];
  const int tid=threadIdx.x, lane=tid&31, wave=tid>>5;
  const int blocks_m=(rows+BM-1)/BM, blocks_n=(columns+BN-1)/BN;
  const int group=blockIdx.x/(4*blocks_n), rest=blockIdx.x%(4*blocks_n);
  const int group_size=min(4,blocks_m-group*4);
  const int m0=(group*4+rest%group_size)*BM, n0=(rest/group_size)*BN;
  const int wm=(wave/NW)*RM*16, wn=(wave%NW)*RN*16;
  const int halfrow=lane>>1;
  const int row_a=(lane&1)?((lane&16)?halfrow:((halfrow+4)&7)):
                           ((lane&16)?8+((halfrow+4)&7):halfrow);
  size_t global_a[AL], global_b[BL];
  int local_a[AL],local_b[BL],weight_row[BL],weight_column[BL];
  #pragma unroll
  for(int j=0;j<AL;++j){
    const int i=tid+j*NT,q=i%4,b=(i/4)%8;
    const int r=(i/32)*8+(b&1)*4+b/2;
    global_a[j]=size_t(min(m0+r,rows-1))*depth+q*8;
    local_a[j]=r*STRIDE+q*8;
  }
  #pragma unroll
  for(int j=0;j<BL;++j){
    const int i=tid+j*NT,q=i%4,b=(i/4)%8;
    const int r=(i/32)*8+(b&1)*4+b/2;
    global_b[j]=size_t(min(n0+r,columns-1))*depth+q*8;
    weight_row[j]=min(n0+r,columns-1);weight_column[j]=q*8;
    local_b[j]=(r/8)*BREG+(r%8)*STRIDE+q*8;
  }
  qw_floatx8 sum_hi[RM][RN]{},sum_lo[RM][RN]{};
  uint4 next_hi[AL],next_lo[AL],next_w[BL];
  #define Q27_FFN_LOAD(STEP) \
    do { \
      _Pragma("unroll") for(int j=0;j<AL;++j){ \
        next_hi[j]=*reinterpret_cast<const uint4*>(high+global_a[j]+(STEP)*KS); \
        next_lo[j]=*reinterpret_cast<const uint4*>(low+global_a[j]+(STEP)*KS); \
      } \
      _Pragma("unroll") for(int j=0;j<BL;++j){ \
        if constexpr(Dtype<0)next_w[j]=*reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(weights)+global_b[j]+(STEP)*KS); \
        else next_w[j]=factor8<Dtype>(static_cast<const uint8_t*>(weights),weight_row[j],weight_column[j]+(STEP)*KS,depth); \
      } \
    } while(0)
  #define Q27_FFN_STORE(BUFFER) \
    do { \
      _Pragma("unroll") for(int j=0;j<AL;++j){ \
        *reinterpret_cast<uint4*>(ah[BUFFER]+local_a[j])=next_hi[j]; \
        *reinterpret_cast<uint4*>(al[BUFFER]+local_a[j])=next_lo[j]; \
      } \
      _Pragma("unroll") for(int j=0;j<BL;++j) \
        *reinterpret_cast<uint4*>(bw[BUFFER]+local_b[j])=next_w[j]; \
    } while(0)
  const int steps=depth/KS;
  Q27_FFN_LOAD(0);Q27_FFN_STORE(0);__syncthreads();
  #pragma unroll 1
  for(int step=0;step<steps;++step){
    Q27_FFN_LOAD(min(step+1,steps-1));
    const int current=step&1;
    #pragma unroll
    for(int k=0;k<KS;k+=16){
      qw_shortx16 h[RM],l[RM];
      #pragma unroll
      for(int i=0;i<RM;++i){
        const int offset=(wm+i*16+row_a)*STRIDE+k;
        h[i]=qw_ld16(ah[current]+offset);l[i]=qw_ld16(al[current]+offset);
      }
      #pragma unroll
      for(int j=0;j<RN;++j){
        const int col=wn+j*16+(lane&15);
        qw_shortx16 b=qw_ld16(bw[current]+(col/8)*BREG+(col%8)*STRIDE+k);
        #pragma unroll
        for(int i=0;i<RM;++i){
          sum_hi[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(h[i],b,sum_hi[i][j]);
          sum_lo[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(l[i],b,sum_lo[i][j]);
        }
      }
    }
    // The other buffer was consumed before the previous block-wide barrier.
    Q27_FFN_STORE(current^1);__syncthreads();
  }
  #undef Q27_FFN_LOAD
  #undef Q27_FFN_STORE
  #pragma unroll
  for(int i=0;i<RM;++i){
    const int r=m0+wm+i*16+(lane>>4)*8;
    #pragma unroll
    for(int j=0;j<RN;++j){
      const int c=n0+wn+j*16+(lane&15);
      #pragma unroll
      for(int e=0;e<8;++e)if(r+e<rows && c<columns)
        output[size_t(r+e)*columns+c]=sum_hi[i][j][e]+sum_lo[i][j][e];
    }
  }
}

inline void packed_nvfp4(const uint16_t* high,const uint16_t* low,const uint8_t* weights,
                         float* output,int rows,int columns,int depth){
  // The long reduction of the down projection favors the smaller token tile.
  if(columns==5120)product<64,128,2,4,2,2,5><<<((rows+63)/64)*((columns+127)/128),256>>>(high,low,weights,output,rows,columns,depth);
  else product<128,128,4,2,2,4,5><<<((rows+127)/128)*((columns+127)/128),256>>>(high,low,weights,output,rows,columns,depth);
}
inline void factored_fp8(const uint16_t* high,const uint16_t* low,const uint16_t* weights,
                         float* output,int rows,int columns,int depth){
  // Materializing FP8's exact BF16 values is faster here than repeated unpack.
  product<128,128,4,2,2,4><<<((rows+127)/128)*((columns+127)/128),256>>>(high,low,weights,output,rows,columns,depth);
}
} // namespace qwen27_ffn
