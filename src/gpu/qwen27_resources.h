// Included inside namespace qwen27 after Matrix. Immutable weights and physical
// KV pages are shared; every request slot owns its recurrent and draft state.
struct SharedWeights {
  std::string path;
  hgn::Checkpoint ck;
  Allocations memory;
  std::unordered_map<std::string,Matrix> matrices;
  std::unordered_map<std::string,float*> vectors;
  explicit SharedWeights(const char* p):path(p),ck(p){}
  Matrix matrix(const std::string& name,int r,int c){
    auto it=matrices.find(name);if(it!=matrices.end())return it->second;
    const auto& t=required(ck,name,{uint64_t(r),uint64_t(c)});
    auto* p=memory.get<uint8_t>(t.data_size);
    check(hipMemcpy(p,t.data,t.data_size,hipMemcpyHostToDevice));
    Matrix m{p,t.dtype==5&&t.qparam==1?51:int(t.dtype),r,c,can_factor(t)};
    matrices.emplace(name,m);return m;
  }
  float* vector(const std::string& name,std::initializer_list<uint64_t> dims){
    auto it=vectors.find(name);if(it!=vectors.end())return it->second;
    auto h=dequant(required(ck,name,dims));auto* p=memory.get<float>(h.size());
    check(hipMemcpy(p,h.data(),h.size()*sizeof(float),hipMemcpyHostToDevice));
    vectors.emplace(name,p);return p;
  }
};
struct KvPool {
  static constexpr int page_size=256;
  Allocations memory;
  int pages,slots,planes;
  std::vector<float*> keys,values;
  // Each slot has one private guard page for speculative lookahead. It is not
  // usable as request capacity and cannot consume another request's reservation.
  KvPool(int tokens,int nslots,int layers):pages((tokens+255)/256),slots(nslots),planes(layers){
    for(int i=0;i<planes;++i){
      keys.push_back(memory.get<float>(size_t(pages+slots)*256*1024));
      values.push_back(memory.get<float>(size_t(pages+slots)*256*1024));
    }
  }
};
// Fair execution quanta interleave prefill chunks and decode rounds. Kernels
// retain their validated arithmetic and default-stream behavior. No request
// owns the GPU lock for its entire generation.
struct GpuTurn {
  inline static std::mutex mutex;
  inline static std::condition_variable cv;
  inline static uint64_t next=0,serving=0;
  GpuTurn(){std::unique_lock<std::mutex> lock(mutex);auto ticket=next++;cv.wait(lock,[&]{return ticket==serving;});}
  ~GpuTurn(){(void)hipDeviceSynchronize();{std::lock_guard<std::mutex> lock(mutex);++serving;}cv.notify_all();}
  GpuTurn(const GpuTurn&)=delete;
};
__global__ void cache_rows(const float* src,float* cache,int start,int count,const int* ptab,const int* dynamic=nullptr){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count*1024)return;
  int pos=(dynamic?*dynamic:start)+i/1024;
  cache[size_t(kv_phys(pos,ptab))*1024+i%1024]=src[i];
}
