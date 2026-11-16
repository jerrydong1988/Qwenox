// CPU admission/cancellation test: use the real scheduler with mock GPU copies.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <vector>
#include <cstdio>
namespace serve {struct GenReq {std::vector<int> ids;int max_tokens;};}
struct Pool {int pages=4;};
struct Model {
 std::shared_ptr<Pool> pool=std::make_shared<Pool>();
 std::vector<int> history;int table[16]={};int* page_table=table;
 void reset(){history.clear();}
 std::unique_ptr<Model> clone(){auto m=std::make_unique<Model>();m->pool=pool;return m;}
};
constexpr int hipMemcpyHostToDevice=0;
int hipMemcpy(void* dst,const void* src,size_t n,int){memcpy(dst,src,n);return 0;}
void check(int x){assert(x==0);}
#include "../src/gpu/qwen27_scheduler.h"
int main(){
 Model m;Backend b(m,3);std::atomic<bool> run{false},cancel{false};
 serve::GenReq two{{11},512},one{{22},256};
 auto a=b.acquire(two,run),c=b.acquire(two,run);assert(b.active==2&&b.free_pages.empty());
 std::set<int> occupied;
 for(auto& s:b.slots)if(s.busy)for(int p:s.pages)assert(occupied.insert(p).second);
 auto future=std::async(std::launch::async,[&]{return b.acquire(one,cancel);});
 for(int i=0;i<100&&b.queued!=1;++i)std::this_thread::sleep_for(std::chrono::milliseconds(1));
 assert(b.queued==1);cancel=true;assert(!future.get());assert(b.queued==0&&b.active==2);
 a->model().history={11};a.reset();
 auto reuse=b.acquire(one,run);assert(reuse&&b.active==2);reuse->prepare();
 auto& pages=b.slots[reuse->index].pages;
 assert(pages.size()==1&&reuse->model().table[1]==m.pool->pages+reuse->index);
 for(int p:pages)assert(std::find(b.slots[c->index].pages.begin(),b.slots[c->index].pages.end(),p)==b.slots[c->index].pages.end());
 reuse.reset();c.reset();
 for(int i=0;i<1000;++i){
  auto lease=b.acquire(serve::GenReq{{i},1+(i%4)*256},run);lease->prepare();
  lease->model().history={i};
  size_t total=b.free_pages.size();std::set<int> unique(b.free_pages.begin(),b.free_pages.end());
  for(auto& s:b.slots){total+=s.pages.size();for(int p:s.pages)assert(unique.insert(p).second);}
  assert(total==4&&unique.size()==4);
 }
 assert(b.active==0&&b.queued==0);
 puts("PASS admission, queued cancellation, guard pages, isolation and 1000 eviction/reuse cycles");
}
