// Included inside qwen27 after Model. Admission reserves the entire bounded
// request before computation, so two growing sequences cannot deadlock the pool.
struct Backend {
  struct Slot {Model* model;bool busy=false;std::vector<int> pages;};
  Model& primary;
  std::vector<std::unique_ptr<Model>> owned;
  std::vector<Slot> slots;
  std::vector<int> free_pages;
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<uint64_t> waiters;
  uint64_t ticket=0;
  std::atomic<int> active{0},queued{0};
  Backend(Model& m,int n):primary(m){
    slots.push_back({&m});
    for(int i=1;i<n;++i){owned.push_back(m.clone());slots.push_back({owned.back().get()});}
    if(m.pool)for(int i=m.pool->pages-1;i>=0;--i)free_pages.push_back(i);
  }
  struct Lease {
    Backend& backend;int index;
    Model& model(){return *backend.slots[index].model;}
    void prepare(){
      auto& slot=backend.slots[index];auto& m=model();
      if(m.pool){
        auto table=slot.pages;table.push_back(m.pool->pages+index);
        check(hipMemcpy(m.page_table,table.data(),table.size()*sizeof(int),hipMemcpyHostToDevice));
      }
      if(m.history.empty())m.reset();
    }
    ~Lease(){std::lock_guard<std::mutex> lock(backend.mutex);backend.slots[index].busy=false;--backend.active;backend.cv.notify_all();}
  };
  void evict(Slot& s){
    for(int page:s.pages)free_pages.push_back(page);
    s.pages.clear();s.model->history.clear();
  }
  std::unique_ptr<Lease> acquire(const serve::GenReq& request,const std::atomic<bool>& cancel){
    std::unique_lock<std::mutex> lock(mutex);
    const auto id=ticket++;waiters.push_back(id);++queued;
    const int need=int((request.ids.size()+size_t(request.max_tokens)-1+255)/256);
    auto leave=[&]{auto it=std::find(waiters.begin(),waiters.end(),id);if(it!=waiters.end())waiters.erase(it);--queued;cv.notify_all();};
    while(!cancel){
      if(waiters.front()==id){
        int chosen=-1;size_t best=0;
        for(int i=0;i<int(slots.size());++i)if(!slots[i].busy){
          const auto& h=slots[i].model->history;
          const size_t match=h.size()<=request.ids.size()&&std::equal(h.begin(),h.end(),request.ids.begin())?h.size():0;
          if(chosen<0||match>best){chosen=i;best=match;}
        }
        if(chosen>=0){
          auto& s=slots[chosen];
          if(!best)evict(s);
          if(primary.pool){
            for(int i=0;i<int(slots.size())&&s.pages.size()+free_pages.size()<size_t(need);++i)
              if(i!=chosen&&!slots[i].busy)evict(slots[i]);
          }
          if(!primary.pool||s.pages.size()+free_pages.size()>=size_t(need)){
            if(primary.pool){
              while(s.pages.size()>size_t(need)){free_pages.push_back(s.pages.back());s.pages.pop_back();}
              while(s.pages.size()<size_t(need)){s.pages.push_back(free_pages.back());free_pages.pop_back();}
            }
            s.busy=true;++active;leave();return std::unique_ptr<Lease>(new Lease{*this,chosen});
          }
        }
      }
      cv.wait_for(lock,std::chrono::milliseconds(25));
    }
    leave();return {};
  }
};
