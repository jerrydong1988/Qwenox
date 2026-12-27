struct Cfg {
  std::string dir;
  uint64_t cap_bytes = 20ull << 30;
  size_t min_tokens = 4096;
  uint64_t queue_bytes = 1024ull << 20;  // captured but not yet written
};

// Model identity for the cache fingerprint (set by main before serve::run).
static std::vector<std::string> g_model_files;  // base + overlays
static std::string g_vision_file;

static const int FMT = 1;  // A4 layout version (part of the fingerprint)

// ---- hashing ----------------------------------------------------------------
static inline uint64_t mix64(uint64_t z) {  // splitmix64 finalizer
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
static uint64_t hash_toks(uint64_t h, const int* p, size_t n) {
  for (size_t i = 0; i < n; i++) {
    h ^= (uint32_t)p[i];
    h *= 1099511628211ULL;
  }
  return mix64(h);
}
static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
// Content checksum: four independent lanes (xxhash-style rounds), so verifying
// a restore runs near memory speed.
static uint64_t sum64(const void* data, size_t n) {
  const char* p = (const char*)data;
  const uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL;
  uint64_t a[4] = {P1, P2, ~P1, ~P2};
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (int k = 0; k < 4; k++) {
      uint64_t w;
      memcpy(&w, p + i + 8 * k, 8);
      a[k] = rotl64(a[k] + w * P2, 31) * P1;
    }
  uint64_t h = mix64(n);
  for (int k = 0; k < 4; k++) h = mix64(h ^ a[k]);
  for (; i < n; i++) h = mix64(h ^ (uint8_t)p[i]);
  return h;
}
// c[i] = key of the prefix of i full pages; c[0] = seed. A page's key covers
// the whole prefix, so equal keys mean equal KV for that page.
static std::vector<uint64_t> chain(uint64_t seed, const int* t, int npages) {
  std::vector<uint64_t> c((size_t)npages + 1);
  c[0] = seed;
  for (int i = 0; i < npages; i++)
    c[(size_t)i + 1] =
        hash_toks(mix64(c[(size_t)i] + 0x6b76636bULL), t + (size_t)i * KV_PAGE, KV_PAGE);
  return c;
}
// MTP row r pairs h_r with token r+1: a page's MTP rows also depend on the
// first token of the next page.
static uint64_t mtp_key(uint64_t page_key, int look) {
  return mix64(page_key ^ mix64(0x6d747073ULL + (uint32_t)look));
}
static uint64_t ck_id(uint64_t seed, const int* t, size_t n) {
  return hash_toks(mix64(seed ^ 0x636b6964ULL), t, n);
}

static uint64_t g_fp = 0, g_vis_id = 0;
static uint64_t file_id(const std::string& path) {
  std::error_code ec;
  uint64_t h = mix64((uint64_t)std::filesystem::file_size(path, ec));
  for (unsigned char ch : std::filesystem::path(path).filename().string()) h = mix64(h ^ ch);
  return h;
}
// Plain requests: the fingerprint. M-RoPE requests: placeholder ids are
// pixel-agnostic, so the vision tower, the patch-bytes hash and the grids are
// folded into the seed (a different image never shares a page key).
static uint64_t seed_for(bool mrope, uint64_t img_hash,
                         const std::vector<std::array<int, 3>>& grids) {
  if (!mrope) return g_fp;
  uint64_t h = mix64(g_fp ^ 0x6d726f7065ULL);
  h = mix64(h ^ g_vis_id);
  h = mix64(h ^ img_hash);
  for (const auto& g : grids)
    for (int v : g) h = mix64(h ^ (uint32_t)v);
  return h;
}
// Seed of a live-state prefix: one without image tokens is text KV (see
// has_image_tok) and is keyed like a text request's, so it is shared.
static uint64_t seed_of(const GpuModel& m, const int* toks, size_t n) {
  if (!m.mrope_active_ || !has_image_tok(toks, n)) return g_fp;
  return seed_for(true, m.img_hash_, m.mrope_grids_);
}

// ---- geometry and file layouts ----------------------------------------------
struct Geo {
  int nqsa, ngdn, kvb, has_ik;
  size_t row_b, s_b, conv_b, ring_b, iraw_b;
};
static Geo geo(const GpuModel& m) {
  Geo G;
  G.nqsa = g_cfg.layers / 4;
  G.ngdn = g_cfg.layers - G.nqsa;
  G.kvb = m.qsa_kv_fp32 ? 4 : 2;
  G.has_ik = m.d_ik ? 1 : 0;
  G.row_b = (size_t)512 * G.kvb;
  G.s_b = (size_t)G.ngdn * 48 * 128 * 128 * 4;
  G.conv_b = (size_t)G.ngdn * 3 * 10240 * 4;
  G.ring_b = 9 * 10240 * 4;
  G.iraw_b = m.d_iraw ? (size_t)G.nqsa * 512 * 4 : 0;
  return G;
}
// one layer of one page: K rows, V rows, indexer key blocks
static size_t page_layer_b(int kvb, int has_ik) {
  return 2 * (size_t)KV_PAGE * 512 * kvb + (has_ik ? (size_t)KV_PAGE_BLOCKS * 512 : 0);
}
static const char MAG_C[8] = "GDKVC1", MAG_M[8] = "GDKVM1", MAG_K[8] = "GDKCK1";
struct ChHdr {  // c_<key>.kvc (trunk page) / m_<key>.kvm (MTP section)
  char magic[8];
  uint64_t key, parent, sum;  // sum: sum64 of the body
  int32_t nl, kvb, has_ik, look;  // look: MTP lookahead token (-1 trunk)
  int32_t toks[KV_PAGE];
};
struct CkHdr {  // k_<n>_<id>.kck
  char magic[8];
  uint64_t seed, base, id, sum;
  int32_t n, nc, nl, kvb, ringpos, mtp, mtp_pos, nik, has_ik, pad;
  uint64_t s_b, conv_b, ring_b, iraw_b, mR_b, miraw_b;
};
static_assert(sizeof(ChHdr) % 8 == 0 && sizeof(CkHdr) % 8 == 0, "header alignment");
static size_t ck_body_b(const CkHdr& h) {
  const size_t nt = (size_t)h.n - (size_t)h.nc * KV_PAGE;
  return (size_t)h.nc * 16 + nt * 4 + h.s_b + h.conv_b + h.ring_b + h.iraw_b + h.mR_b +
         h.miraw_b + (size_t)h.nl * (2 * nt * 512 * h.kvb + (size_t)h.nik * 512);
}
static bool ck_sane(const CkHdr& h) {
  const uint64_t big = 1ull << 36;
  return !memcmp(h.magic, MAG_K, 8) && h.n > 0 && h.n < (1 << 24) &&
         h.nc == (h.n - 1) / KV_PAGE && h.nl > 0 && h.nl <= 64 &&
         (h.kvb == 2 || h.kvb == 4) && h.nik >= 0 && h.nik <= 2 * KV_PAGE_BLOCKS &&
         h.s_b < big && h.conv_b < big && h.ring_b < big && h.iraw_b < big &&
         h.mR_b < big && h.miraw_b < big;
}
// Indexer key blocks past the full pages that a checkpoint carries. Clamped
// to the mapped pages (paged kv_runs aborts past them) and the capacity.
static int tail_ik(const GpuModel& m, int n, int nc) {
  if (!m.d_ik) return 0;
  const int hi = std::min({n / 4 + 2, KV_PAGE_BLOCKS * ((n + KV_PAGE - 1) / KV_PAGE),
                           m.index_blocks});
  return std::max(0, hi - KV_PAGE_BLOCKS * nc);
}

// Device slices (layer nqsa = the MTP layer, B0).
static char* kv_layer(GpuModel& m, int half, int l) {
  char* b = m.qsa_kv_fp32 ? (char*)(half ? m.d_vc : m.d_kc)
                          : (char*)(half ? m.d_vcb : m.d_kcb);
  return b + (size_t)l * m.kv_layer_rows * 512 * (m.qsa_kv_fp32 ? 4 : 2);
}
static char* ik_layer(GpuModel& m, int l) {
  return (char*)(m.d_ik + (size_t)l * m.ik_layer_blocks * 128);
}
// Copy logical rows [r0, r1) of a paged per-layer region to/from a
// row-contiguous host buffer (files hold logical order, layout-agnostic).
static bool xfer(GpuModel& m, bool h2d, char* dev, char* host, int r0, int r1,
                 int per_page, size_t row_b) {
  bool ok = true;
  m.kv_runs(r0, r1, per_page, [&](int lr, size_t pr, int n) {
    if (!ok) return;
    char* d = dev + pr * row_b;
    char* h = host + (size_t)(lr - r0) * row_b;
    ok = hipMemcpy(h2d ? (void*)d : (void*)h, h2d ? (void*)h : (void*)d,
                   (size_t)n * row_b,
                   h2d ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost) == hipSuccess;
  });
  return ok;
}
static bool d2h(void* h, const void* d, size_t n) {
  return !n || hipMemcpy(h, d, n, hipMemcpyDeviceToHost) == hipSuccess;
}
static bool h2d(void* d, const void* h, size_t n) {
  return !n || hipMemcpy(d, h, n, hipMemcpyHostToDevice) == hipSuccess;
}

// ---- host buffers ------------------------------------------------------------
// Pooled (page images are all one size): a fresh 100+ MB malloc per save is
// mmap/munmap churn whose first-touch faults stalled D2H for seconds under
// memory pressure. NOTE: never pinned -- hipHostMalloc'd memory makes D2H
// collapse to ~7 MB/s on gfx1151.
struct HBuf {
  std::unique_ptr<char[]> p;
  size_t cap = 0, n = 0;
  char* data() { return p.get(); }
};
static std::mutex g_pool_mtx;
static std::vector<HBuf> g_pool;
static size_t g_pool_bytes = 0;
static const size_t g_pool_max = 512ull << 20;
static HBuf buf_get(size_t n) {
  {
    std::lock_guard<std::mutex> lk(g_pool_mtx);
    size_t best = g_pool.size();
    for (size_t i = 0; i < g_pool.size(); i++)
      if (g_pool[i].cap >= n && (best == g_pool.size() || g_pool[i].cap < g_pool[best].cap))
        best = i;
    if (best < g_pool.size()) {
      HBuf b = std::move(g_pool[best]);
      g_pool.erase(g_pool.begin() + (long)best);
      g_pool_bytes -= b.cap;
      b.n = n;
      return b;
    }
  }
  HBuf b;
  b.p.reset(new (std::nothrow) char[n ? n : 1]);
  b.cap = b.p ? n : 0;
  b.n = b.p ? n : 0;
  return b;
}
static void buf_put(HBuf&& b) {
  if (!b.p) return;
  std::lock_guard<std::mutex> lk(g_pool_mtx);
  if (g_pool_bytes + b.cap > g_pool_max) return;  // freed on scope exit
  const size_t cap = b.cap;
  try {
    g_pool.push_back(std::move(b));
    g_pool_bytes += cap;
  } catch (const std::bad_alloc&) {
    // Pooling is optional; the caller still owns the buffer on failure.
  }
}

// ---- files -------------------------------------------------------------------
static std::string g_dir;
static uint64_t g_cap = 0, g_qcap = 0;
static bool g_on = false;
static std::string ch_name(uint64_t k) {
  char b[32];
  snprintf(b, sizeof b, "c_%016llx.kvc", (unsigned long long)k);
  return b;
}
static std::string mt_name(uint64_t k) {
  char b[32];
  snprintf(b, sizeof b, "m_%016llx.kvm", (unsigned long long)k);
  return b;
}
static std::string ck_name(int n, uint64_t id) {
  char b[48];
  snprintf(b, sizeof b, "k_%d_%016llx.kck", n, (unsigned long long)id);
  return b;
}
static std::string path_of(const std::string& name) { return g_dir + "/" + name; }
static int64_t now_t() {
  return (int64_t)std::filesystem::file_time_type::clock::now().time_since_epoch().count();
}
// Log lines produced while g_mtx is held are buffered per thread and printed
// by flush_log() after the lock is released: a stderr write can block (a
// paused Windows console behind the launcher's pipe), and blocking while
// holding g_mtx froze the GPU thread at its next match/enqueue/Turn.
static thread_local std::string tl_log;
__attribute__((format(printf, 1, 2))) static void logf_locked(const char* fmt, ...) {
  char b[512];
  va_list ap;
  va_start(ap, fmt);
  const int k = vsnprintf(b, sizeof b, fmt, ap);
  va_end(ap);
  if (k > 0) {
    try { tl_log.append(b, std::min((size_t)k, sizeof b - 1)); }
    catch (const std::bad_alloc&) {}  // Logging cannot interrupt an index update.
  }
}
static void flush_log() {  // call with g_mtx NOT held
  if (tl_log.empty()) return;
  fputs(tl_log.c_str(), stderr);
  tl_log.clear();
}
static void rm_file(const std::string& name) noexcept {
  try {
    std::error_code ec;
    std::filesystem::remove(path_of(name), ec);
    if (ec) logf_locked("kvsnap: cannot delete %s (error %d)\n", name.c_str(), ec.value());
  } catch (const std::exception&) {
    // Startup indexing can collect the unreferenced file later.
  }
}
static bool wr_all(int fd, const char* p, size_t n) {
  while (n) {
    ssize_t w = os_write(fd, p, std::min(n, (size_t)1 << 30));
    if (w <= 0) return false;
    p += w;
    n -= (size_t)w;
  }
  return true;
}
static bool rd_all(int fd, char* p, size_t n) {
  while (n) {
    ssize_t r = os_read(fd, p, std::min(n, (size_t)1 << 30));
    if (r <= 0) return false;
    p += r;
    n -= (size_t)r;
  }
  return true;
}
// tmp_<name>, fdatasync, rename: a crash never publishes a torn file.
static bool write_file(const std::string& name, const char* p, size_t n) {
  const std::string tmp = path_of("tmp_" + name);
  const std::filesystem::path temporary(tmp), destination(path_of(name));
  int fd = os_open_wr(tmp.c_str());
  if (fd < 0) return false;
  struct TempFile {
    const std::filesystem::path& path;
    bool published = false;
    ~TempFile() {
      if (!published) {
        try { std::error_code ec; std::filesystem::remove(path, ec); }
        catch (const std::exception&) {}
      }
    }
  } cleanup{temporary};
  bool ok = wr_all(fd, p, n) && os_sync(fd) == 0;
  if (ok) os_drop_cache(fd);  // clean now: don't let the page cache keep it
  if (os_close(fd)) ok = false;
  std::error_code ec;
  if (ok) {
    std::filesystem::rename(temporary, destination, ec);
    ok = !ec;
  }
  cleanup.published = ok;
  return ok;
}
// Whole file into a pooled buffer; `want` = exact expected size (0 = any,
// bounded by `max`).
static bool read_file(const std::string& path, HBuf& b, size_t want, size_t max = 0) {
  int fd = os_open_rd(path.c_str());
  if (fd < 0) return false;
  const int64_t fsz = os_fsize(fd);
  bool ok = fsz > 0 && (want ? (uint64_t)fsz == want : (uint64_t)fsz <= max);
  if (ok) {
    b = buf_get((size_t)fsz);
    ok = b.p && rd_all(fd, b.data(), (size_t)fsz);
  }
  os_drop_cache(fd);
  os_close(fd);
  return ok;
}
static bool read_prefix(const std::string& path, void* dst, size_t n, uint64_t* fsz) {
  int fd = os_open_rd(path.c_str());
  if (fd < 0) return false;
  const int64_t s = os_fsize(fd);
  const bool ok = s >= (int64_t)n && rd_all(fd, (char*)dst, n);
  os_close(fd);
  *fsz = (uint64_t)std::max<int64_t>(s, 0);
  return ok;
}

// ---- in-memory index ---------------------------------------------------------
// Pages and MTP sections are shared by every checkpoint whose prefix covers
// them (refcounted); checkpoints are the LRU unit. All under g_mtx.
enum { ST_PEND, ST_PUB, ST_FAIL };
struct Blk {
  uint64_t bytes = 0;
  int refs = 0;
  int st = ST_PEND;
};
struct CkEnt {
  std::string name;
  uint64_t seed = 0, base = 0, id = 0, bytes = 0;
  int n = 0, nc = 0, nl = 0;
  bool mtp = false, pub = false;
  std::vector<uint64_t> chunks, mtps;  // mtps[i] == 0: not referenced
  std::vector<int> tail;               // tokens [256*nc, n)
  int64_t t = 0;                       // LRU time (file_time clock)
  int busy = 0;                        // restores in progress: not evictable
};
static std::mutex g_mtx;
static std::condition_variable g_cv;
static std::unordered_map<uint64_t, Blk> g_ch, g_mt;
static std::vector<std::shared_ptr<CkEnt>> g_ck;
static uint64_t g_total = 0;  // bytes of published files

static void unref_locked(std::unordered_map<uint64_t, Blk>& mp, uint64_t key, bool mtp) {
  auto it = mp.find(key);
  if (it == mp.end() || --it->second.refs > 0) return;
  if (it->second.st == ST_PEND) return;  // the writer deletes it on publish
  if (it->second.st == ST_PUB) {
    try { rm_file(mtp ? mt_name(key) : ch_name(key)); }
    catch (const std::bad_alloc&) {}  // Name allocation may fail; retire the index anyway.
    g_total -= it->second.bytes;
  }
  mp.erase(it);
}
static void drop_ck_locked(std::shared_ptr<CkEnt> e, bool del_file) {
  auto it = std::find(g_ck.begin(), g_ck.end(), e);
  if (it == g_ck.end()) return;
  g_ck.erase(it);
  if (e->pub) {
    g_total -= e->bytes;
    if (del_file) rm_file(e->name);
  }
  for (uint64_t k : e->chunks) unref_locked(g_ch, k, false);
  for (uint64_t k : e->mtps)
    if (k) unref_locked(g_mt, k, true);
}
static void evict_locked(const CkEnt* keep) {
  while (g_total > g_cap) {
    std::shared_ptr<CkEnt> v;
    for (auto& e : g_ck)
      if (e->pub && !e->busy && e.get() != keep && (!v || e->t < v->t)) v = e;
    if (!v) break;
    logf_locked("kvsnap: evicted %s (LRU, cap %.1f GB)\n", v->name.c_str(),
                g_cap / 1073741824.0);
    drop_ck_locked(v, true);
  }
}
static void touch_locked(const std::shared_ptr<CkEnt>& e) {
  e->t = now_t();
  std::error_code ec;  // the file mtime carries the LRU order across restarts
  try {
    std::filesystem::last_write_time(path_of(e->name),
                                    std::filesystem::file_time_type::clock::now(), ec);
  } catch (const std::exception&) {}  // In-memory LRU time is sufficient.
}

// ---- background writer -------------------------------------------------------
// One detached thread writes captured images in FIFO order: a commit enqueues
// its pages, then its MTP sections, then its checkpoints, so a checkpoint is
// published only after the pages it names (checked again before writing).
struct Item {
  int kind = 0;  // 0 trunk page, 1 MTP section, 2 checkpoint
  uint64_t key = 0;
  HBuf buf;
  std::shared_ptr<CkEnt> ck;
  double cap_s = 0;
  int new_ch = 0, new_mt = 0;
  uint64_t new_b = 0;
};
static std::deque<Item> g_q;
static uint64_t g_q_bytes = 0;  // queued + being written
static bool g_wbusy = false;

static void writer() {
  for (;;) {
    Item it;
    {
      std::unique_lock<std::mutex> lk(g_mtx);
      g_cv.wait(lk, [] { return !g_q.empty(); });
      it = std::move(g_q.front());
      g_q.pop_front();
      g_wbusy = true;
    }
    const size_t len = it.buf.n;
    char* p = it.buf.data();
    std::string name;
    bool go = true;
    const auto w0 = std::chrono::steady_clock::now();
    bool ok = false;
    try {
      if (it.kind == 2) {
        std::lock_guard<std::mutex> lk(g_mtx);
        for (uint64_t k : it.ck->chunks) {
          auto f = g_ch.find(k);
          if (f == g_ch.end() || f->second.st != ST_PUB) go = false;
        }
        name = it.ck->name;
      } else {
        name = it.kind ? mt_name(it.key) : ch_name(it.key);
      }
      const size_t hb = it.kind == 2 ? sizeof(CkHdr) : sizeof(ChHdr);
      const uint64_t sum = sum64(p + hb, len - hb);
      memcpy(p + (it.kind == 2 ? offsetof(CkHdr, sum) : offsetof(ChHdr, sum)), &sum, 8);
      ok = go && write_file(name, p, len);
    } catch (const std::exception& e) {
      fprintf(stderr, "kvsnap: writer I/O failed: %s\n", e.what());
    }
    const double ws =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    {
      std::lock_guard<std::mutex> lk(g_mtx);
      g_q_bytes -= len;
      if (it.kind < 2) {
        auto& mp = it.kind ? g_mt : g_ch;
        auto f = mp.find(it.key);
        if (f == mp.end() || f->second.refs == 0) {
          if (ok) rm_file(name);  // every referencing checkpoint is gone
          if (f != mp.end()) mp.erase(f);
        } else if (ok) {
          f->second.st = ST_PUB;
          f->second.bytes = len;
          g_total += len;
        } else {
          f->second.st = ST_FAIL;  // erased with its last reference
          logf_locked("kvsnap: write of %s failed (non-fatal)\n", name.c_str());
        }
      } else {
        const auto& e = it.ck;
        if (!ok) {
          logf_locked("kvsnap: save of %d tokens failed (%s, non-fatal)\n", e->n,
                      go ? "write error" : "a page write failed");
          drop_ck_locked(e, false);
        } else {
          // same state saved before without MTP state: this file replaced it
          for (auto& o : g_ck)
            if (o != e && o->pub && o->name == e->name) {
              drop_ck_locked(o, false);
              break;
            }
          e->pub = true;
          e->bytes = len;
          e->t = now_t();
          g_total += len;
          logf_locked("%s kvsnap: saved %d tokens -> %s (ckpt %.1f MB + %d new pages%s "
                      "%.1f MB; capture %.2fs, write %.2fs%s; total %.2f GB)\n",
                      log_ts(), e->n, e->name.c_str(), len / 1048576.0, it.new_ch,
                      it.new_mt ? " + mtp" : "", it.new_b / 1048576.0, it.cap_s, ws,
                      e->mtp ? ", mtp" : "", g_total / 1073741824.0);
          evict_locked(e.get());
        }
      }
      g_wbusy = false;
    }
    g_cv.notify_all();
    flush_log();  // g_mtx released: a blocked stderr no longer stalls the GPU thread
    buf_put(std::move(it.buf));
  }
}
static void enqueue(Item&& it) {
  std::unique_lock<std::mutex> lk(g_mtx);
  // bounded: the GPU thread waits for the disk rather than hoard host memory
  g_cv.wait(lk, [&] { return g_q_bytes == 0 || g_q_bytes + it.buf.n <= g_qcap; });
  const size_t len = it.buf.n;
  try {
    g_q.push_back(std::move(it));
  } catch (const std::bad_alloc&) {
    if (it.kind == 2) {
      drop_ck_locked(it.ck, false);
    } else {
      auto& blocks = it.kind ? g_mt : g_ch;
      auto block = blocks.find(it.key);
      if (block != blocks.end()) {
        if (block->second.refs) block->second.st = ST_FAIL;
        else blocks.erase(block);
      }
    }
    return;
  }
  g_q_bytes += len;
  lk.unlock();
  g_cv.notify_all();
}

// Requests in flight: a turn commits after its reply went out, so KVSYNC
// also waits for those (gen_one holds a Turn for its whole run).
static int g_turns = 0;
struct Turn {
  Turn() {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_turns++;
  }
  ~Turn() {
    {
      std::lock_guard<std::mutex> lk(g_mtx);
      g_turns--;
    }
    g_cv.notify_all();
  }
};

// KVSYNC: wait for in-flight turns and the writer to drain;
// "K <ckpts> <pages> <mtp> <bytes>".
static std::string sync_line() {
  std::unique_lock<std::mutex> lk(g_mtx);
  g_cv.wait(lk, [] { return g_q.empty() && !g_wbusy && !g_turns; });
  size_t nck = 0;
  for (auto& e : g_ck) nck += e->pub;
  char b[128];
  snprintf(b, sizeof b, "K %zu %zu %zu %llu\n", nck, g_ch.size(), g_mt.size(),
           (unsigned long long)g_total);
  return b;
}

// ---- save --------------------------------------------------------------------
// A checkpoint captured at a cut or at the end of a turn; its trunk pages are
// captured by commit(), once, and only those not already on disk.
struct Pending {
  std::shared_ptr<CkEnt> ck;
  HBuf buf;  // checkpoint file image (the writer fills in the checksum)
  double cap_s = 0;
};

// GPU-owner thread. `toks` must be exactly the live state (m.pos). `mtp`: the
// MTP layer is in lockstep (mtp_pos == pos-1, rows [0, pos-1) ingested); the
// checkpoint then carries d_R/d_miraw/mtp_pos and names MTP sections.
static void capture(GpuModel& m, const std::vector<int>& toks, bool mtp,
                    std::vector<Pending>& out) {
  if (!g_on) return;
  const int n = (int)toks.size();
  if (n <= 0 || n != m.pos) {
    fprintf(stderr, "kvsnap: save skipped: %d tokens but live pos %d\n", n, m.pos);
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const Geo G = geo(m);
  mtp = mtp && m.kv_nl > G.nqsa && m.mtp_pos == m.pos - 1;
  const int nc = (n - 1) / KV_PAGE, nt = n - nc * KV_PAGE;
  auto e = std::make_shared<CkEnt>();
  e->seed = seed_of(m, toks.data(), (size_t)n);
  std::vector<uint64_t> ch = chain(e->seed, toks.data(), nc);
  e->base = ch[(size_t)nc];
  e->id = ck_id(e->seed, toks.data(), (size_t)n);
  e->n = n;
  e->nc = nc;
  e->nl = mtp ? G.nqsa + 1 : G.nqsa;
  e->mtp = mtp;
  e->chunks.assign(ch.begin() + 1, ch.end());
  e->mtps.assign((size_t)nc, 0);
  if (mtp)
    for (int i = 0; i < nc; i++)
      e->mtps[(size_t)i] = mtp_key(ch[(size_t)i + 1], toks[(size_t)(i + 1) * KV_PAGE]);
  e->tail.assign(toks.begin() + (size_t)nc * KV_PAGE, toks.end());
  e->name = ck_name(n, e->id);
  CkHdr h{};
  memcpy(h.magic, MAG_K, 8);
  h.seed = e->seed;
  h.base = e->base;
  h.id = e->id;
  h.n = n;
  h.nc = nc;
  h.nl = e->nl;
  h.kvb = G.kvb;
  h.ringpos = m.ple_ringpos;
  h.mtp = mtp;
  h.mtp_pos = mtp ? m.mtp_pos : 0;
  h.nik = tail_ik(m, n, nc);
  h.has_ik = G.has_ik;
  h.s_b = G.s_b;
  h.conv_b = G.conv_b;
  h.ring_b = G.ring_b;
  h.iraw_b = G.iraw_b;
  h.mR_b = mtp ? (uint64_t)g_cfg.branches * g_cfg.d * 4 : 0;
  h.miraw_b = mtp && m.d_miraw ? 4 * 128 * 4 : 0;
  const size_t len = sizeof h + ck_body_b(h);
  HBuf b = buf_get(len);
  if (!b.p) return;
  char* p = b.data();
  memcpy(p, &h, sizeof h);
  p += sizeof h;
  memcpy(p, e->chunks.data(), (size_t)nc * 8);
  p += (size_t)nc * 8;
  memcpy(p, e->mtps.data(), (size_t)nc * 8);
  p += (size_t)nc * 8;
  memcpy(p, e->tail.data(), (size_t)nt * 4);
  p += (size_t)nt * 4;
  CK(hipStreamSynchronize(g_str));
  bool ok = true;
  auto blob = [&](const void* d, size_t sz) {
    if (ok) ok = d2h(p, d, sz);
    p += sz;
  };
  blob(m.d_S, h.s_b);
  blob(m.d_convst, h.conv_b);
  blob(m.d_ring, h.ring_b);
  blob(m.d_iraw, h.iraw_b);
  blob(m.d_R, h.mR_b);
  blob(m.d_miraw, h.miraw_b);
  const int r0 = nc * KV_PAGE, b0 = nc * KV_PAGE_BLOCKS;
  for (int l = 0; l < h.nl && ok; l++) {
    ok = xfer(m, false, kv_layer(m, 0, l), p, r0, n, KV_PAGE, G.row_b) &&
         xfer(m, false, kv_layer(m, 1, l), p + (size_t)nt * G.row_b, r0, n, KV_PAGE,
              G.row_b) &&
         xfer(m, false, G.has_ik ? ik_layer(m, l) : nullptr,
              p + 2 * (size_t)nt * G.row_b, b0, b0 + h.nik, KV_PAGE_BLOCKS, 512);
    p += 2 * (size_t)nt * G.row_b + (size_t)h.nik * 512;
  }
  if (!ok) {
    fprintf(stderr, "kvsnap: capture of %d tokens failed (non-fatal)\n", n);
    return;
  }
  Pending pd;
  pd.ck = std::move(e);
  pd.buf = std::move(b);
  pd.cap_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out.push_back(std::move(pd));
}

// One page's (or MTP section's) file image, read from the live sequence.
static bool page_image(GpuModel& m, const Geo& G, bool mtp, int i, uint64_t key,
                       uint64_t parent, int look, const int* toks, HBuf& b) {
  const int l0 = mtp ? G.nqsa : 0, nl = mtp ? 1 : G.nqsa;
  const size_t lb = page_layer_b(G.kvb, G.has_ik);
  b = buf_get(sizeof(ChHdr) + (size_t)nl * lb);
  if (!b.p) return false;
  ChHdr h{};
  memcpy(h.magic, mtp ? MAG_M : MAG_C, 8);
  h.key = key;
  h.parent = parent;
  h.nl = nl;
  h.kvb = G.kvb;
  h.has_ik = G.has_ik;
  h.look = look;
  memcpy(h.toks, toks, sizeof h.toks);
  memcpy(b.data(), &h, sizeof h);
  char* p = b.data() + sizeof h;
  const int r0 = i * KV_PAGE, k0 = i * KV_PAGE_BLOCKS;
  bool ok = true;
  for (int l = l0; l < l0 + nl && ok; l++, p += lb)
    ok = xfer(m, false, kv_layer(m, 0, l), p, r0, r0 + KV_PAGE, KV_PAGE, G.row_b) &&
         xfer(m, false, kv_layer(m, 1, l), p + (size_t)KV_PAGE * G.row_b, r0,
              r0 + KV_PAGE, KV_PAGE, G.row_b) &&
         (!G.has_ik || xfer(m, false, ik_layer(m, l), p + 2 * (size_t)KV_PAGE * G.row_b,
                            k0, k0 + KV_PAGE_BLOCKS, KV_PAGE_BLOCKS, 512));
  return ok;
}

// End of turn (GPU-owner thread, `hist` == the live state): register the
// pending checkpoints, capture the pages/MTP sections none of the cached
// files hold yet, and hand everything to the writer. Every pending state is
// a prefix of `hist` (cut states of this prompt), so the live KV still holds
// their pages: KV rows and MTP rows below each checkpoint are append-only.
// All of `pend` shares `seed` (commit() groups them).
static void commit_seed(GpuModel& m, const std::vector<int>& hist,
                        std::vector<Pending>& pend, uint64_t seed) {
  if (!g_on || pend.empty() || (int)hist.size() != m.pos) {
    pend.clear();
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const Geo G = geo(m);
  std::sort(pend.begin(), pend.end(),
            [](const Pending& a, const Pending& b) { return a.ck->n < b.ck->n; });
  const int np = (int)((hist.size() - 1) / KV_PAGE);
  const std::vector<uint64_t> ch = chain(seed, hist.data(), np);
  std::vector<char> need_ch((size_t)np, 0), need_mt((size_t)np, 0);
  std::vector<int> owner_ch((size_t)np, -1), owner_mt((size_t)np, -1);
  std::vector<size_t> keep;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (size_t pi = 0; pi < pend.size(); pi++) {
      auto& e = pend[pi].ck;
      if (e->seed != seed || e->nc > np || ch[(size_t)e->nc] != e->base ||
          !std::equal(e->tail.begin(), e->tail.end(),
                      hist.begin() + (size_t)e->nc * KV_PAGE))
        continue;  // not a prefix of the final state (should not happen)
      std::shared_ptr<CkEnt> old;
      for (auto& o : g_ck)
        if (o->name == e->name) old = o;
      if (old && (old->mtp || !e->mtp)) {  // already cached (or queued)
        if (old->pub) touch_locked(old);
        continue;
      }
      bool bad = false;  // a failed page write whose references linger
      for (uint64_t k : e->chunks) {
        auto f = g_ch.find(k);
        if (f != g_ch.end() && f->second.st == ST_FAIL) bad = true;
      }
      if (bad) continue;
      for (int i = 0; i < e->nc; i++) {
        auto r = g_ch.try_emplace(e->chunks[(size_t)i]);
        r.first->second.refs++;
        if (r.second) need_ch[(size_t)i] = 1, owner_ch[(size_t)i] = (int)pi;
      }
      for (int i = 0; i < e->nc; i++) {
        uint64_t& k = e->mtps[(size_t)i];
        if (!k) continue;
        auto f = g_mt.find(k);
        if (f != g_mt.end() && f->second.st == ST_FAIL) {
          k = 0;  // restores then find the section missing: no MTP state
          continue;
        }
        auto r = g_mt.try_emplace(k);
        r.first->second.refs++;
        if (r.second) need_mt[(size_t)i] = 1, owner_mt[(size_t)i] = (int)pi;
      }
      g_ck.push_back(e);  // pending (pub = false): dedupes the next commit
      keep.push_back(pi);
    }
  }
  std::vector<int> nch(pend.size(), 0), nmt(pend.size(), 0);
  std::vector<uint64_t> nb(pend.size(), 0);
  auto fail_blk = [&](std::unordered_map<uint64_t, Blk>& mp, uint64_t k) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto f = mp.find(k);
    if (f != mp.end()) f->second.st = ST_FAIL;
  };
  CK(hipStreamSynchronize(g_str));
  for (int pass = 0; pass < 2; pass++)
    for (int i = 0; i < np; i++) {
      if (!(pass ? need_mt : need_ch)[(size_t)i]) continue;
      const int o = (pass ? owner_mt : owner_ch)[(size_t)i];
      Item it;
      it.kind = pass;
      it.key = pass ? pend[(size_t)o].ck->mtps[(size_t)i] : ch[(size_t)i + 1];
      const uint64_t parent = pass ? ch[(size_t)i + 1] : ch[(size_t)i];
      const int look = pass ? hist[(size_t)(i + 1) * KV_PAGE] : -1;
      if (!page_image(m, G, pass == 1, i, it.key, parent, look,
                      hist.data() + (size_t)i * KV_PAGE, it.buf)) {
        fprintf(stderr, "kvsnap: capture of page %d failed (non-fatal)\n", i);
        fail_blk(pass ? g_mt : g_ch, it.key);
        continue;
      }
      (pass ? nmt : nch)[(size_t)o]++;
      nb[(size_t)o] += it.buf.n;
      enqueue(std::move(it));
    }
  const double pages_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  for (size_t k = 0; k < keep.size(); k++) {
    Pending& pd = pend[keep[k]];
    Item it;
    it.kind = 2;
    it.ck = pd.ck;
    it.buf = std::move(pd.buf);
    it.cap_s = pd.cap_s + (k + 1 == keep.size() ? pages_s : 0.0);
    // log the new pages with the checkpoint that first needed them
    it.new_ch = nch[keep[k]];
    it.new_mt = nmt[keep[k]];
    it.new_b = nb[keep[k]];
    enqueue(std::move(it));
  }
  for (auto& pd : pend) buf_put(std::move(pd.buf));  // deduped images
  pend.clear();
}

// A vision request's state before its first image is keyed as text
// (seed_of), later states with its image seed: one pass per seed, since the
// page keys chain from the seed (pages below the first image may then be
// stored under both).
static void commit(GpuModel& m, const std::vector<int>& hist, std::vector<Pending>& pend) {
  std::vector<Pending> img;
  for (size_t i = 0; i < pend.size();) {
    if (pend[i].ck->seed != g_fp) {
      img.push_back(std::move(pend[i]));
      pend.erase(pend.begin() + (std::ptrdiff_t)i);
    } else {
      i++;
    }
  }
  commit_seed(m, hist, pend, g_fp);
  commit_seed(m, hist, img, seed_for(m.mrope_active_, m.img_hash_, m.mrope_grids_));
}

// ---- restore -----------------------------------------------------------------
// Longest published checkpoint whose tokens are a strict prefix of `prompt`
// (strictly shorter: a full-length match has no logits to resume from).
// `seed2` (optional): a second seed to search, e.g. g_fp for the text
// prefix of a vision prompt. The returned entry is marked busy until
// restore() releases it.
static std::shared_ptr<CkEnt> match(const std::vector<int>& prompt, uint64_t seed,
                                    uint64_t seed2 = 0) {
  if (!g_on || prompt.size() < 2) return nullptr;
  if (seed2 == seed) seed2 = 0;
  const int np = (int)((prompt.size() - 1) / KV_PAGE);
  const std::vector<uint64_t> ch = chain(seed, prompt.data(), np);
  const std::vector<uint64_t> ch2 =
      seed2 ? chain(seed2, prompt.data(), np) : std::vector<uint64_t>();
  std::lock_guard<std::mutex> lk(g_mtx);
  std::shared_ptr<CkEnt> best;
  for (auto& e : g_ck) {
    if (!e->pub || (e->seed != seed && (!seed2 || e->seed != seed2))) continue;
    const std::vector<uint64_t>& c = e->seed == seed ? ch : ch2;
    if ((size_t)e->n >= prompt.size() ||
        (best && e->n <= best->n) || e->nc > np || c[(size_t)e->nc] != e->base ||
        !std::equal(e->tail.begin(), e->tail.end(),
                    prompt.begin() + (size_t)e->nc * KV_PAGE))
      continue;
    best = e;
  }
  if (best) best->busy++;
  return best;
}

struct Rd {
  HBuf b;
  bool ok = false;
};
// Read + verify one page / MTP section file (runs on a prefetch thread).
static Rd read_page(const std::string& name, bool mtp, uint64_t key, uint64_t parent,
                    int nl, int kvb, int has_ik, const int* toks, int look) {
  Rd r;
  const size_t len = sizeof(ChHdr) + (size_t)nl * page_layer_b(kvb, has_ik);
  if (!read_file(path_of(name), r.b, len)) return r;
  ChHdr h;
  memcpy(&h, r.b.data(), sizeof h);
  r.ok = !memcmp(h.magic, mtp ? MAG_M : MAG_C, 8) && h.key == key && h.parent == parent &&
         h.nl == nl && h.kvb == kvb && h.has_ik == has_ik && h.look == look &&
         !memcmp(h.toks, toks, sizeof h.toks) &&
         h.sum == sum64(r.b.data() + sizeof h, len - sizeof h);
  return r;
}

enum { RS_OK, RS_CKPT, RS_PAGE, RS_OTHER };
// Pages stream in on a prefetch thread (read + checksum) while the previous
// one is copied to the device. *bad_page: the trunk page that failed.
static int restore_body(GpuModel& m, const CkEnt& e, const std::vector<int>& prompt,
                        bool* mtp_out, uint64_t* bad_page, int* npages) {
  const Geo G = geo(m);
  HBuf cb;
  if (!read_file(path_of(e.name), cb, 0, (size_t)1 << 40)) return RS_CKPT;
  struct Ret {  // pooled buffer back on every exit
    HBuf& b;
    ~Ret() { buf_put(std::move(b)); }
  } ret{cb};
  CkHdr h;
  if (cb.n < sizeof h) return RS_CKPT;
  memcpy(&h, cb.data(), sizeof h);
  if (!ck_sane(h) || cb.n != sizeof h + ck_body_b(h) || h.id != e.id || h.n != e.n ||
      h.seed != e.seed || h.base != e.base ||
      h.sum != sum64(cb.data() + sizeof h, cb.n - sizeof h))
    return RS_CKPT;
  const int n = h.n, nc = h.nc, nt = n - nc * KV_PAGE;
  if (n > m.maxctx || h.kvb != G.kvb || h.has_ik != G.has_ik || h.s_b != G.s_b ||
      h.conv_b != G.conv_b || h.ring_b != G.ring_b || h.iraw_b != G.iraw_b ||
      h.nl < G.nqsa || h.nl > G.nqsa + 1 || (h.nl > G.nqsa && !h.mtp))
    return RS_OTHER;
  const char* p = cb.data() + sizeof h;
  std::vector<uint64_t> chunks((size_t)nc), mtps((size_t)nc);
  memcpy(chunks.data(), p, (size_t)nc * 8);
  memcpy(mtps.data(), p + (size_t)nc * 8, (size_t)nc * 8);
  p += (size_t)nc * 16;
  if (memcmp(p, prompt.data() + (size_t)nc * KV_PAGE, (size_t)nt * 4)) return RS_CKPT;
  p += (size_t)nt * 4;
  bool want_mtp = h.mtp && h.nl == G.nqsa + 1 && m.kv_nl > G.nqsa &&
                  h.mtp_pos == n - 1 &&
                  h.mR_b == (uint64_t)g_cfg.branches * g_cfg.d * 4 &&
                  h.miraw_b == (m.d_miraw ? 4 * 128 * 4u : 0u);
  if (want_mtp) {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (uint64_t k : mtps) {
      auto f = g_mt.find(k);
      if (!k || f == g_mt.end() || f->second.st != ST_PUB) want_mtp = false;
    }
  }
  // the restored state replaces the live sequence: map fresh rows [0, n)
  m.kv_trim(0);
  m.kv_reserve(n);
  const std::vector<uint64_t> ch = chain(e.seed, prompt.data(), nc);
  const int njobs = nc + (want_mtp ? nc : 0);
  auto job = [&](int j) {
    const bool mt = j >= nc;
    const int i = mt ? j - nc : j;
    const int* toks = prompt.data() + (size_t)i * KV_PAGE;
    return std::async(std::launch::async, read_page,
                      mt ? mt_name(mtps[(size_t)i]) : ch_name(chunks[(size_t)i]), mt,
                      mt ? mtps[(size_t)i] : chunks[(size_t)i],
                      mt ? chunks[(size_t)i] : ch[(size_t)i], mt ? 1 : G.nqsa, G.kvb,
                      G.has_ik, toks, mt ? prompt[(size_t)(i + 1) * KV_PAGE] : -1);
  };
  std::future<Rd> fut;
  if (njobs) fut = job(0);
  const size_t lb = page_layer_b(G.kvb, G.has_ik);
  for (int j = 0; j < njobs; j++) {
    Rd r = fut.get();
    if (j + 1 < njobs) fut = job(j + 1);
    const bool mt = j >= nc;
    const int i = mt ? j - nc : j;
    if (!mt && chunks[(size_t)i] != ch[(size_t)i + 1]) r.ok = false;
    if (!r.ok) {
      buf_put(std::move(r.b));
      if (fut.valid()) fut.wait();
      if (!mt) {
        *bad_page = chunks[(size_t)i];
        return RS_PAGE;
      }
      want_mtp = false;  // the trunk is complete; only speculation is lost
      break;
    }
    char* q = r.b.data() + sizeof(ChHdr);
    const int l0 = mt ? G.nqsa : 0, nl = mt ? 1 : G.nqsa;
    const int r0 = i * KV_PAGE, k0 = i * KV_PAGE_BLOCKS;
    bool ok = true;
    for (int l = l0; l < l0 + nl && ok; l++, q += lb)
      ok = xfer(m, true, kv_layer(m, 0, l), q, r0, r0 + KV_PAGE, KV_PAGE, G.row_b) &&
           xfer(m, true, kv_layer(m, 1, l), q + (size_t)KV_PAGE * G.row_b, r0,
                r0 + KV_PAGE, KV_PAGE, G.row_b) &&
           (!G.has_ik || xfer(m, true, ik_layer(m, l), q + 2 * (size_t)KV_PAGE * G.row_b,
                              k0, k0 + KV_PAGE_BLOCKS, KV_PAGE_BLOCKS, 512));
    buf_put(std::move(r.b));
    if (!ok) {
      if (fut.valid()) fut.wait();
      return RS_OTHER;
    }
  }
  *npages = nc;
  // checkpoint: GDN/PLE/indexer state, then the partial page of every layer
  char* src = (char*)p;
  bool ok = true;
  auto blob = [&](void* d, size_t sz, bool use) {
    if (ok && use) ok = h2d(d, src, sz);
    src += sz;
  };
  blob(m.d_S, h.s_b, true);
  blob(m.d_convst, h.conv_b, true);
  blob(m.d_ring, h.ring_b, true);
  blob(m.d_iraw, h.iraw_b, true);
  blob(m.d_R, h.mR_b, want_mtp);
  blob(m.d_miraw, h.miraw_b, want_mtp);
  const int r0 = nc * KV_PAGE, k0 = nc * KV_PAGE_BLOCKS;
  const int nik = std::min(
      h.nik, std::max(0, std::min(KV_PAGE_BLOCKS * ((n + KV_PAGE - 1) / KV_PAGE),
                                  m.index_blocks) - k0));
  const int nl = want_mtp ? h.nl : G.nqsa;
  for (int l = 0; l < nl && ok; l++) {
    ok = xfer(m, true, kv_layer(m, 0, l), src, r0, n, KV_PAGE, G.row_b) &&
         xfer(m, true, kv_layer(m, 1, l), src + (size_t)nt * G.row_b, r0, n, KV_PAGE,
              G.row_b) &&
         (!G.has_ik || xfer(m, true, ik_layer(m, l), src + 2 * (size_t)nt * G.row_b, k0,
                            k0 + nik, KV_PAGE_BLOCKS, 512));
    src += 2 * (size_t)nt * G.row_b + (size_t)h.nik * 512;
  }
  if (!ok) return RS_OTHER;
  if (want_mtp) {
    m.mtp_pos = h.mtp_pos;
    CK(hipMemcpy(m.d_mpos, &m.mtp_pos, 4, hipMemcpyHostToDevice));
  }
  // GDEC_QSA_WMMA_BTV: the transposed prefill V cache is derived state (not
  // saved); rebuild it for [0, n) from the restored row-major V, or sparse
  // prefill after the restore would read stale V for the prefix. Paged:
  // per physically contiguous run; a page holds whole 4-token blocks, so
  // physical row block pr/4 is exactly the physical vct block of that run.
  if (m.qsa_wmma_btv) {
    for (int qi = 0; qi < G.nqsa; qi++)
      m.kv_runs(0, n, KV_PAGE, [&](int, size_t prz, int cnt) {
        const int pr = (int)prz;
        const unsigned grid =
            (unsigned)((((size_t)(pr + cnt + 3) / 4 - (size_t)pr / 4) * 512 + 255) / 256);
        k_bf16_rows_to_bt<<<grid, 256, 0, g_str>>>(
            m.d_vcb + (size_t)qi * m.kv_layer_rows * 512, m.vct_layer(qi), pr, pr + cnt);
      });
    CK(hipGetLastError());
    CK(hipStreamSynchronize(g_str));
  }
  // C1 f16 twins: derived state (not saved); rebuild the complete blocks
  // [0, n/4) from the restored fp32 indexer keys, or f16 scoring in a later
  // prefill would read stale twins for the prefix. The straddling block is
  // re-pooled from the raw ring by the continuation prefill.
  if (m.d_ikh && G.has_ik && n / 4 > 0) {
    const int nb = n / 4;
    for (int qi = 0; qi < m.kv_nl; qi++)
      k_ik_twin_build<<<nb, 128, 0, g_str>>>(
          m.d_ik + (size_t)qi * m.ik_layer_blocks * 128,
          m.kv_paged ? m.d_ptab : nullptr,
          m.d_ikh + (size_t)qi * m.ik_layer_blocks * 128, nb);
    CK(hipGetLastError());
    CK(hipStreamSynchronize(g_str));
  }
  // host-side and scalar state: pos/ringpos (both mirrors), PLE token history
  m.pos = n;
  m.ple_ringpos = h.ringpos;
  CK(hipMemcpy(m.d_pos, &m.pos, 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(m.d_ringpos, &m.ple_ringpos, 4, hipMemcpyHostToDevice));
  m.chist.assign(prompt.begin(), prompt.begin() + n);
  *mtp_out = want_mtp;
  return RS_OK;
}

// Restore `e` (from match()) for `prompt`: hist := its tokens. *mtp_out: the
// MTP layer is back in lockstep (speculation may continue). On failure the
// live state is undefined: the caller resets it.
static bool restore(GpuModel& m, const std::shared_ptr<CkEnt>& e,
                    const std::vector<int>& prompt, std::vector<int>& hist,
                    bool* mtp_out) {
  *mtp_out = false;
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t bad = 0;
  int npages = 0;
  // match() pins the entry before any host allocation or KV eviction in restore.
  int rc;
  try {
    rc = restore_body(m, *e, prompt, mtp_out, &bad, &npages);
  } catch (...) {
    std::lock_guard<std::mutex> lk(g_mtx);
    --e->busy;
    throw;
  }
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    e->busy--;
    if (rc == RS_OK) {
      touch_locked(e);
    } else if (rc == RS_CKPT) {
      drop_ck_locked(e, true);
    } else if (rc == RS_PAGE) {
      // a damaged page invalidates every checkpoint built on it
      for (size_t i = g_ck.size(); i > 0; --i) {
        const auto& entry = g_ck[i - 1];
        if (entry->pub && !entry->busy &&
            std::count(entry->chunks.begin(), entry->chunks.end(), bad))
          drop_ck_locked(entry, true);
      }
    }
  }
  flush_log();
  const double s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (rc != RS_OK) {
    fprintf(stderr, "%s kvsnap: restore of %s failed (%s, non-fatal)\n", log_ts(),
            e->name.c_str(),
            rc == RS_CKPT ? "bad checkpoint" : rc == RS_PAGE ? "bad page" : "device/geometry");
    return false;
  }
  hist.assign(prompt.begin(), prompt.begin() + e->n);
  fprintf(stderr, "%s kvsnap: restored %d tokens from %s in %.2fs (%d pages)%s\n",
          log_ts(), e->n, e->name.c_str(), s, npages, *mtp_out ? " (mtp live)" : "");
  return true;
}

// ---- startup -----------------------------------------------------------------
static uint64_t fingerprint(const GpuModel& m) {
  const Geo G = geo(m);
  uint64_t h = mix64(0x6764656b76736e70ULL + FMT);
  auto add = [&](uint64_t v) { h = mix64(h ^ v); };
  auto bits = [](double v) {
    uint64_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
  };
  for (const auto& f : g_model_files) add(file_id(f));
  // Prefill changes alter cached numerical history, even for the same weights.
  add(0x7570323032363130ULL);
  add((uint64_t)m.index_f16());
  add((uint64_t)GpuModel::gemm_splitk_on());
  add((uint64_t)!GpuModel::env_zero("GDEC_QSA_DENSE_WMMA"));
  add((uint64_t)!GpuModel::env_zero("GDEC_V2_PAIRS_F16"));
  add((uint64_t)w4b_pairs_f16_env());
  add((uint64_t)!GpuModel::env_zero("GDEC_MOE_MT"));
  add((uint64_t)(getenv("GDEC_HC_FUSE_WRITE") && !GpuModel::env_zero("GDEC_HC_FUSE_WRITE")));
  add((uint64_t)(getenv("GDEC_HC_NORHAT") && !GpuModel::env_zero("GDEC_HC_NORHAT")));

  // R19: a checkpoint's numerical history belongs to its arithmetic policy.
  // Never restore a native-HT/FP16 expert state into the fork's exact path (or
  // vice versa). The v1 namespace is unchanged by these v2-only switches.
  if (g_hgn_v2) {
    add(0x7632706f6c696301ULL);
    add((uint64_t)v2_moe_mode());
    add((uint64_t)g_v2_ht_native);
    add((uint64_t)v2_upstream_dense());
    add((uint64_t)v2_upstream_experts(1));
    add((uint64_t)v2_upstream_experts(17));
    add((uint64_t)v2_ht_ordered());
    const char* rank_env=getenv("GDEC_V2_GROUPED_RANK_ORDERED");
    const bool rank_ordered=rank_env && !strcmp(rank_env,"1");
    if(v2_exact_dense_decode() || v2_reference_head() || rank_ordered) {
      add(0x7632723230706f6cULL);
      add((uint64_t)v2_exact_dense_decode());
      add((uint64_t)v2_reference_head());
      add((uint64_t)rank_ordered);
    }
  }
  // A forced runtime solution can change FP32 reduction order. Keep it out
  // of automatic-policy checkpoints, even when that policy happens to pick it.
  const int pinned_iproj = GpuModel::iproj_solution_override();
  if (pinned_iproj != INT_MIN) {
    add(0x6970726f6a706901ULL);
    add((uint64_t)(uint32_t)pinned_iproj);
  }
  // Namespace the bounded tail-proposer policy even when a particular
  // request falls back to full initialization. Tail-enabled requests require
  // RAM/SSD caches disabled; existing checkpoint formats cannot encode a hole.
  if (GpuModel::mtp_prefill_tail_tokens() > 0) {
    add(0x6d74707461696c01ULL);
    add((uint64_t)GpuModel::mtp_prefill_tail_tokens());
  }
  // Isolate the opt-in synchronization candidate until its device-level
  // equivalence is established. The default-off cache identity is unchanged.
  if (GpuModel::v2_moe_lds_sync_enabled()) add(0x76326c6473737901ULL);
  // Isolate the opt-in scale-load scheduling candidate; default identity stays unchanged.
  if (GpuModel::v2_moe_defer_scale_enabled()) add(0x7632646566736301ULL);
  // Isolate the integer Q4 byte-permute candidate; default identity stays unchanged.
  if (GpuModel::v2_moe_permute_q4_enabled()) add(0x76327065726d7101ULL);
  // Isolate the combined reduce/inverse-Hadamard candidate while validated.
  if (GpuModel::v2_moe_reduce_had_enabled()) add(0x7632726564686401ULL);
  // Preserve GU=1's R12b identity; GU=2 has its own namespace.
  if (GpuModel::v2_moe_fused_gu_mode() == 1) add(0x7632667573677501ULL);
  else if (GpuModel::v2_moe_fused_gu_mode() == 2) add(0x7632667573677502ULL);
  // Keep the experimental double-buffer schedule separate; off is unchanged.
  if (GpuModel::v2_moe_gu_double_buffer_enabled()) add(0x7632677564626601ULL);
  if (GpuModel::v2_moe_down_group4_enabled()) add(0x763264776e677401ULL);
  // Keep the reduction experiment separate until device equivalence is checked.
  if (GpuModel::hc_norm_wave_enabled()) add(0x68636e7761766501ULL);
  // Isolate the raw PLE lookahead experiment while its lifecycle is validated.
  if (GpuModel::ple_lookahead_enabled()) add(0x706c656168656101ULL);
  // Isolate the opt-in verify-head scheduling change while it is validated.
  if (GpuModel::spec_skip_unused_final_enabled()) add(0x6d74706e6f666901ULL);
  // Aligned verify changes the numerical history in saved KV/GDN states.
  // Keep legacy cache identity unchanged and namespace each aligned revision.
  if (m.spec_precision_aligned) {
    add(0x73706563616c0002ULL);
    // The BF16 MR repair changes verify's numerical history; isolate opt-in
    // caches while preserving the old aligned identity when disabled.
    if (m.spec_serial_order_mr) add(0x737065636d726f01ULL);
    add(!GpuModel::env_zero("GDEC_SPEC_INDEX_SERIAL"));
    add(!GpuModel::env_zero("GDEC_SPEC_ATTN_SERIAL"));
    // Isolate the opt-in row-batched experiment without changing the existing
    // aligned-v2 identity when it is off.
    if (m.spec_qsa_batch) add(0x717361726f777301ULL);
  }
  // R13 descriptor-stride experiment has its own opt-in identity.
  if (GpuModel::mtp_branch_strided_enabled()) add(0x6d74706273743101ULL);
  // R13 opt-in tap source; isolate checkpoints until fully validated.
  if (GpuModel::mtp_tap_norm_fused_enabled()) add(0x6d7470746e663101ULL);
  // R15 is still experimental: namespace saved states when explicitly enabled,
  // while retaining the existing checkpoint identity for the default-off path.
  if (GpuModel::mtp_tap_norm_dual_enabled()) add(0x6d7470746e643101ULL);
  const char* kv_only_ingest = getenv("GDEC_MTP_INGEST_KV_ONLY");
  if (kv_only_ingest && kv_only_ingest[0] == '1') {
    add(0x6d74706b766f0001ULL);
    const char* fused_ingest = getenv("GDEC_MTP_INGEST_FUSED");
    if (fused_ingest && fused_ingest[0] == '1') add(0x6d7470696e676601ULL);
  }
  for (uint64_t v : {(uint64_t)m.ple_on, (uint64_t)G.kvb, (uint64_t)G.has_ik,
                     (uint64_t)G.nqsa, (uint64_t)g_cfg.layers, (uint64_t)g_cfg.d,
                     (uint64_t)g_cfg.branches, (uint64_t)KV_PAGE,
                     bits(g_cfg.rope_theta), (uint64_t)g_cfg.rotary_dim,
                     bits(g_cfg.rope.factor),
                     (uint64_t)g_cfg.rope.original_max_position_embeddings,
                     bits(g_cfg.rope.beta_fast), bits(g_cfg.rope.beta_slow),
                     bits(g_cfg.rope.attention_factor)})
    add(v);
  // GGUF native dense weights (not the q8g32 requant): different numerics,
  // so snapshots of the two layouts never mix. Other setups keep their hash.
  if (g_gguf_dense && gguf_map::g_native_dense) {
    add(0x4e41544956453031ULL);
    // The selectable verifier changes floating-point accumulation. Never load
    // a persistent KV snapshot produced under the other verification policy.
    add(dense_wmma_gg_on() ? 1 : 0);
  }
  return h;
}
static bool ends_with(const std::string& s, const char* suf) {
  const size_t k = strlen(suf);
  return s.size() >= k && !s.compare(s.size() - k, k, suf);
}
static std::shared_ptr<CkEnt> load_ck(const std::string& fn) {
  CkHdr h;
  uint64_t fsz = 0;
  if (!read_prefix(path_of(fn), &h, sizeof h, &fsz) || !ck_sane(h) ||
      fsz != sizeof h + ck_body_b(h) || fn != ck_name(h.n, h.id))
    return nullptr;
  const size_t nt = (size_t)h.n - (size_t)h.nc * KV_PAGE;
  std::vector<char> v(sizeof h + (size_t)h.nc * 16 + nt * 4);
  if (!read_prefix(path_of(fn), v.data(), v.size(), &fsz)) return nullptr;
  auto e = std::make_shared<CkEnt>();
  e->name = fn;
  e->seed = h.seed;
  e->base = h.base;
  e->id = h.id;
  e->bytes = fsz;
  e->n = h.n;
  e->nc = h.nc;
  e->nl = h.nl;
  e->mtp = h.mtp != 0;
  e->pub = true;
  e->chunks.resize((size_t)h.nc);
  e->mtps.resize((size_t)h.nc);
  e->tail.resize(nt);
  memcpy(e->chunks.data(), v.data() + sizeof h, (size_t)h.nc * 8);
  memcpy(e->mtps.data(), v.data() + sizeof h + (size_t)h.nc * 8, (size_t)h.nc * 8);
  memcpy(e->tail.data(), v.data() + sizeof h + (size_t)h.nc * 16, nt * 4);
  return e;
}

// Index the cache directory (serve::run, before the first request). Torn
// temporaries, pre-A4 snapshot directories, unreadable files and checkpoints
// missing a trunk page are removed; unreferenced pages too.
static void init(GpuModel& m, Cfg& cfg) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(cfg.dir, ec);
  if (!fs::is_directory(cfg.dir, ec)) {
    fprintf(stderr, "kvsnap: cannot use %s: disabled\n", cfg.dir.c_str());
    cfg.dir.clear();
    return;
  }
  g_dir = cfg.dir;
  g_cap = cfg.cap_bytes;
  g_qcap = cfg.queue_bytes;
  g_fp = fingerprint(m);
  g_vis_id = g_vision_file.empty() ? 0 : file_id(g_vision_file);
  std::vector<std::shared_ptr<CkEnt>> cks;
  size_t legacy = 0, bad = 0;
  std::vector<fs::path> ents;
  for (auto& de : fs::directory_iterator(cfg.dir, ec)) ents.push_back(de.path());
  for (const auto& pth : ents) {
    std::error_code e2;
    const std::string fn = pth.filename().string();
    if (!fn.rfind("tmp_", 0)) {
      fs::remove_all(pth, e2);
    } else if (!fn.rfind("s_", 0) && fs::is_directory(pth, e2)) {
      fs::remove_all(pth, e2);  // KVS1-3 whole-state snapshots
      legacy++;
    } else if ((!fn.rfind("c_", 0) && ends_with(fn, ".kvc")) ||
               (!fn.rfind("m_", 0) && ends_with(fn, ".kvm"))) {
      const bool mt = fn[0] == 'm';
      ChHdr h;
      uint64_t fsz = 0;
      if (!read_prefix(pth.string(), &h, sizeof h, &fsz) ||
          memcmp(h.magic, mt ? MAG_M : MAG_C, 8) || h.nl <= 0 || h.nl > 64 ||
          (h.kvb != 2 && h.kvb != 4) ||
          fsz != sizeof h + (size_t)h.nl * page_layer_b(h.kvb, h.has_ik) ||
          fn != (mt ? mt_name(h.key) : ch_name(h.key))) {
        fs::remove(pth, e2);
        bad++;
        continue;
      }
      Blk& b = (mt ? g_mt : g_ch)[h.key];
      b.bytes = fsz;
      b.st = ST_PUB;
    } else if (!fn.rfind("k_", 0) && ends_with(fn, ".kck")) {
      auto e = load_ck(fn);
      if (!e) {
        fs::remove(pth, e2);
        bad++;
        continue;
      }
      e->t = (int64_t)fs::last_write_time(pth, e2).time_since_epoch().count();
      cks.push_back(e);
    }
  }
  std::unique_lock<std::mutex> lk(g_mtx);
  for (auto& e : cks) {
    bool whole = true;
    for (uint64_t k : e->chunks) whole = whole && g_ch.count(k);
    if (!whole) {
      rm_file(e->name);
      bad++;
      continue;
    }
    for (uint64_t k : e->chunks) g_ch[k].refs++;
    for (uint64_t& k : e->mtps) {
      auto f = g_mt.find(k);
      if (f == g_mt.end()) k = 0;
      else f->second.refs++;
    }
    g_total += e->bytes;
    g_ck.push_back(e);
  }
  size_t orphans = 0;
  for (auto* mp : {&g_ch, &g_mt})
    for (auto it = mp->begin(); it != mp->end();) {
      if (it->second.refs == 0) {
        rm_file(mp == &g_mt ? mt_name(it->first) : ch_name(it->first));
        it = mp->erase(it);
        orphans++;
      } else {
        g_total += it->second.bytes;
        ++it;
      }
    }
  evict_locked(nullptr);
  lk.unlock();  // writer not started, no request yet: the index is ours alone
  flush_log();
  if (legacy)
    fprintf(stderr, "kvsnap: removed %zu pre-A4 snapshot director%s (old format)\n",
            legacy, legacy == 1 ? "y" : "ies");
  if (bad || orphans)
    fprintf(stderr, "kvsnap: removed %zu unusable and %zu unreferenced files\n", bad,
            orphans);
  fprintf(stderr, "kvsnap: index %zu checkpoints, %zu pages, %zu mtp sections, %.2f GB "
          "(cap %.1f GB, queue %.0f MB)\n",
          g_ck.size(), g_ch.size(), g_mt.size(), g_total / 1073741824.0,
          g_cap / 1073741824.0, g_qcap / 1048576.0);
  g_on = true;
  std::thread(writer).detach();
}

}  // namespace kvsnap

namespace serve {

struct LineBuf {
  sockfd_t fd;
  std::string buf;
  bool take(std::string& out) {
    size_t nl = buf.find('\n');
    if (nl == std::string::npos) return false;
    out = buf.substr(0, nl);
    buf.erase(0, nl + 1);
    return true;
  }
  // blocking read of one line; false on EOF/error
  bool readline(std::string& out) {
    for (;;) {
      if (take(out)) return true;
      char tmp[65536];
      ssize_t n = sock_recv(fd, tmp, sizeof tmp, false);
      if (n <= 0) return false;
      buf.append(tmp, n);
    }
  }
  // non-blocking: true + line iff a complete line is available right now
  bool try_readline(std::string& out) {
    for (;;) {
      if (take(out)) return true;
      char tmp[65536];
      ssize_t n = sock_recv(fd, tmp, sizeof tmp, true);
      if (n <= 0) return false;  // EAGAIN (or EOF: surfaced by next readline)
      buf.append(tmp, n);
    }
  }
  // Blocking read of exactly n bytes (binary frames after a GEN line).
  // Bytes already swallowed into the line buffer are drained first, so the
  // client may pipeline frame bytes right behind the newline. False on
  // EOF/error/timeout (SO_RCVTIMEO, armed by the caller for bulk reads).
  bool read_full(void* dst, size_t n) {
    char* p = (char*)dst;
    size_t head = std::min(n, buf.size());
    if (head) {
      memcpy(p, buf.data(), head);
      buf.erase(0, head);
      p += head;
      n -= head;
    }
    while (n > 0) {
      ssize_t r = sock_recv(fd, p, n, false);
      if (r <= 0) return false;
      p += r;
      n -= (size_t)r;
    }
    return true;
  }
};

static bool send_all(sockfd_t fd, const std::string& s) {
  size_t off = 0;
  while (off < s.size()) {
    ssize_t n = sock_send(fd, s.data() + off, s.size() - off);
    if (n <= 0) return false;
    off += n;
  }
  return true;
}

// VIMG frames accepted per GEN line (protocol cap). parse_gen keeps the
// parsed count even when it rejects the value, so the serve loop can still
// drain that many binary frames before replying — a reject that skips the
// drain leaves frame bytes to be misread as protocol lines and silently
// wedges the connection. src/api/vision.cpp clamps its image cap to this.
constexpr int kVimgMax = gdec_vision_limits::kMaxImages;

struct GenReq {
  int64_t req = 0;
  int max_tokens = 0;
  std::vector<int> eos;
  std::vector<int> ids;
  int drafter = -1;  // omitted: engine default; 0 serial; 1 MTP; 3 ngram-mod; 4 chain
  bool reject = false;  // malformed or unsupported optional field
  const char* reject_why = nullptr;  // parse note for the serve log
  // Sampler (SAMPLE suffix). sample=true implies temp>0; greedy otherwise.
  bool sample = false;
  float temp = 1.0f, top_p = 0.0f, min_p = 0.0f;  int top_k = 0;
  uint64_t seed = 0;
  // PENALTY (presence, frequency) / BIAS (tid,val pairs) / LOGPROBS: sampler-only.
  float presence = 0.0f, frequency = 0.0f;
  std::vector<std::pair<int, float>> bias;
  bool logprobs = false;
  bool progress = false;
  // SNAP / SNAP2: frontend-hinted prefix lengths worth an SSD snapshot (the
  // next turn repeats them verbatim; see serve_api.py render_prompt).
  // SNAPS: same idea as a counted list (semantic message boundaries); the
  // engine keeps cheap RAM checkpoints (rckpt) at these cuts.
  size_t snap = 0, snap2 = 0;
  std::vector<size_t> snaps;
  // MROPE <k> <t> <h> <w> ...: per-image grid triples, expanded in-engine
  // (stage 1: fresh prefill + serial decode only; cont/spec are rejected).
  std::vector<std::array<int, 3>> mrope_grids;
  // VIMG <k>: k binary patch frames follow the GEN line (one per MROPE grid,
  // same order; stage 4). Frame: u32 magic 0x56494D31, u32 P, u64 nbytes,
  // then P*1536 fp32 LE patches in block-major (C,T,ph,pw) order.
  int vimg = 0;
  // CKPT <n> <ids...>: generated tokens worth a mid-decode RAM checkpoint
  // (rckpt), e.g. <tool_call> / </think>. The API's token cache can only
  // splice right after such added tokens; without a checkpoint there a
  // retokenization mismatch inside a tool call forces a re-prefill back to
  // the previous prompt-end cut.
  std::vector<int> ckpt;
};



// Host-side sampler: logits come back over unified memory (~1 MB), all filtering
// is O(vocab) or less. Filter order follows HF warpers: penalties/bias on raw
// logits, then temperature, top_k, top_p, min_p. top_p uses a binary-search
// threshold (mass(p >= t) >= top_p) instead of a full sort; ties keep all tied
// tokens, unlike sort-and-cut. RNG is splitmix64: deterministic per
// (seed, emitted sequence).
struct HostSampler {
  float temp, top_p, min_p;
  int top_k;
  uint64_t rng;
  float presence, frequency;
  std::vector<std::pair<int, float>> bias;
  std::unordered_map<int, int> hist;  // emitted token counts (not the prompt)
  std::vector<int> cand;              // scratch: candidate token ids
  std::vector<float> work;            // scratch: top-k preservation / residual

  static uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  uint64_t next64() {  // splitmix64
    return mix64(rng += 0x9E3779B97F4A7C15ull);
  }

  double uniform() {
    return (double)(next64() >> 11) * (1.0 / 9007199254740992.0);
  }

  HostSampler fork_stream(uint64_t tag) const {
    HostSampler out = *this;
    out.rng = mix64(rng ^ tag);
    out.cand.clear();
    out.work.clear();
    return out;
  }

  void remember(int id) { hist[id]++; }

  // Convert raw logits in place to the normalized distribution after the
  // engine's penalty/bias -> temperature -> top-k -> top-p -> min-p pipeline.
  void prepare(std::vector<float>& logits) {
    const int n = (int)logits.size();
    for (auto& b : bias)
      if (b.first >= 0 && b.first < n) logits[b.first] += b.second;
    if (presence != 0.0f || frequency != 0.0f)
      for (auto& h : hist)
        if (h.first >= 0 && h.first < n)
          logits[h.first] -= presence + frequency * (float)h.second;
    float lmax = -INFINITY;
    for (int i = 0; i < n; i++) lmax = fmaxf(lmax, logits[i]);
    cand.clear();
    if (top_k > 0 && top_k < n) {
      // Match sms_topk_rows: select on corrected raw logits, then order by
      // (logit descending, token id ascending). Selecting after expf can
      // turn distinct logits into a rounded tie and change the top-k support.
      cand.resize(n);
      for (int i = 0; i < n; i++) cand[i] = i;
      auto better = [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
      };
      std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
                       better);
      cand.resize(top_k);
      std::sort(cand.begin(), cand.end(), better);
      work.resize(cand.size());
      for (size_t j = 0; j < cand.size(); j++)
        work[j] = expf((logits[cand[j]] - lmax) / temp);
      std::fill(logits.begin(), logits.end(), 0.0f);
      for (size_t j = 0; j < cand.size(); j++) logits[cand[j]] = work[j];
    } else {
      for (int i = 0; i < n; i++) logits[i] = expf((logits[i] - lmax) / temp);
      cand.reserve(n);
      for (int i = 0; i < n; i++)
        if (logits[i] > 0.0f) cand.push_back(i);
    }
    if (top_p > 0.0f && top_p < 1.0f && !cand.empty()) {
      // largest threshold t with mass(p >= t) >= top_p * total
      double total = 0;
      for (int i : cand) total += logits[i];
      double lo = 0, hi = 1.0;  // probs are scaled so max == 1
      for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi), m = 0;
        for (int i : cand)
          if (logits[i] >= (float)mid) m += logits[i];
        if (m >= top_p * total) lo = mid; else hi = mid;
      }
      std::vector<int> keep;
      keep.reserve(cand.size());
      for (int i : cand)
        if (logits[i] >= (float)lo)
          keep.push_back(i);
        else
          logits[i] = 0.0f;
      cand.swap(keep);
    }
    if (min_p > 0.0f && !cand.empty()) {
      float pmax = 0;
      for (int i : cand) pmax = fmaxf(pmax, logits[i]);
      float thr = min_p * pmax;
      std::vector<int> keep;
      keep.reserve(cand.size());
      for (int i : cand)
        if (logits[i] >= thr) keep.push_back(i);
      if (!keep.empty()) {
        for (int i : cand)
          if (logits[i] < thr) logits[i] = 0.0f;
        cand.swap(keep);  // never empty the candidate set
      }
    }
    double z = 0;
    for (int i : cand) z += logits[i];
    for (int i : cand) logits[i] = (float)(logits[i] / z);
  }

  // Draw from prepare()'s distribution. With top-k, candidate order matches
  // the sparse GPU path; without top-k it remains ascending token id.
  int draw_prepared(const std::vector<float>& probs, float* lp,
                    bool add_hist) {
    double z = 0;
    for (int i : cand) z += probs[i];
    double u = uniform() * z;
    int sel = cand.back();
    for (int i : cand) {
      u -= probs[i];
      if (u <= 0) { sel = i; break; }
    }
    if (lp) *lp = (float)(log((double)probs[sel]) - log(z));
    if (add_hist) remember(sel);
    return sel;
  }

  int sample(std::vector<float>& logits, float* lp) {
    prepare(logits);
    return draw_prepared(logits, lp, true);
  }

  // Standard speculative correction distribution: normalize max(p-q, 0).
  // The reported logprob remains the target probability p(token), matching
  // serial LOGPROBS semantics rather than the residual draw probability.
  int sample_residual(const std::vector<float>& p,
                      const std::vector<float>& q, float* lp) {
    const int n = (int)p.size();
    work.assign(n, 0.0f);
    cand.clear();
    double z = 0.0;
    for (int i = 0; i < n; i++) {
      float d = fmaxf(0.0f, p[i] - q[i]);
      if (d > 0.0f) {
        work[i] = d;
        cand.push_back(i);
        z += d;
      }
    }
    if (cand.empty() || z <= 0.0) {
      for (int i = 0; i < n; i++)
        if (p[i] > 0.0f) {
          work[i] = p[i];
          cand.push_back(i);
          z += p[i];
        }
    }
    double u = uniform() * z;
    int sel = cand.back();
    for (int i : cand) {
      u -= work[i];
      if (u <= 0.0) {
        sel = i;
        break;
      }
    }
    if (lp) *lp = p[sel] > 0.0f ? logf(p[sel]) : -INFINITY;
    return sel;
  }

  // ---- sparse candidates (GPU top-k path) ----
  // SDist is the sparse mirror of a prepare()d row: the candidate ids in draw
  // scan order and their normalized probabilities. prepare_sparse() replays
  // the post-top_k filter chain (temperature -> top-p -> min-p -> normalize)
  // on exactly the top-k corrected logits supplied by the GPU.
  struct SDist {
    std::vector<int> ids;
    std::vector<float> pr;
  };

  void prepare_sparse(const int* ids, const float* vals, int k, SDist& out) {
    float lmax = -INFINITY;
    for (int j = 0; j < k; j++) lmax = fmaxf(lmax, vals[j]);
    cand.assign(ids, ids + k);
    work.resize(k);
    for (int j = 0; j < k; j++) work[j] = expf((vals[j] - lmax) / temp);
    if (top_p > 0.0f && top_p < 1.0f && !cand.empty()) {
      double total = 0;
      for (float w : work) total += w;
      double lo = 0, hi = 1.0;  // probs are scaled so max == 1
      for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi), m = 0;
        for (float w : work)
          if (w >= (float)mid) m += w;
        if (m >= top_p * total) lo = mid; else hi = mid;
      }
      std::vector<int> keep;
      std::vector<float> kwork;
      keep.reserve(cand.size());
      kwork.reserve(cand.size());
      for (size_t j = 0; j < cand.size(); j++)
        if (work[j] >= (float)lo) {
          keep.push_back(cand[j]);
          kwork.push_back(work[j]);
        }
      cand.swap(keep);
      work.swap(kwork);
    }
    if (min_p > 0.0f && !cand.empty()) {
      float pmax = 0;
      for (float w : work) pmax = fmaxf(pmax, w);
      float thr = min_p * pmax;
      std::vector<int> keep;
      std::vector<float> kwork;
      for (size_t j = 0; j < cand.size(); j++)
        if (work[j] >= thr) {
          keep.push_back(cand[j]);
          kwork.push_back(work[j]);
        }
      if (!keep.empty()) {
        cand.swap(keep);  // never empty the candidate set
        work.swap(kwork);
      }
    }
    double z = 0;
    for (float w : work) z += w;
    out.ids = cand;
    out.pr.resize(cand.size());
    for (size_t j = 0; j < cand.size(); j++) out.pr[j] = (float)(work[j] / z);
  }

  static float sdist_prob(const SDist& d, int id) {
    for (size_t j = 0; j < d.ids.size(); j++)
      if (d.ids[j] == id) return d.pr[j];
    return 0.0f;
  }

  int draw_sparse(const SDist& d, float* lp, bool add_hist) {
    double z = 0;
    for (float p : d.pr) z += p;
    double u = uniform() * z;
    size_t si = d.ids.size() - 1;
    for (size_t j = 0; j < d.ids.size(); j++) {
      u -= d.pr[j];
      if (u <= 0) { si = j; break; }
    }
    const int sel = d.ids[si];
    if (lp) *lp = (float)(log((double)d.pr[si]) - log(z));
    if (add_hist) remember(sel);
    return sel;
  }

  // Sparse residual: max(p-q, 0) renormalized. p's support suffices (d > 0
  // implies p > 0); ids are scanned in ascending order like the dense loop.
  int sample_residual_sparse(const SDist& p, const SDist& q, float* lp) {
    cand = p.ids;
    std::sort(cand.begin(), cand.end());
    work.clear();
    std::vector<int> sel_ids;
    std::vector<float> sel_w;
    double z = 0.0;
    for (int id : cand) {
      const float pv = sdist_prob(p, id);
      const float d = fmaxf(0.0f, pv - sdist_prob(q, id));
      if (d > 0.0f) {
        sel_ids.push_back(id);
        sel_w.push_back(d);
        z += d;
      }
    }
    if (sel_ids.empty() || z <= 0.0) {
      sel_ids.clear();
      sel_w.clear();
      z = 0.0;
      for (int id : cand) {
        const float pv = sdist_prob(p, id);
        if (pv > 0.0f) {
          sel_ids.push_back(id);
          sel_w.push_back(pv);
          z += pv;
        }
      }
    }
    double u = uniform() * z;
    int sel = sel_ids.back();
    for (size_t j = 0; j < sel_ids.size(); j++) {
      u -= sel_w[j];
      if (u <= 0.0) {
        sel = sel_ids[j];
        break;
      }
    }
    if (lp) {
      const float pv = sdist_prob(p, sel);
      *lp = pv > 0.0f ? logf(pv) : -INFINITY;
    }
    return sel;
  }
};

// Default drafter for GEN lines that omit the field (the HTTP API always
// omits it). Unset: chain — ngram drafts every round it can and MTP
// takes the rounds where the table has nothing, for greedy and sampled
// requests alike (sampled ngram rounds re-draw from the target distribution
// and accept by token-id match, llama.cpp-style; only the pure-ngram
// default stays greedy-only, see parse_gen). GDEC_DRAFTER overrides:
// "serial"/"0" forces serial, "ngram"/"3" pure ngram, "chain"/"4" explicit
// chain, "mtp" the legacy MTP default.
static int env_default_drafter() {
  const char* e = getenv("GDEC_DRAFTER");
  if (!e) return 4;
  if (!strcmp(e, "serial") || !strcmp(e, "0")) return 0;
  if (!strcmp(e, "ngram") || !strcmp(e, "ngram-mod") || !strcmp(e, "3")) return 3;
  if (!strcmp(e, "chain") || !strcmp(e, "4")) return 4;
  return -1;
}

// GEN <req> <max_tokens> <n_eos> <eos...> <n_ids> <ids...> [drafter] [suffixes]
static GenReq parse_gen(std::istringstream& ss) {
  GenReq g;
  int n_eos = 0, n_ids = 0;
  if (!(ss >> g.req >> g.max_tokens >> n_eos) || n_eos < 0 || n_eos > 64 ||
      g.max_tokens <= 0) {
    g.reject = true;
    return g;
  }
  for (int i = 0; i < n_eos; i++) {
    int e;
    if (!(ss >> e)) { g.reject = true; return g; }
    g.eos.push_back(e);
  }
  if (!(ss >> n_ids) || n_ids <= 0) { g.reject = true; return g; }
  g.ids.resize(n_ids);
  for (int i = 0; i < n_ids; i++)
    if (!(ss >> g.ids[i])) { g.reject = true; return g; }
  std::string tok;
  while (ss >> tok) {
    if (tok == "SAMPLE") {
      // SAMPLE <temp> <top_k> <top_p> <min_p> <seed:u64>
      if (!(ss >> g.temp >> g.top_k >> g.top_p >> g.min_p >> g.seed) ||
          g.temp <= 0.0f || g.top_k < 0) {
        g.reject = true;
        return g;
      }
      g.sample = true;
    } else if (tok == "NGRAM") {
      g.drafter = 3;
    } else if (tok == "PENALTY") {
      if (!(ss >> g.presence >> g.frequency)) { g.reject = true; return g; }
    } else if (tok == "BIAS") {
      int nb;
      if (!(ss >> nb) || nb < 0 || nb > 20480) { g.reject = true; return g; }
      g.bias.resize(nb);
      for (int i = 0; i < nb; i++) {
        if (!(ss >> g.bias[i].first >> g.bias[i].second) ||
            g.bias[i].first < 0 || g.bias[i].first >= 248320) {
          g.reject = true;
          return g;
        }
      }
    } else if (tok == "PROGRESS") {
      g.progress = true;
    } else if (tok == "LOGPROBS") {
      g.logprobs = true;
    } else if (tok == "MROPE") {
      int k;
      if (!(ss >> k) || k <= 0 || k > 64) { g.reject = true; return g; }
      for (int i = 0; i < k; i++) {
        std::array<int, 3> g3{0, 0, 0};
        if (!(ss >> g3[0] >> g3[1] >> g3[2])) { g.reject = true; return g; }
        g.mrope_grids.push_back(g3);
      }
    } else if (tok == "VIMG") {
      // g.vimg stays recorded even when the value is rejected, so the serve
      // loop can drain that many frames before it replies.
      if (!(ss >> g.vimg)) { g.reject = true; return g; }
      if (g.vimg <= 0 || g.vimg > kVimgMax) {
        g.reject = true;
        g.reject_why = "bad VIMG frame count";
        return g;
      }
    } else if (tok == "SNAP" || tok == "SNAP2") {
      long long v;
      if (!(ss >> v) || v < 0) { g.reject = true; return g; }
      (tok == "SNAP" ? g.snap : g.snap2) = (size_t)v;
    } else if (tok == "SNAPS") {
      long long n;
      if (!(ss >> n) || n < 0 || n > 64) { g.reject = true; return g; }
      for (long long i = 0; i < n; i++) {
        long long v;
        if (!(ss >> v) || v < 0) { g.reject = true; return g; }
        g.snaps.push_back((size_t)v);
      }
    } else if (tok == "CKPT") {
      int n;
      if (!(ss >> n) || n < 0 || n > 64) { g.reject = true; return g; }
      for (int i = 0; i < n; i++) {
        int v;
        if (!(ss >> v) || v < 0) { g.reject = true; return g; }
        g.ckpt.push_back(v);
      }
    } else if (isdigit(tok[0]) || tok[0] == '-') {
      int v = atoi(tok.c_str());
      if (v < 0 || v > 4) g.reject = true;
      else g.drafter = v;
    }
    // anything else: drop (lenient by design)
  }
  // Omitted drafter: resolve the GDEC_DRAFTER default. Pure ngram only
  // drafts greedy requests (sampled ones keep the legacy default); chain
  // covers greedy and sampled alike.
  if (g.drafter < 0) {
    static const int def = env_default_drafter();
    g.drafter = (def == 3 && g.sample) ? -1 : def;
  }
  // PENALTY/BIAS/LOGPROBS are sampler-only (protocol spec): no sampler, no-op
  // fields would silently mislead the client.
  if (!g.sample &&
      (g.presence != 0.0f || g.frequency != 0.0f || !g.bias.empty() || g.logprobs))
    g.reject = true;
  return g;
}

// ---------------------------------------------------------------------------
// Concurrent serving (GDEC_PARALLEL=N, paged KV only; 2026-09-24).
//
// N sequence slots (GpuModel::slots_init) time-share the GPU. Every
// connection gets a reader thread -- PING/INFO/MEM/X answer at once, even
// mid-request -- and each GEN runs on its own worker thread. A FIFO ticket
// lock (Turnstile) owns the GPU; the owner hands it over at yield points
// (spec round tops, prompt prefill chunk boundaries, serial decode tokens)
// when someone is waiting, so sequences interleave but each one computes
// exactly what it would alone (bit-exact per sequence).
//
// All slots map KV pages from ONE pool (default: one maxctx sequence, like
// llama.cpp's unified KV). When the pool runs dry (GpuModel::kv_evict_one):
// RAM checkpoints go first, then idle slots' pages (LRU), then the
// latest-admitted busy request later than the one asking is aborted; if
// the asker is itself the latest, IT fails (KvOverflow). An earlier request
// is never sacrificed for a later one.
//
// N=1 keeps the old batch-1 semantics: live-state reuse is per connection
// (a new connection starts with an empty hist), no hooks are installed.

// FIFO ticket lock around the (single-threaded) GpuModel.
struct Turnstile {
  std::mutex mu;
  std::condition_variable cv;
  uint64_t next = 0, serving = 0;
  void acquire() {
    std::unique_lock<std::mutex> lk(mu);
    const uint64_t t = next++;
    cv.wait(lk, [&] { return serving == t; });
  }
  void release() {
    {
      std::lock_guard<std::mutex> lk(mu);
      serving++;
    }
    cv.notify_all();
  }
  bool contended() {  // someone besides the owner is queued
    std::lock_guard<std::mutex> lk(mu);
    return next - serving > 1;
  }
};

struct Slot {
  long long req_id = 0;
  int prompt_tokens = 0, stage = 0;
  bool busy = false;
  bool abort = false;  // pool-overflow victim: fail at the next GPU acquire
  // MTP KV continuity: true after a spec-enabled turn (prefill tap capture
  // + spec decode keep the MTP layer's KV in lockstep with the trunk).
  // False after kvsnap/rckpt restores and any plain (non-speculative) turn.
  bool mtp_live = false;
  // tokens INGESTED by this slot's live state (prompt + every token actually
  // fed to forward). KV reuse: a GEN whose prompt extends hist exactly
  // continues from live state instead of re-prefilling.
  std::vector<int> hist;
  uint64_t seq = 0;       // admission order of the request it runs
  uint64_t last_use = 0;  // LRU among idle slots
  uint64_t owner = 0;     // connection id of the last request (N=1 affinity)
  int reserved = 0;
};

static Turnstile g_turn;
static std::mutex g_sm;  // g_slots bookkeeping + admission queue
static std::condition_variable g_scv;
static std::vector<Slot> g_slots;
static std::list<uint64_t> g_wait;  // admission tickets, FIFO
static uint64_t g_ticket = 0, g_seq = 0, g_use = 0;
static std::atomic<uint64_t> g_conn_id{0};
static thread_local int tl_slot = -1;  // slot of the GPU-owning worker
static int g_reserve_decode = 4096;

// Only the GPU owner reads mutable page tables. Control sockets read the copy.
static void publish_kvstat_locked(const GpuModel& m) {
  KvPoolSnap snap;
  snap.nslots = m.nslots;
  snap.slot_ctx = m.maxctx;
  snap.page_tokens = KV_PAGE;
  snap.cow_count = m.kv_cow_count;
  snap.kv_type = m.qsa_kv_fp32 ? "fp32" : "bf16";
  if (m.mtp_avail) snap.mtp_kv_type = snap.kv_type;
  snap.rckpt_enabled = rckpt::g_on;
  snap.rckpt_states = (int)rckpt::g_list.size();
  snap.rckpt_cap = (int)rckpt::g_cap;
  const int n = std::min(m.nslots, (int)g_slots.size());
  snap.slots.resize((size_t)n);
  std::vector<kvstat::SlotPagesView> views((size_t)n);
  for (int i = 0; i < n; i++) {
    const Slot& sl = g_slots[(size_t)i];
    KvSlotSnap& dst = snap.slots[(size_t)i];
    dst.slot = i;
    dst.busy = sl.busy;
    dst.req_id = sl.req_id;
    dst.prompt_tokens = sl.prompt_tokens;
    dst.max_tokens = m.maxctx;
    dst.mtp_live = sl.mtp_live;
    const int pos = (m.bound_ == i ? m.pos : m.slots_[(size_t)i].pos);
    dst.tokens = sl.busy ? std::max(0, pos) : (int)sl.hist.size();
    if (sl.busy) {
      dst.stage = sl.stage == 1 ? "prefill" : (sl.stage == 2 ? "decode" : "busy");
    } else {
      const int mp = m.kv_paged ? m.slot_pages(i) : 0;
      dst.stage = (mp > 0 || dst.tokens > 0) ? "cached" : "empty";
    }
    if (m.kv_paged) {
      const KvSeqTable& kt = (m.bound_ == i ? m.kv_seq : m.slots_[(size_t)i].kv_seq);
      views[(size_t)i] = {sl.busy, sl.reserved, kt.tab.data(), kt.mapped};
    }
  }

  if (m.kv_paged) {
    kvstat::compute_paged_breakdown(
        m.kv_pool_pages, KV_PAGE,
        m.kv_pool.ref.empty() ? nullptr : m.kv_pool.ref.data(),
        views, &snap);
  } else {
    snap.paged = false;
    snap.pool_pages = 0;
    snap.pool_tokens = m.nslots * m.maxctx;
    int used = 0;
    for (int i = 0; i < n; i++) {
      snap.slots[(size_t)i].mapped_tokens = snap.slots[(size_t)i].tokens;
      used += snap.slots[(size_t)i].tokens;
    }
    snap.used_tokens = std::min(snap.pool_tokens, used);
    snap.free_tokens = std::max(0, snap.pool_tokens - snap.used_tokens);
  }
  kvstat::publish(std::move(snap));
}


static void refresh_kvstat(const GpuModel& m, int slot, int stage) {
  static thread_local auto last = std::chrono::steady_clock::time_point{};
  const auto now = std::chrono::steady_clock::now();
  if (now - last < std::chrono::milliseconds(50)) return;
  last = now;
  std::lock_guard<std::mutex> lock(g_sm);
  g_slots[(size_t)slot].stage = stage;
  publish_kvstat_locked(m);
}

// Idle slot for a prompt: the longest hist that is a strict prefix (live
// continuation), else an empty slot, else the least recently used one whose
// connection is gone (owner 0). If a client rewrote the tail of its history,
// prefer that conversation's stale slot before falling back to ordinary LRU.
static int pick_slot(const std::vector<int>& ids) {
  int best = -1, empty = -1, lru = -1, orphan = -1, same = -1;
  size_t bestn = 0, same_prefix = 0;
  for (int i = 0; i < (int)g_slots.size(); i++) {
    const Slot& s = g_slots[(size_t)i];
    if (s.busy) continue;
    const size_t n = s.hist.size();
    if (n == 0) {
      if (empty < 0) empty = i;
      continue;
    }
    const size_t prefix = std::mismatch(s.hist.begin(), s.hist.end(), ids.begin(), ids.end()).first
                          - s.hist.begin();
    if (prefix == n && n < ids.size() && n > bestn) {
      best = i;
      bestn = n;
    }
    if (prefix >= 256 && prefix * 4 >= n * 3 &&
        (same < 0 || prefix > same_prefix ||
         (prefix == same_prefix && s.last_use < g_slots[(size_t)same].last_use))) {
      same = i;
      same_prefix = prefix;
    }
    if (lru < 0 || s.last_use < g_slots[(size_t)lru].last_use) lru = i;
    if (s.owner == 0 && (orphan < 0 || s.last_use < g_slots[(size_t)orphan].last_use))
      orphan = i;
  }
  if (best >= 0) return best;
  if (empty >= 0) return empty;
  if (orphan >= 0) return orphan;
  return same >= 0 ? same : lru;
}

// Admission miss diagnostic (under g_sm, before claiming `chosen`): when no
// idle slot's live tokens are a strict prefix of the prompt, log the closest
// one and the tokens around its first mismatch. An lcp deep inside an earlier
// reply means the client re-tokenized history differently from what was
// generated; a short lcp is just another conversation.
static void log_prefix_miss(long long req, const std::vector<int>& ids, int chosen) {
  const std::vector<int>& ch = g_slots[(size_t)chosen].hist;
  if (!ch.empty() && ch.size() < ids.size() &&
      std::equal(ch.begin(), ch.end(), ids.begin()))
    return;  // live continuation
  int best = -1;
  size_t bl = 0;
  for (int i = 0; i < (int)g_slots.size(); i++) {
    const Slot& s = g_slots[(size_t)i];
    if (s.busy || s.hist.empty()) continue;
    size_t l = 0;
    while (l < s.hist.size() && l < ids.size() && s.hist[l] == ids[l]) l++;
    if (best < 0 || l > bl) {
      best = i;
      bl = l;
    }
  }
  if (best < 0) return;
  const std::vector<int>& h = g_slots[(size_t)best].hist;
  std::string why;
  if (bl < h.size() && bl < ids.size()) {
    char b[64];
    why = "first mismatch at " + std::to_string(bl) + ": live";
    for (size_t k = bl; k < h.size() && k < bl + 4; k++) {
      snprintf(b, sizeof b, " %d", h[k]);
      why += b;
    }
    why += " vs prompt";
    for (size_t k = bl; k < ids.size() && k < bl + 4; k++) {
      snprintf(b, sizeof b, " %d", ids[k]);
      why += b;
    }
  } else {  // a strict-prefix slot would have been picked
    why = "prompt ends within the live tokens";
  }
  fprintf(stderr, "%s req %lld: no live prefix; closest slot %d matches %zu "
          "of %zu live tokens (prompt %zu), %s\n", log_ts(), req, best, bl,
          h.size(), ids.size(), why.c_str());
}

// Wait (FIFO) for an idle slot and claim it; -1 if cancelled while queued,
// -2 if the shared KV pool cannot fit the request alongside the reservations
// of the requests already running, -3 if a vision request cannot fit even
// after all other requests have left.
static int slot_admit(GpuModel& m, const std::vector<int>& ids, int max_tokens,
                      const std::atomic<bool>& cancel, long long req,
                      const VisionMemDemand& vision = VisionMemDemand{}) {
  std::unique_lock<std::mutex> lk(g_sm);
  const uint64_t t = g_ticket++;
  g_wait.push_back(t);
  bool vision_waiting = false;
  std::chrono::steady_clock::time_point vision_wait_start;
  for (;;) {
    if (cancel) {
      g_wait.remove(t);
      g_scv.notify_all();
      return -1;
    }
    if (g_wait.front() == t && pick_slot(ids) >= 0) {
      lk.unlock();
      g_turn.acquire();
      lk.lock();
      if (cancel) {
        g_wait.pop_front();
        g_scv.notify_all();
        lk.unlock();
        g_turn.release();
        return -1;
      }
      const int s = pick_slot(ids);
      if (s >= 0) {
        const size_t vision_need =
            vision.max_p > 0 ? m.vision_memory_need(s, vision) : 0;
        EngineMemStats vision_ms;
        if (vision_need || vision_waiting) vision_ms = memstats_snapshot();
        static std::atomic<bool> test_low_fired{false};
        const char* test_low = getenv("QWENOX_VISION_TEST_LOW_ONCE");
        if (vision_need && test_low && atoi(test_low) != 0 &&
            !test_low_fired.exchange(true)) {
          vision_ms.hip_free = 0;
          fprintf(stderr, "%s req %lld: injected low vision memory once\n", log_ts(), req);
        }
        if (vision_need && vision_ms.hip_total && vision_ms.hip_free < vision_need) {
          bool peers = false;
          for (size_t i = 0; i < g_slots.size(); i++)
            if ((int)i != s && g_slots[i].busy) peers = true;
          if (!peers) {
            fprintf(stderr,
                    "%s req %lld rejected at admission: vision memory needs %.2f GiB "
                    "(P=%d rows=%zu), only %.2f GiB free with no active peer to wait for\n",
                    log_ts(), req, vision_need / 1073741824.0, vision.max_p,
                    vision.rows, vision_ms.hip_free / 1073741824.0);
            g_wait.pop_front();
            g_scv.notify_all();
            lk.unlock();
            g_turn.release();
            return -3;
          }
          if (!vision_waiting) {
            vision_waiting = true;
            vision_wait_start = std::chrono::steady_clock::now();
            fprintf(stderr,
                    "%s req %lld waiting for vision memory: need %.2f GiB, free %.2f GiB "
                    "(P=%d rows=%zu)\n",
                    log_ts(), req, vision_need / 1073741824.0,
                    vision_ms.hip_free / 1073741824.0, vision.max_p, vision.rows);
          }
          // Keep the FIFO ticket, but never hold the GPU while sleeping: the
          // active peer must be able to finish and release its temporary memory.
          lk.unlock();
          g_turn.release();
          lk.lock();
          g_scv.wait_for(lk, std::chrono::milliseconds(50));
          continue;
        }
        if (vision_waiting) {
          const double waited = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - vision_wait_start)
                                    .count();
          fprintf(stderr,
                  "%s req %lld vision memory ready after %.1f s: need %.2f GiB, "
                  "free %.2f GiB\n",
                  log_ts(), req, waited, vision_need / 1073741824.0,
                  vision_ms.hip_free / 1073741824.0);
          vision_waiting = false;
        }
        if (m.nslots > 1 && m.kv_paged) {
          const Slot& sl = g_slots[(size_t)s];
          size_t lcp = 0;
          while (lcp < sl.hist.size() && lcp < ids.size() &&
                 sl.hist[lcp] == ids[lcp])
            lcp++;
          const bool cont = !sl.hist.empty() && lcp == sl.hist.size() &&
                            lcp < ids.size();
          const int target = kv_admission_target(ids.size(), max_tokens,
                                                  g_reserve_decode, m.maxctx,
                                                  KV_PAGE);
          std::vector<KvAdmissionState> states(g_slots.size());
          for (size_t index = 0; index < g_slots.size(); index++)
            states[index] = {g_slots[index].busy && !g_slots[index].abort,
                             m.slot_pages((int)index), g_slots[index].reserved};
          const int need = kv_admission_need(target, states[(size_t)s].mapped, cont);
          const int64_t supply = kv_admission_available(m.kv_pool_pages, states,
                                                        (size_t)s);
          if (need > supply) {
            fprintf(stderr,
                    "%s req %lld rejected at admission: needs %d pages "
                    "(%zu prompt tokens + %d reserved decode), only %lld of %d pool "
                    "pages available to it\n",
                    log_ts(), req, need, ids.size(),
                    std::max(0, std::min(max_tokens, g_reserve_decode)),
                    (long long)supply, m.kv_pool_pages);
            g_wait.pop_front();
            g_scv.notify_all();
            lk.unlock();
            g_turn.release();
            return -2;
          }
          g_slots[(size_t)s].reserved = target;
        }
        log_prefix_miss(req, ids, s);
        g_wait.pop_front();
        Slot& sl = g_slots[(size_t)s];
        sl.busy = true;
        sl.abort = false;
        sl.seq = ++g_seq;
        sl.req_id = req;
        sl.prompt_tokens = (int)ids.size();
        sl.stage = 1;
        publish_kvstat_locked(m);
        g_scv.notify_all();
        return s;
      }
      lk.unlock();
      g_turn.release();
      lk.lock();
    }
    g_scv.wait_for(lk, std::chrono::milliseconds(50));
  }
}

static void slot_leave(GpuModel& m, int s) {
  {
    std::lock_guard<std::mutex> lk(g_sm);
    g_slots[(size_t)s].busy = false;
    g_slots[(size_t)s].reserved = 0;
    g_slots[(size_t)s].last_use = ++g_use;
    publish_kvstat_locked(m);
  }
  g_scv.notify_all();
}

// GpuModel::yield_fn: hand the GPU to the next queued worker, then fail
// this request if a pool overflow picked it as the victim meanwhile.
static void yield_hook(GpuModel& m) {
  if (tl_slot < 0) return;
  if (g_turn.contended()) {
    g_turn.release();
    g_turn.acquire();
    m.bind(tl_slot);
  }
  bool ab;
  {
    std::lock_guard<std::mutex> lk(g_sm);
    ab = g_slots[(size_t)tl_slot].abort;
  }
  if (ab) throw KvOverflow("aborted: KV pool needed by an earlier request");
}

// D1b borrow callbacks (GpuModel::borrow_*_fn). borrow_turn runs on the
// chunk owner's thread: it raises the light-round flag, hands the turnstile
// around the FIFO once (borrowers may start only chunks of <= conc_rmax_
// rows while it is up), then rebinds our slot. borrow_skip runs on a
// borrower whose next chunk is heavy: requeue behind the owner and retry.
static bool borrow_query() { return g_turn.contended(); }
static void borrow_abort_check() {
  bool ab;
  {
    std::lock_guard<std::mutex> lk(g_sm);
    ab = g_slots[(size_t)tl_slot].abort;
  }
  if (ab) throw KvOverflow("aborted: KV pool needed by an earlier request");
}
static void borrow_turn(GpuModel& m) {
  g_borrow_light.fetch_add(1, std::memory_order_acq_rel);
  g_turn.release();
  g_turn.acquire();
  g_borrow_light.fetch_sub(1, std::memory_order_acq_rel);
  m.bind(tl_slot);
  borrow_abort_check();
}
static void borrow_skip(GpuModel& m) {
  g_turn.release();
  g_turn.acquire();
  m.bind(tl_slot);
  borrow_abort_check();
}

// GpuModel::kv_starve_fn (pool dry after rckpt eviction), GPU owner only.
static bool starve(GpuModel& m) {
  const int cur = tl_slot;
  if (cur < 0) return false;
  std::lock_guard<std::mutex> lk(g_sm);
  const int n = (int)g_slots.size();
  int v = -1;
  for (int i = 0; i < n; i++) {
    const Slot& s = g_slots[(size_t)i];
    if (i != cur && !s.busy && m.slot_pages(i) > 0 &&
        (v < 0 || s.last_use < g_slots[(size_t)v].last_use))
      v = i;
  }
  if (v >= 0) {
    fprintf(stderr, "%s [kvpage] pool dry: dropped idle slot %d (%zu tokens, %d pages)\n",
            log_ts(), v, g_slots[(size_t)v].hist.size(), m.slot_pages(v));
    m.slot_reset(v, cur);
    g_slots[(size_t)v].hist.clear();
    g_slots[(size_t)v].mtp_live = false;
    return true;
  }
  const uint64_t mine = g_slots[(size_t)cur].seq;
  for (int i = 0; i < n; i++) {
    const Slot& s = g_slots[(size_t)i];
    if (i != cur && s.busy && !s.abort && s.seq > mine && m.slot_pages(i) > 0 &&
        (v < 0 || s.seq > g_slots[(size_t)v].seq))
      v = i;
  }
  if (v >= 0) {
    fprintf(stderr, "%s [kvpage] pool dry: aborting the later request on slot %d "
            "(%d pages) for slot %d\n", log_ts(), v, m.slot_pages(v), cur);
    m.slot_reset(v, cur);
    g_slots[(size_t)v].abort = true;
    return true;
  }
  throw KvOverflow("KV pool exhausted: concurrent contexts exceed the shared pool");
}

struct Conn {
  sockfd_t fd;
  uint64_t id = 0;
  std::mutex wmu;  // reader (PONG/INFO/...) and worker (T/D) both write
  std::atomic<bool> cancel{false}, in_flight{false};
  std::atomic<int64_t> req{0};
  bool send(const std::string& s) {
    std::lock_guard<std::mutex> lk(wmu);
    return send_all(fd, s);
  }
};

// One GEN, on its own worker thread. Protocol lines and semantics are the
// batch-1 ones; only scheduling changed.
static void gen_one(GpuModel& m, Conn& c, GenReq g,
                    std::vector<std::vector<float>> vpatches,
                    const kvsnap::Cfg& kvs) {
  kvsnap::Turn kv_turn;  // KVSYNC waits for this turn's SSD commit
  struct ProgressLease {
    ~ProgressLease() { GpuModel::prefill_progress_sink() = {}; }
  } progress_lease;
  const std::atomic<bool>& cancel = c.cancel;
  char db[192];
  auto err_line = [&]() {
    snprintf(db, sizeof db, "D %lld error %zu 0 0 0\n", (long long)g.req,
             g.ids.size());
    return std::string(db);
  };
  // The request's last line. in_flight drops first so the GEN the client
  // sends the moment it reads D is not taken for a pipelined one.
  auto finish = [&](const std::string& d) {
    c.in_flight = false;
    if (!c.send(d)) sock_shutdown(c.fd);
  };
  // Vision request validation (0.5.8 semantics), before state mutation:
  // patches need a loaded tower and one MROPE grid each; any image
  // placeholder without a grid is rejected (first position logged).
  if (g.vimg > 0) {
    const char* why = nullptr;
    if (!m.vision_on)
      why = "vision tower not loaded (start the engine with "
            "--vision-tower <sidecar.hgn>)";
    else if ((int)g.mrope_grids.size() != g.vimg)
      why = "VIMG frame count != MROPE grid count";
    else
      for (int i = 0; i < g.vimg; i++) {
        auto gr = g.mrope_grids[i];
        if (gr[0] != 1 ||
            (int)vpatches[i].size() != gr[0] * gr[1] * gr[2] * 1536) {
          why = "patches/grid size mismatch (or t != 1)";
          break;
        }
      }
    if (why) {
      fprintf(stderr, "vision: req %lld rejected: %s\n", (long long)g.req, why);
      finish(err_line());
      return;
    }
  }
  if (g.mrope_grids.empty()) {
    size_t bad = g.ids.size();
    for (size_t i = 0; i < g.ids.size(); i++)
      if (g.ids[i] == 248056 || g.ids[i] == 248057) {
        bad = i;
        break;
      }
    if (bad < g.ids.size()) {
      fprintf(stderr, "vision: req %lld rejected: image placeholder id %d at "
              "prompt pos %zu without MROPE/VIMG\n", (long long)g.req,
              g.ids[bad], bad);
      finish(err_line());
      return;
    }
  }
  VisionMemDemand vision_demand;
  for (int i = 0; i < g.vimg; i++) {
    const int p = (int)(vpatches[i].size() / 1536);
    vision_demand.max_p = std::max(vision_demand.max_p, p);
    vision_demand.rows = vision_mem_add(vision_demand.rows, (size_t)p / 4);
  }
  const int s =
      slot_admit(m, g.ids, g.max_tokens, cancel, (long long)g.req, vision_demand);
  if (s == -3) {
    finish(err_line());
    return;
  }
  if (s == -2) {
    fprintf(stderr, "%s serve: req %lld failed: KV pool cannot fit it "
            "alongside the running request(s)\n", log_ts(), (long long)g.req);
    finish(err_line());
    return;
  }
  if (s < 0) {
    snprintf(db, sizeof db, "D %lld cancel 0 0 0.0 0.0\n", (long long)g.req);
    finish(db);
    return;
  }
  tl_slot = s;
  m.bind(s);
  // Leaving: the slot turns idle while this worker still owns the GPU, so a
  // starving peer never sees a finished request as busy.
  struct Lease {
    GpuModel& model;
    int s;
    ~Lease() {
      tl_slot = -1;
      slot_leave(model, s);
      g_turn.release();
    }
  } lease{m, s};
  Slot& sl = g_slots[(size_t)s];
  std::vector<int>& hist = sl.hist;
  bool& mtp_live = sl.mtp_live;
  bool victim;
  {
    std::lock_guard<std::mutex> lk(g_sm);
    victim = sl.abort;
    if (m.nslots == 1 && sl.owner != c.id) {  // batch-1: reuse per connection
      hist.clear();
      mtp_live = false;
    }
    sl.owner = c.id;
  }
  if (victim) {  // reset by a pool overflow while queued for the GPU
    fprintf(stderr, "%s serve: req %lld aborted: KV pool needed by an earlier "
            "request\n", log_ts(), (long long)g.req);
    hist.clear();
    mtp_live = false;
    finish(err_line());
    return;
  }
  if (m.nslots > 1)
    fprintf(stderr, "%s req %lld -> slot %d (%zu live tokens)\n", log_ts(),
            (long long)g.req, s, hist.size());
  try {
    // KV reuse: longest common prefix of live state and this prompt.
    // Continue only when hist is a STRICT prefix (mcp == hist.size() and
    // new tokens follow); anything else falls to the SSD snapshot cache
    // and only then to a full recompute.
    size_t mcp = 0;
    while (mcp < hist.size() && mcp < g.ids.size() && hist[mcp] == g.ids[mcp])
      mcp++;
    bool cont = !hist.empty() && mcp == hist.size() && mcp < g.ids.size();
    int n_cached = cont ? (int)mcp : 0;
    bool mtp_tail_warm_recompute = false;
    if (cont && m.mtp_tail_begin > 0) {
      // The previous cold request did not populate the old MTP prefix. Merely
      // clearing its lower bound would expose stale/uninitialized rows. This
      // first version gives warm requests a full target+MTP recompute instead.
      fprintf(stderr, "[mtp-tail] warm continuation requires full recompute; "
                      "cached=%d previous_begin=%d\n", n_cached, m.mtp_tail_begin);
      mtp_tail_warm_recompute = true;
      cont = false;
      mcp = 0;
      n_cached = 0;
      mtp_live = false;
    }
    // M-RoPE restrictions, decided before any state mutation:
    // KV reuse (cont) IS sound for M-RoPE — prefix positions are
    // suffix-independent and RoPE is applied before K is cached, so the
    // cached prefix is identical to what a recompute would produce —
    // but only when the cached image KV came from the SAME pixels:
    // placeholder ids are pixel-agnostic, so the patch-bytes hash
    // guards cont; a mismatch (or GDEC_VISION_NOCONT) falls back to a
    // full recompute. MTP speculation IS allowed for M-RoPE: verify
    // positions come from the d_ropecs table (ensure_rope_cs handles
    // base=q+1 out-of-range rows with rope_delta_), and the drafter
    // paths rotate with *d_rdelta, so only acceptance rate is at stake.
    // Only the images the live prefix holds need the same pixels (its
    // request's grids/hash; none for a text prefix, which is text KV
    // whatever this request's images are — see has_image_tok): a
    // follow-up that keeps the earlier images and adds new ones continues.
    const auto& live_g = m.mrope_grids_;
    const bool live_imgs_same =
        live_g.size() <= g.mrope_grids.size() &&
        std::equal(live_g.begin(), live_g.end(), g.mrope_grids.begin()) &&
        fnv1a_patches(vpatches, live_g.size()) == m.img_hash_;
    if (!g.mrope_grids.empty() && cont &&
        ((!live_imgs_same && has_image_tok(hist.data(), mcp)) ||
         getenv("GDEC_VISION_NOCONT"))) {
      fprintf(stderr, "%s vision: req %lld: live prefix %zu not reused "
              "(its images differ)\n", log_ts(), (long long)g.req, mcp);
      cont = false;
      n_cached = 0;
    }
    if (!cont && rckpt::enabled()) {
      // RAM checkpoint tier (llama.cpp-style PARTIAL_ONLY): only GDN
      // state is stored; validity requires the checkpoint tokens to be a
      // prefix of the live token stream (m.chist), which guarantees the
      // QSA KV/indexer prefix is still intact (paged: the checkpoint owns
      // its pages, any slot may restore it). B0: the pinned pages include
      // the MTP layer, so a checkpoint saved with the MTP layer in lockstep
      // restores it too and speculation stays available.
      const bool is_mrope = !g.mrope_grids.empty();
      const uint64_t req_ih = is_mrope ? fnv1a_patches(vpatches) : 0;
      auto r0 = std::chrono::steady_clock::now();
      int ci = rckpt::match(g.ids, m.chist, is_mrope,
                            is_mrope ? &g.mrope_grids : nullptr, req_ih);
      bool ck_mtp = false;
      if (ci >= 0 && rckpt::restore(m, ci, &hist, &ck_mtp)) {
        mcp = hist.size();
        cont = true;
        n_cached = (int)mcp;
        mtp_live = ck_mtp;
        double rs = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - r0)
                        .count();
        fprintf(stderr, "%s rckpt: restored %zu tokens in %.2fs%s\n",
                log_ts(), mcp, rs, ck_mtp ? " (mtp live)" : "");
      }
    }
    if (!cont && !kvs.dir.empty()) {
      // SSD tier. M-RoPE requests: placeholder ids are pixel-agnostic, so
      // the vision tower, grids and patch-bytes hash are folded into the
      // page-key seed; a different image is simply a cache miss. A
      // checkpoint saved with the MTP layer in lockstep restores it too.
      const bool is_mrope = !g.mrope_grids.empty();
      const uint64_t req_ih = is_mrope ? fnv1a_patches(vpatches) : 0;
      auto ck = kvsnap::match(g.ids, kvsnap::seed_for(is_mrope, req_ih, g.mrope_grids),
                              kvsnap::g_fp);  // + the text prefix of a vision prompt
      bool ck_mtp = false;
      if (ck) {
        if (kvsnap::restore(m, ck, g.ids, hist, &ck_mtp)) {  // hist := its tokens
          mcp = hist.size();
          cont = true;
          n_cached = (int)mcp;
          mtp_live = ck_mtp;
        } else {
          hist.clear();  // live state undefined after a failed restore
        }
      }
    }
    if (!cont) m.reset_state();
    // Ngram proposals are request-local. Clear learned suffixes so a
    // previous request cannot collide with this prompt's hash history.
    if (g.drafter == 3 || g.drafter == 4) m.ngram.reset();
    // Vision requests expand their grids in-engine (validated against the
    // prompt's image token runs); plain requests drop stale mrope state
    // (a cont turn skips reset_state).
    if (!g.mrope_grids.empty()) {
      if (!m.set_mrope(g.ids, g.mrope_grids)) {
        fprintf(stderr, "vision: req %lld rejected: grids do not cover "
                "the image token runs\n", (long long)g.req);
        finish(err_line());
        return;
      }
      if (g.vimg > 0 &&
          !m.vision_embeds(g.ids, g.mrope_grids, vpatches, n_cached)) {
        finish(err_line());
        return;
      }
      vpatches.clear();
      vpatches.shrink_to_fit();  // ~50 MB/image: release before decode
    } else {
      m.clear_mrope();
    }
    std::unordered_set<int> eos(g.eos.begin(), g.eos.end());
    // CKPT tokens (e.g. <tool_call>, </think>): pause mid-decode right before
    // one commits and checkpoint that position (rckpt), so the next turn --
    // whose token-cache splice can only cut right after such an added token --
    // falls back a few tokens instead of to the previous prompt-end cut.
    // GDEC_CKPT_TOKENS=0 disables; eos membership wins over a ckpt request.
    std::unordered_set<int> ckpt_toks(g.ckpt.begin(), g.ckpt.end());
    for (int e : g.eos) ckpt_toks.erase(e);
    if (!rckpt::enabled()) ckpt_toks.clear();
    {
      const char* e = getenv("GDEC_CKPT_TOKENS");
      if (e && !atoi(e)) ckpt_toks.clear();
    }
    HostSampler smp;
    std::vector<float> lbuf;
    if (g.sample) {
      smp.temp = g.temp;
      smp.top_p = g.top_p;
      smp.min_p = g.min_p;
      smp.top_k = g.top_k;
      smp.rng = g.seed;
      smp.presence = g.presence;
      smp.frequency = g.frequency;
      smp.bias = g.bias;
      // penalties count GENERATED tokens only: hist starts empty and
      // sample() records each emitted token
    }
    auto t0 = std::chrono::steady_clock::now();
    int cur;
    float cur_lp = 0.0f;
    // MTP speculation is available for greedy and rejection-sampled
    // requests when its KV can be made complete: a fresh prefill, or a
    // restore (rckpt/kvsnap) of a state saved with the MTP layer live.
    // GDEC_SPEC_GAMMA 覆盖；未设时按模式自选：greedy 4（09-28 重扫 γ=4：MTP 8K
    // +6%/32K +9%，chain-greedy +5.6%/+11.5%），采样 3（拒绝采样验收率低，
    // 深链不划算：8K 三种子 γ=3 46.7 vs γ=4 44.8 tok/s，32K 持平）。
    // 09-29 起采样 auto = 自适应 γ（spec_gamma 传 0，见 Model::GammaCtl 两状态版；
    // tools/gamma_sample_check.sh 18 样本：真实长文 1.004× γ3，代码/重复文本 1.040×），
    // GDEC_SPEC_ADAPT=0 退回固定 3。greedy auto 固定 4：固定轨迹成对比较
    // （tools/gamma_force_check.sh）里自适应与 γ4 相差 ±2% 以内，没有可拿的收益，
    // 固定 γ 还让 greedy 输出不随控制器状态变化（gamma_real_check 里的 0.92 是
    // 换 γ 导致轨迹分叉的噪声）；GDEC_SPEC_ADAPT_GREEDY=1 让 greedy 也走自适应（试验用）。
    static const char* sg_env = getenv("GDEC_SPEC_GAMMA");
    static const bool sg_adapt = [] {
      const char* e = getenv("GDEC_SPEC_ADAPT");
      return !e || e[0] != '0';
    }();
    static const bool sg_adapt_greedy = [] {
      const char* e = getenv("GDEC_SPEC_ADAPT_GREEDY");
      return e && e[0] == '1';
    }();
    const int spec_gamma =
        sg_env ? std::max(1, std::min(8, atoi(sg_env)))
        : g.sample ? (sg_adapt ? 0 : 3)
                   : (sg_adapt_greedy ? 0 : 4);
    if (!sg_env) {  // 让 auto 默认在 serve 日志里可观测（每模式只打一次）
      static bool said[2] = {false, false};
      if (!said[g.sample]) {
        said[g.sample] = true;
        if (spec_gamma == 0)
          fprintf(stderr, "[gamma] GDEC_SPEC_GAMMA 未设：%s 请求自适应 gamma（起点 %d）\n",
                  g.sample ? "采样" : "greedy", g.sample ? 3 : 4);
        else
          fprintf(stderr, "[gamma] GDEC_SPEC_GAMMA 未设：%s 请求默认 gamma=%d\n",
                  g.sample ? "采样" : "greedy", spec_gamma);
      }
    }
    if (g.drafter == 1 && !m.mtp_avail) {
      finish(err_line());
      return;
    }
    const bool use_ngram = g.drafter == 3 && !g.sample;
    // Chain mode (llama.cpp-style fallback): ngram drafts every round it
    // can, MTP takes the rounds where the table has nothing. Sampled
    // requests run spec_loop_chain_sample (ngram rounds re-draw from the
    // target distribution; GDEC_NOSPEC_SAMPLE forces plain serial, same
    // as use_spec). The MTP leg requires a complete MTP KV: a fresh
    // prefill always has one; a cont/restored turn only if the previous
    // request (or the restored checkpoint) left MTP live.
    const bool use_chain = g.drafter == 4 &&
                           (!g.sample ||
                            getenv("GDEC_NOSPEC_SAMPLE") == nullptr);
    const bool chain_mtp = use_chain && m.mtp_avail &&
                           (!cont || mtp_live) &&
                           getenv("GDEC_NOSPEC") == nullptr;
    const bool use_spec = !use_ngram && !use_chain && m.mtp_avail &&
                          g.drafter != 0 && g.drafter != 3 &&
                          g.drafter != 4 &&
                          (!cont || mtp_live) &&
                          (!g.sample ||
                           getenv("GDEC_NOSPEC_SAMPLE") == nullptr) &&
                          getenv("GDEC_NOSPEC") == nullptr;
    // Tail-only initialization is an explicit serve-only cold experiment.
    // Do not silently apply it to checkpoint, dense, concurrent, chain or
    // multimodal paths that this candidate has not validated.
    const int tail_requested = GpuModel::mtp_prefill_tail_tokens();
    if (tail_requested > 0) {
      const char* kv_only = getenv("GDEC_MTP_INGEST_KV_ONLY");
      const char* why = nullptr;
      if (mtp_tail_warm_recompute) why = "previous-tail-warm-full-recompute";
      else if (cont) why = "warm-or-checkpoint";
      else if (rckpt::enabled() || !kvs.dir.empty()) why = "checkpoint-cache-enabled";
      else if (!use_spec) why = "not-pure-mtp";
      else if (m.nslots != 1) why = "multiple-slots";
      else if (m.qsa_dense) why = "dense-qsa";
      else if (!kv_only || kv_only[0] != '1') why = "kv-only-required";
      else if (m.mrope_active_) why = "multimodal";
      else if (!m.mtp_start_tail((int)g.ids.size())) why = "short-or-unaligned-chunks";
      if (why)
        fprintf(stderr, "[mtp-tail] full-prefill fallback requested=%d reason=%s\n",
                tail_requested, why);
    }
    m.last_spec_rounds = m.last_spec_commit = m.last_spec_rollbacks = 0;
    // Prompt ingest. A failure here (or a KvOverflow anywhere below) lands
    // in the catch at the end: the slot is reset, the client gets D error.
    if (use_spec || chain_mtp) {
      m.mtp_tap_capture = true;  // prefill_batch ingests MTP per chunk
      if (cont) {
        // Boundary: MTP position mcp-1 pairs the live d_R (stream at
        // the last ingested position) with the first new token.
        std::vector<int> bt{g.ids[mcp]};
        m.mtp_ingest_b(m.d_R, bt, 1, (int)mcp - 1);
      }
    }
    // Frontend-hinted snapshot points (SNAPS/SNAP/SNAP2) that fall
    // inside the uncached range: pause the prefill there, checkpoint,
    // resume. The next turn re-renders history as TEXT whose ids match
    // the prompt only up to these boundaries (the assistant opener and
    // generated text retokenize differently), so they are the cuts
    // that hit. Checkpoints go to the RAM tier (rckpt) and are captured
    // for the SSD tier (kvsnap); the SSD captures are committed at the end
    // of the turn together with the final state, where only the pages no
    // cached file holds yet are written (content-addressed, shared).
    std::vector<size_t> cuts;
    // A full recompute starts at zero; its old LCP must not filter out
    // restart points in the newly ingested prefix.
    const size_t prefill_base = cont ? mcp : 0;
    // Keep one chunk-aligned restart point for a retry of the same prompt.
    // A prompt-end checkpoint cannot itself be matched (no saved logits).
    // Alignment preserves the ordinary bulk prefill chunk boundaries; the
    // cached tail is recomputed through the usual path, including GDN/MTP.
    const char* retry_ckpt = getenv("GDEC_RETRY_CHECKPOINT");
    if (rckpt::enabled() && retry_ckpt && atoi(retry_ckpt) != 0 &&
        g.ids.size() > 8192) {
      const char* chunk_env = getenv("GDEC_PREFILL_CHUNK");
      const size_t chunk = chunk_env ? (size_t)std::max(1, atoi(chunk_env)) : 8192;
      const size_t cut = ((g.ids.size() - 1) / chunk) * chunk;
      if (cut > prefill_base && cut >= 4096) cuts.push_back(cut);
    }
    if (!kvs.dir.empty() || rckpt::enabled()) {
      const size_t first_boundary = cuts.size();  // keep any chunk-aligned retry checkpoint
      for (size_t cc : g.snaps)
        if (cc > prefill_base && cc < g.ids.size() && cc >= kvs.min_tokens)
          cuts.push_back(cc);
      for (size_t cc : {g.snap2, g.snap})
        if (cc > prefill_base && cc < g.ids.size() && cc >= kvs.min_tokens)
          cuts.push_back(cc);
      if (kvs.dir.empty() && m.nslots > 1 && cuts.size() > first_boundary + 1) {
        // The RAM cache is shared: keep the latest message boundary for this turn.
        cuts[first_boundary] = *std::max_element(cuts.begin() + first_boundary, cuts.end());
        cuts.resize(first_boundary + 1);
      }
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    if (!cont) hist.clear();
    size_t done_upto = cont ? mcp : 0;
    // Arm the 1s prefill progress reporter for the prompt ingest only
    // (spec-verify batches never see it armed). prog_base accumulates
    // across the kvsnap cut segments inside prefill_chunk.
    m.prog_total = (int)(g.ids.size() - done_upto);
    m.prog_base = 0;
    m.prog_last_est = 0;
    m.prog_req = g.req;
    m.prog_t0 = m.prog_last = std::chrono::steady_clock::now();
    const int64_t progress_total = m.prog_total;
    auto progress_last = std::chrono::steady_clock::time_point{};
    auto report_progress = [&](int64_t completed, int64_t estimated, bool done,
                               double elapsed_ms) {
      refresh_kvstat(m, s, 1);
      if (!g.progress) return;
      const auto now = std::chrono::steady_clock::now();
      if (!done && completed != 0 &&
          std::chrono::duration<double>(now - progress_last).count() < 0.25) return;
      progress_last = now;
      char pb[192];
      snprintf(pb, sizeof pb, "P %lld %d %lld %lld %lld %lld %.3f\n",
               (long long)g.req, done ? 1 : 0, (long long)completed,
               (long long)estimated, (long long)progress_total,
               (long long)g.ids.size() - (long long)progress_total, elapsed_ms);
      c.send(pb);
    };
    {
      GpuModel::prefill_progress_sink() = [&](int64_t completed, int64_t estimated) {
        report_progress(completed, estimated, false,
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
      };
      GpuModel::prefill_progress_sink()(0, 0);
    }
    // live spec counters reset per request, or a serial decode after a
    // speculative one would report the previous request's acceptance
    m.live_spec_rounds = m.live_spec_commits = m.live_spec_proposed = 0;
    std::vector<kvsnap::Pending> pend;  // SSD captures, committed at turn end
    const auto pre_ingest_started = std::chrono::steady_clock::now();
    for (size_t cc : cuts) {
      std::vector<int> seg(g.ids.begin() + done_upto, g.ids.begin() + cc);
      cur = m.prefill_batch(seg, (int)done_upto, true, false, &cancel);
      hist.assign(g.ids.begin(), g.ids.begin() + cc);
      // The segment leaves MTP position cc-1 pending (mtp_pos == pos-1,
      // d_R == h_{cc-1}): checkpoint that lockstep state, then pair h_{cc-1}
      // with token cc, which the next segment's ingest would otherwise skip.
      rckpt::save(m, hist, use_spec || chain_mtp);
      if (!kvs.dir.empty()) kvsnap::capture(m, hist, use_spec || chain_mtp, pend);
      if (use_spec || chain_mtp) {
        std::vector<int> bt{g.ids[cc]};
        m.mtp_ingest_b(m.d_R, bt, 1, (int)cc - 1);
      }
      done_upto = cc;
      m.yield_point();  // consistent state between segments
    }
    std::vector<int> seg(g.ids.begin() + done_upto, g.ids.end());
    cur = m.prefill_batch(seg, (int)done_upto, true, false, &cancel);
    const auto pre_ingest_finished = std::chrono::steady_clock::now();
    m.prog_total = 0;
    m.mtp_tap_capture = false;  // decode/verify must not capture taps
    hist = g.ids;  // prompt fully ingested on both paths
    if (m.mtp_tail_begin > 0) {
      if (m.mtp_pos != m.mtp_tail_prompt_end || m.pos != m.mtp_tail_prompt_end + 1)
        throw std::runtime_error("[mtp-tail] incomplete prompt initialization");
      fprintf(stderr, "[mtp-tail] ready valid_rows=[%d,%d) pooled_blocks=[%d,%d)\n",
              m.mtp_tail_begin, m.mtp_pos, m.mtp_tail_begin / 4, m.mtp_pos / 4);
    }
    // Tail state is valid for this request, but is never persisted/restored;
    // the next warm request above forces a full recompute.
    if (use_spec || chain_mtp) mtp_live = true;
    if (g.sample)  // d_logits still holds the last position's logits
      cur = m.sample_serial(smp, lbuf, &cur_lp);
    double pre_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    GpuModel::prefill_progress_sink() = {};
    report_progress(progress_total, progress_total, true, pre_ms);
    if (GpuModel::request_timing_enabled()) {
      const double setup_ms = std::chrono::duration<double, std::milli>(
          pre_ingest_started - t0).count();
      const double ingest_ms = std::chrono::duration<double, std::milli>(
          pre_ingest_finished - pre_ingest_started).count();
      fprintf(stderr, "[request-prefill-wall] req=%lld prompt=%zu cached=%zu "
                      "setup_ms=%.3f ingest_ms=%.3f first_token_ms=%.3f total_ms=%.3f\n",
              (long long)g.req, g.ids.size(), cont ? mcp : (size_t)0,
              setup_ms, ingest_ms, pre_ms - setup_ms - ingest_ms, pre_ms);
    }
    // Phase 1: snapshot only at end-of-turn. This removes the first-token
    // stall while the full asynchronous capture path is being designed.
    // prompt-end RAM checkpoint (cheap, deduped)
    rckpt::save(m, hist, use_spec || chain_mtp);
    auto d0 = std::chrono::steady_clock::now();
    int ngen = 0;
    bool dead = false;
    std::string reason = "length";
    // 1s-cadence decode stats (2026-09-13): instantaneous + average t/s,
    // with the live MTP acceptance the spec loops bump every round.
    // committed drafts = commits - rounds (each round also emits the
    // verify/bonus token), acceptance = committed / proposed.
    auto dl_t0 = std::chrono::steady_clock::now();
    auto dl_last = dl_t0;
    int dl_last_ngen = 0;
    auto dl_tick = [&]() {
      auto now = std::chrono::steady_clock::now();
      double iv = std::chrono::duration<double>(now - dl_last).count();
      if (iv < 1.0) return;
      double el = std::chrono::duration<double>(now - dl_t0).count();
      if (m.live_spec_rounds > 0) {
        int acc_n = std::max(0, m.live_spec_commits - m.live_spec_rounds);
        fprintf(stderr,
                "%s req %lld | n_decoded = %d | t = %.0f s | tg = %.1f "
                "tok/s (avg %.1f) | accept %.1f%% (%d/%d)\n",
                log_ts(), (long long)g.req, ngen, el,
                (ngen - dl_last_ngen) / iv, el > 0 ? ngen / el : 0.0,
                m.live_spec_proposed
                    ? 100.0 * acc_n / m.live_spec_proposed
                    : 0.0,
                acc_n, m.live_spec_proposed);
      } else {
        fprintf(stderr,
                "%s req %lld | n_decoded = %d | t = %.0f s | tg = %.1f "
                "tok/s (avg %.1f)\n",
                log_ts(), (long long)g.req, ngen, el,
                (ngen - dl_last_ngen) / iv, el > 0 ? ngen / el : 0.0);
      }
      dl_last = now;
      dl_last_ngen = ngen;
    };
    // Token line; the X verb (reader thread) raises `cancel`.
    auto send_tok = [&](int tok, bool with_lp, float lp) -> bool {
      char tb[96];
      int tl = with_lp ? snprintf(tb, sizeof tb, "T %lld %d %.6f\n",
                                  (long long)g.req, tok, (double)lp)
                       : snprintf(tb, sizeof tb, "T %lld %d\n",
                                  (long long)g.req, tok);
      if (!c.send(std::string(tb, tl))) {
        dead = true;
        return false;
      }
      ngen++;
      return true;
    };
    // CKPT pause/resume. The emit lambdas below return false on a ckpt token
    // BEFORE sending it; the spec loops roll the round back to exclude it
    // (their eos semantics), leaving the trunk/MTP state exactly at that
    // token's position. ckpt_pause checkpoints that position (the next turn's
    // token-cache splice can only cut right after such an added token, so
    // without this a retokenization mismatch inside a tool call re-prefills
    // from the previous prompt-end cut), then ingests the token serially --
    // MTP boundary pairing first, while d_R is still h_{pos-1} -- and the
    // caller re-enters the loop. The loops reset their spec counters at
    // entry, so they are accumulated across pauses and written back.
    int pause_tok = -1;
    float pause_lp = 0.0f;
    int spec_r = 0, spec_c = 0, spec_p = 0;
    auto ckpt_pause = [&](bool mtp_ok) -> bool {
      hist.assign(m.chist.begin(), m.chist.end());
      if (rckpt::save(m, hist, mtp_ok && mtp_live))
        fprintf(stderr, "%s ckpt: saved %zu tokens (before token %d, req %lld)\n",
                log_ts(), hist.size(), pause_tok, (long long)g.req);
      if (!send_tok(pause_tok, g.sample && g.logprobs, pause_lp)) return false;
      if (g.sample) smp.remember(pause_tok);  // the loop's sampler view is gone
      dl_tick();
      if (mtp_ok && mtp_live) {
        std::vector<int> bt{pause_tok};
        m.mtp_ingest_b(m.d_R, bt, 1, (int)hist.size() - 1);
      }
      cur = m.forward(pause_tok);
      hist.push_back(pause_tok);
      if (g.sample) cur = m.sample_serial(smp, lbuf, &cur_lp);
      m.yield_point();
      if (eos.count(cur)) {
        reason = "done";
        return false;
      }
      if (ngen >= g.max_tokens) {  // pause_tok hit the budget: cur unsent
        reason = "length";
        return false;
      }
      // spec-loop entry invariant: cur is already streamed, not yet ingested.
      if (!send_tok(cur, g.sample && g.logprobs, cur_lp)) return false;
      return true;
    };
    if (use_ngram || use_chain) {
      // chain with a live MTP keeps it live (the loop patches its KV
      // every ngram round); pure/degraded ngram is trunk-only decode and
      // invalidates the previous MTP state.
      const bool chain = use_chain && chain_mtp;
      if (!chain) mtp_live = false;
      if (!m.ple_on) m.chist.assign(g.ids.begin(), g.ids.end());
      if (eos.count(cur)) {
        reason = "done";
      } else {
        send_tok(cur, g.sample && g.logprobs, cur_lp);
      }
      auto emit_ng = [&](int tok) -> bool {
        if (ngen >= g.max_tokens) return false;
        if (eos.count(tok)) { reason = "done"; return false; }
        if (ckpt_toks.count(tok)) { pause_tok = tok; pause_lp = 0.0f; return false; }
        if (!send_tok(tok, false, 0.0f)) return false;
        dl_tick();
        return !cancel;
      };
      auto emit_ng_smp = [&](int tok, float lp) -> bool {
        if (ngen >= g.max_tokens) return false;
        if (eos.count(tok)) { reason = "done"; return false; }
        if (ckpt_toks.count(tok)) { pause_tok = tok; pause_lp = lp; return false; }
        if (!send_tok(tok, g.logprobs, lp)) return false;
        dl_tick();
        return !cancel;
      };
      if (!dead && !eos.count(cur)) {
        for (;;) {
          pause_tok = -1;
          if (g.sample)
            m.spec_loop_chain_sample(cur, g.max_tokens - 1, spec_gamma, smp,
                                     chain_mtp, emit_ng_smp);
          else if (chain) m.spec_loop_chain(cur, g.max_tokens - 1, spec_gamma, emit_ng);
          else m.spec_loop_ngram(cur, g.max_tokens - 1, m.ngram.n_max, emit_ng);
          spec_r += m.last_spec_rounds;
          spec_c += m.last_spec_commit;
          spec_p += m.last_spec_proposed;
          if (pause_tok < 0 || dead || cancel || reason == "done") break;
          if (!ckpt_pause(chain)) break;
        }
        m.last_spec_rounds = spec_r;
        m.last_spec_commit = spec_c;
        m.last_spec_proposed = spec_p;
      }
      hist.assign(m.chist.begin(), m.chist.end());
    } else if (use_spec) {
      // Stream each token as the spec loop commits it. eos/cancel/length
      // return false, rolling the round back so trunk and MTP stop at the
      // last token actually sent to the client.
      if (eos.count(cur)) {
        reason = "done";
      } else if (send_tok(cur, g.sample && g.logprobs, cur_lp)) {
        for (;;) {
          pause_tok = -1;
          if (g.sample) {
            auto emit = [&](int tok, float lp) -> bool {
              if (ngen >= g.max_tokens) return false;
              if (eos.count(tok)) {
                reason = "done";
                return false;
              }
              if (ckpt_toks.count(tok)) { pause_tok = tok; pause_lp = lp; return false; }
              if (!send_tok(tok, g.logprobs, lp)) return false;
              dl_tick();
              return !cancel;
            };
            m.spec_loop_sample(cur, g.max_tokens - 1, spec_gamma, smp, emit);
          } else {
            auto emit = [&](int tok) -> bool {
              if (ngen >= g.max_tokens) return false;
              if (eos.count(tok)) {
                reason = "done";
                return false;
              }
              if (ckpt_toks.count(tok)) { pause_tok = tok; pause_lp = 0.0f; return false; }
              if (!send_tok(tok, false, 0.0f)) return false;
              dl_tick();
              return !cancel;
            };
            m.spec_loop(cur, g.max_tokens - 1, spec_gamma, emit);
          }
          spec_r += m.last_spec_rounds;
          spec_c += m.last_spec_commit;
          spec_p += m.last_spec_proposed;
          if (pause_tok < 0 || dead || cancel || reason == "done") break;
          if (!ckpt_pause(true)) break;
        }
        m.last_spec_rounds = spec_r;
        m.last_spec_commit = spec_c;
        m.last_spec_proposed = spec_p;
        // Trunk ingested exactly chist tokens; hist must match for the
        // next turn's KV-reuse prefix check.
        hist.assign(m.chist.begin(), m.chist.end());
      }
    } else {
      mtp_live = false;  // plain decode leaves the MTP layer stale
    }
    if (!use_spec && !use_ngram && !use_chain)
      for (int i = 0; i < g.max_tokens; i++) {
        if (eos.count(cur)) {
          reason = "done";
          break;
        }
        if (!send_tok(cur, g.logprobs, cur_lp)) break;
        if (i + 1 < g.max_tokens) {
          int fed = cur;  // the token forward() ingests (pre-sampling)
          cur = m.forward(fed);
          hist.push_back(fed);
          // Serial decode advances one token at a time: checkpoint right
          // after a ckpt token (mtp is stale on this path).
          if (!ckpt_toks.empty() && ckpt_toks.count(fed) &&
              rckpt::save(m, hist, false))
            fprintf(stderr, "%s ckpt: saved %zu tokens (after token %d, req %lld)\n",
                    log_ts(), hist.size(), fed, (long long)g.req);
          if (g.sample) cur = m.sample_serial(smp, lbuf, &cur_lp);
        }
        dl_tick();
        if (cancel) break;
        refresh_kvstat(m, s, 2);
        m.yield_point();
      }
    if (dead) {  // client gone: no D line, no end-of-turn snapshot
      c.in_flight = false;
      sock_shutdown(c.fd);
      return;
    }
    double dec_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - d0)
                        .count();
    if (cancel)
      snprintf(db, sizeof db, "D %lld cancel 0 0 0.0 0.0\n", (long long)g.req);
    else if ((use_spec || use_ngram || use_chain) && m.last_spec_rounds > 0)
      snprintf(db, sizeof db,
               "D %lld %s %zu %d %.1f %.1f %d %d %d %d %d\n",
               (long long)g.req, reason.c_str(), g.ids.size(), ngen, pre_ms,
               ngen > 1 ? dec_ms : 0.0,
               use_chain ? (chain_mtp ? 4 : 3) : (use_ngram ? 3 : 1),
               m.last_spec_rounds,
               m.last_spec_commit, n_cached, m.last_spec_proposed);
    else
      // trailing "0 0 0 <n_cached> 0": drafter/rounds/commit placeholders
      // so n_cached lands in the protocol's cache column (parts[10]);
      // the last 0 is the proposed-drafts column (parts[11])
      snprintf(db, sizeof db, "D %lld %s %zu %d %.1f %.1f 0 0 0 %d 0\n",
               (long long)g.req, reason.c_str(), g.ids.size(), ngen, pre_ms,
               ngen > 1 ? dec_ms : 0.0, n_cached);
    finish(db);
    {
      // llama.cpp-style per-request timing block (human-facing; the wire
      // D line above stays the machine-readable record).
      size_t n_proc =
          g.ids.size() - (n_cached > 0 ? (size_t)n_cached : 0);
      fprintf(stderr,
              "%s req %lld | prompt eval = %.1f ms / %zu tokens "
              "(%.2f ms/token, %.1f tok/s)%s\n",
              log_ts(), (long long)g.req, pre_ms, n_proc,
              n_proc ? pre_ms / n_proc : 0.0,
              pre_ms > 0 ? n_proc / (pre_ms / 1000.0) : 0.0,
              n_cached ? " | cached" : "");
      if (ngen > 0)
        fprintf(stderr,
                "%s req %lld | decode eval = %.1f ms / %d tokens "
                "(%.2f ms/token, %.1f tok/s) | %s\n",
                log_ts(), (long long)g.req, dec_ms, ngen,
                dec_ms > 0 ? dec_ms / ngen : 0.0,
                dec_ms > 0 ? ngen / (dec_ms / 1000.0) : 0.0,
                cancel ? "cancel" : reason.c_str());
      else
        fprintf(stderr, "%s req %lld | decode eval = no tokens | %s\n",
                log_ts(), (long long)g.req,
                cancel ? "cancel" : reason.c_str());
      if ((use_spec || use_ngram || use_chain) && m.last_spec_rounds > 0) {
        int acc_n = std::max(0, m.last_spec_commit - m.last_spec_rounds);
        fprintf(stderr,
                "%s req %lld | draft acceptance = %.3f (%d accepted / %d "
                "proposed), mean len = %.2f, drafter %s\n",
                log_ts(), (long long)g.req,
                m.last_spec_proposed
                    ? (double)acc_n / m.last_spec_proposed
                    : 0.0,
                acc_n, m.last_spec_proposed,
                m.last_spec_rounds
                    ? (double)m.last_spec_commit / m.last_spec_rounds
                    : 0.0,
                use_chain ? (chain_mtp ? "chain" : "ngram")
                          : (use_ngram ? "ngram" : "mtp"));
      }
    }
    // SSD prompt cache: capture the end-of-turn state, then commit it with
    // the cut captures (new pages + MTP sections + checkpoints go to the
    // background writer). Cancelled turns are valid too -- hist tracks
    // exactly the ingested tokens. The MTP layer is saved only when live.
    if (kvs.dir.empty() && m.nslots > 1 && m.kv_paged && rckpt::enabled())
      rckpt::save(m, hist, mtp_live);
    if (!kvs.dir.empty()) {
      if (hist.size() >= kvs.min_tokens) kvsnap::capture(m, hist, mtp_live, pend);
      kvsnap::commit(m, hist, pend);
    }
  } catch (const ReqCancelled& e) {
    fprintf(stderr, "%s serve: req %lld %s\n", log_ts(), (long long)g.req,
            e.what());
    m.prog_total = 0;
    m.mtp_tap_capture = m.spec_snap = m.ngram_verify_active = false;
    m.reset_state();
    hist.clear();
    mtp_live = false;
    snprintf(db, sizeof db, "D %lld cancel 0 0 0.0 0.0\n", (long long)g.req);
    finish(db);
  } catch (const std::exception& e) {
    // prefill/decode failure, or KvOverflow (pool exhausted by concurrent
    // requests: this one is the later): the partial state is unknown, so
    // drop it (returning the slot's pages to the pool) and fail the request
    fprintf(stderr, "%s serve: req %lld failed: %s\n", log_ts(),
            (long long)g.req, e.what());
    m.prog_total = 0;
    m.mtp_tap_capture = m.spec_snap = m.ngram_verify_active = false;
    m.reset_state();
    hist.clear();
    mtp_live = false;
    finish(err_line());
  }
}

// Connection reader: control verbs inline, GEN handed to a worker thread.
static void conn_main(GpuModel& m, sockfd_t cfd, const kvsnap::Cfg& kvs) {
  Conn c;
  c.fd = cfd;
  c.id = ++g_conn_id;
  LineBuf lb{cfd, {}};
  std::thread worker;
  std::string line;
  bool alive = true;
  int bad_lines = 0;  // unrecognized lines seen on this connection
  while (alive && lb.readline(line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    std::string verb;
    ss >> verb;
    if (verb == "PING") {
      alive = c.send("PONG\n");
    } else if (verb == "INFO") {
      char ib[160];
      // fields: mtp draft_head ctx spec_rows default drafter_weights dflash2
      //         cache_mb cache_align kv_slots slot_ctx cache_mode sampling
      //         kv_pool_tokens
      // The default drafter is the chain (ngram first, MTP fallback) unless
      // GDEC_DRAFTER overrides; draft_head is a separate shortlist readout
      // and is not part of this checkpoint. kv_slots: concurrent sequences.
      // kv_pool_tokens: KV total shared by all slots (paged mode); without
      // paging each sequence owns slot_ctx, so report nslots * slot_ctx.
      const long long kv_pool_tokens =
          m.kv_paged ? (long long)m.kv_pool_pages * KV_PAGE
                     : (long long)m.nslots * m.maxctx;
      snprintf(ib, sizeof ib, "I %d 0 %d 8 %d %d 0 0 0 %d %d 1 1 %lld\n",
               m.mtp_avail ? 1 : 0, m.maxctx,
               env_default_drafter() >= 0 ? env_default_drafter()
                                          : (m.mtp_avail ? 1 : 0),
               m.mtp_avail ? 1 : 0, m.nslots, m.maxctx, kv_pool_tokens);
      alive = c.send(ib);
    } else if (verb == "KVSTAT") {
      alive = c.send("KV " + kvstat::to_json(kvstat::snapshot()) + "\n");
    } else if (verb == "MEM") {
      EngineMemStats ms = memstats_snapshot();
      char mb[512];
      // M version device_cur device_peak registered_cur pinned_cur
      //   pinned_peak committed_cur hip_free hip_total hip_delta rss locked
      snprintf(mb, sizeof mb,
               "M 1 %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
               (unsigned long long)ms.device_current,
               (unsigned long long)ms.device_peak,
               (unsigned long long)ms.registered_current,
               (unsigned long long)ms.pinned_current,
               (unsigned long long)ms.pinned_peak,
               (unsigned long long)ms.committed_current,
               (unsigned long long)ms.hip_free,
               (unsigned long long)ms.hip_total,
               (unsigned long long)ms.hip_used_since_start,
               (unsigned long long)ms.process_rss,
               (unsigned long long)ms.process_locked);
      alive = c.send(mb);
    } else if (verb == "KVSYNC") {
      // wait until every in-flight turn committed and the SSD writer is
      // idle (tests/ops); replies "K <ckpts> <pages> <mtp> <bytes>"
      alive = c.send(kvs.dir.empty() ? std::string("K 0 0 0 0\n") : kvsnap::sync_line());
    } else if (verb == "X") {
      int64_t req = 0;
      ss >> req;
      if (c.in_flight && req == c.req) {
        c.cancel = true;  // the worker ends it with its own D cancel line
      } else {
        char db[96];
        snprintf(db, sizeof db, "D %lld cancel 0 0 0.0 0.0\n", (long long)req);
        alive = c.send(db);
      }
    } else if (verb == "GEN") {
      GenReq g = parse_gen(ss);
      bool rejected =
          g.reject || (int)g.ids.size() + g.max_tokens > m.maxctx;
      if (rejected) {
        const char* why = !g.reject ? "prompt + max_tokens exceeds maxctx"
                          : g.reject_why ? g.reject_why
                                         : "malformed or unsupported GEN line";
        fprintf(stderr, "%s serve: req %lld rejected before dispatch: %s "
                "(ids %zu, max_tokens %d, maxctx %d, vimg %d)\n",
                log_ts(), (long long)g.req, why, g.ids.size(), g.max_tokens,
                m.maxctx, g.vimg);
      }
      // VIMG binary frames follow the GEN line immediately and must be
      // drained before ANY reply path — rejects included — or their bytes
      // desync the line protocol: leftover frame bytes are then misread as
      // protocol lines and silently swallow every later GEN on this
      // connection. parse_gen keeps the parsed VIMG count even for lines it
      // rejects, so the drain still knows how many frames to consume; a
      // rejected request drains into a scratch buffer (its pixels are never
      // used). 120 s ceiling on the bulk transfer (~50 MB per 1080p image
      // over loopback is sub-second; the ceiling only guards against a
      // stalled client wedging this connection).
      std::vector<std::vector<float>> vpatches;
      if (g.vimg > 0) {
        bool ok = true;
        uint64_t used_patches = 0;
        sock_rcvtimeo(cfd, 120);
        if (!rejected) vpatches.resize(g.vimg);
        for (int i = 0; i < g.vimg && ok; i++) {
          struct {
            uint32_t magic, P;
            uint64_t nbytes;
          } fh;
          ok = lb.read_full(&fh, sizeof fh) && fh.magic == 0x56494D31u &&
               fh.P > 0 && fh.P <= 65536 &&
               fh.nbytes == (uint64_t)fh.P * 1536 * 4;
          if (!ok) break;
          if (!rejected && !gdec_vision_limits::admit_patches(fh.P, &used_patches)) {
            rejected = true;
            fprintf(stderr, "%s vision: req %lld rejected: total patch budget "
                    "exceeded (maximum %llu patches)\n", log_ts(),
                    (long long)g.req,
                    (unsigned long long)gdec_vision_limits::kMaxPatches);
            // Free accepted frames, then drain this and all remaining frames
            // before replying so the connection remains reusable.
            std::vector<std::vector<float>>().swap(vpatches);
          }
          if (rejected) {
            char scratch[65536];
            uint64_t left = fh.nbytes;
            while (left > 0 && ok) {
              const size_t chunk =
                  (size_t)std::min<uint64_t>(left, sizeof scratch);
              ok = lb.read_full(scratch, chunk);
              left -= chunk;
            }
          } else {
            vpatches[i].resize((size_t)fh.P * 1536);
            ok = lb.read_full(vpatches[i].data(), fh.nbytes);
          }
        }
        sock_rcvtimeo(cfd, 0);
        if (!ok) {
          fprintf(stderr, "vision: frame read failed for req %lld "
                  "(timeout/short/garbled); dropping the connection\n",
                  (long long)g.req);
          char db[128];
          snprintf(db, sizeof db, "D %lld error %zu 0 0 0\n",
                   (long long)g.req, g.ids.size());
          c.send(db);
          break;  // protocol desync: cannot trust anything after this
        }
      }
      if (rejected) {
        char db[128];
        snprintf(db, sizeof db, "D %lld error %zu 0 0 0\n", (long long)g.req,
                 g.ids.size());
        alive = c.send(db);
        if (g.reject && g.vimg <= 0) {
          // The line failed before the VIMG token was parsed, so the frame
          // count is unknown and any frames the client did send cannot be
          // drained. Closing the connection is the only safe resync.
          fprintf(stderr, "%s serve: conn %llu: closing after an "
                  "undrainable rejected GEN\n", log_ts(),
                  (unsigned long long)c.id);
          break;
        }
        continue;
      }
      if (c.in_flight) {  // one GEN at a time per connection
        fprintf(stderr, "serve: req %lld rejected: another GEN is in flight "
                "on this connection\n", (long long)g.req);
        char db[128];
        snprintf(db, sizeof db, "D %lld error %zu 0 0 0\n", (long long)g.req,
                 g.ids.size());
        alive = c.send(db);
        continue;
      }
      if (worker.joinable()) worker.join();  // previous request's post-D tail
      c.cancel = false;
      c.req = g.req;
      c.in_flight = true;
      worker = std::thread(gen_one, std::ref(m), std::ref(c), std::move(g),
                           std::move(vpatches), std::cref(kvs));
    } else {
      // Not a protocol verb: foreign garbage, or binary frame bytes misread
      // as lines after a stream desync. Legit clients never send any, so a
      // flood means this byte stream can no longer be trusted: close the
      // connection and let the client reconnect resynced, instead of
      // silently swallowing everything that follows (a connection wedged
      // that way looks idle but drops every GEN).
      if (++bad_lines == 4 || bad_lines == 64)
        fprintf(stderr, "%s serve: conn %llu: %d unrecognized lines "
                "(desynced stream?)%s\n", log_ts(), (unsigned long long)c.id,
                bad_lines, bad_lines >= 64 ? "; closing the connection" : "");
      if (bad_lines >= 64) break;
    }
  }
  c.cancel = true;  // disconnect cancels the request in flight
  if (worker.joinable()) worker.join();
  {  // its slots become the first LRU victims (live conversations keep theirs)
    std::lock_guard<std::mutex> lk(g_sm);
    for (Slot& s : g_slots)
      if (s.owner == c.id) s.owner = 0;
  }
  sock_close(cfd);
  fprintf(stderr, "%s serve: client disconnected\n", log_ts());
}

static int run(GpuModel& m, const std::string& host, int port) {
  if (!kv_admission_decode_cap(getenv("GDEC_KV_RESERVE_DECODE"), g_reserve_decode)) {
    fprintf(stderr, "serve: GDEC_KV_RESERVE_DECODE must be an integer from 0 to %d\n",
            INT_MAX);
    return 2;
  }
#ifndef _WIN32
  signal(SIGPIPE, SIG_IGN);
#endif
  sockaddr_in addr{};
  if (!engine_net::address(host, port, &addr)) {
    fprintf(stderr, "serve: invalid IPv4 listen address %s:%d\n", host.c_str(), port);
    return 1;
  }
  sockfd_t lfd = sock_tcp();
  if (lfd < 0) {
    fprintf(stderr, "serve: socket failed: %s\n", sock_strerror(sock_errno()));
    return 1;
  }
  int one = 1;
  setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof one);
  if (bind(lfd, (sockaddr*)&addr, sizeof addr) || listen(lfd, 16)) {
    fprintf(stderr, "serve: bind/listen failed on %s:%d: %s\n", host.c_str(), port,
            sock_strerror(sock_errno()));
    sock_close(lfd);
    return 1;
  }
  m.slots_init(eff_parallel());
  if (m.nslots > 1) memstats_log("slots");  // per-slot state allocated
  g_slots.assign((size_t)m.nslots, Slot{});
  publish_kvstat_locked(m);
  if (m.nslots > 1) {
    m.kv_starve_fn = &starve;
    m.yield_fn = &yield_hook;
    m.borrow_query_fn = &borrow_query;
    m.borrow_fn = &borrow_turn;
    m.borrow_skip_fn = &borrow_skip;
  }
  fprintf(stderr, "serve: listening on %s:%d (maxctx %d, %d slot%s)\n", host.c_str(), port,
          m.maxctx, m.nslots, m.nslots > 1 ? "s" : "");
  static kvsnap::Cfg kvs;  // read-only once serving; workers share it
  kvs.dir = "data/kvsnap";
  if (const char* v = getenv("GDEC_KVSNAP_DIR")) kvs.dir = v;
  if (const char* v = getenv("GDEC_KVSNAP"))
    if (!strcmp(v, "0")) kvs.dir.clear();
  if (const char* v = getenv("GDEC_KVSNAP_MAX_GB"))
    kvs.cap_bytes = (uint64_t)(atof(v) * 1073741824.0);
  if (!kvs.cap_bytes) kvs.dir.clear();
  if (const char* v = getenv("GDEC_KVSNAP_MIN")) kvs.min_tokens = (size_t)atol(v);
  if (const char* v = getenv("GDEC_KVSNAP_QUEUE_MB"))
    kvs.queue_bytes = (uint64_t)std::max(64.0, atof(v)) << 20;
  if (!kvs.dir.empty()) {
    fprintf(stderr, "kvsnap: dir %s, cap %.1f GB, min %zu tokens\n",
            kvs.dir.c_str(), kvs.cap_bytes / 1073741824.0, kvs.min_tokens);
    kvsnap::init(m, kvs);  // may disable it (dir unusable)
  }
  for (;;) {
    sockfd_t cfd = accept(lfd, nullptr, nullptr);
    if (cfd < 0) continue;
    configure_send_timeout(cfd);
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof one);
    fprintf(stderr, "%s serve: client connected\n", log_ts());
    std::thread(conn_main, std::ref(m), cfd, std::cref(kvs)).detach();
  }
  return 0;
}

}  // namespace serve
