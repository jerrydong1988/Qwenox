// Host-only check of real GGUF file mapping, row layout and arena exclusion.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "../src/gguf_map.h"
#ifdef _WIN32
#include "../src/gpu/arena_file_reads.h"
#endif

static void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

#ifdef _WIN32
static void check_handles(HANDLE mapped, const uint8_t* bytes) {
  LARGE_INTEGER pos{};
  pos.QuadPart = 1;
  char header[3];
  DWORD got = 0;
  require(SetFilePointerEx(mapped, pos, nullptr, FILE_BEGIN) &&
          ReadFile(mapped, header, sizeof(header), &got, nullptr) && got == sizeof(header) &&
          !memcmp(header, bytes + 1, sizeof(header)), "mapping handle must support buffered reads");
  DWORD before, after;
  require(GetProcessHandleCount(GetCurrentProcess(), &before), "handle count");
  {
    ArenaFileReads handles;
    HANDLE direct = handles.for_mapping(mapped);
    require(direct && direct != mapped && direct == handles.for_mapping(mapped), "private reusable direct handle");
    require(!handles.for_mapping(nullptr), "synthetic tensor should use memcpy");
    BY_HANDLE_FILE_INFORMATION a{}, b{};
    require(GetFileInformationByHandle(mapped, &a) && GetFileInformationByHandle(direct, &b) &&
            a.dwVolumeSerialNumber == b.dwVolumeSerialNumber && a.nFileIndexHigh == b.nFileIndexHigh &&
            a.nFileIndexLow == b.nFileIndexLow, "direct upload must use the mapped file object");
  }
  require(GetProcessHandleCount(GetCurrentProcess(), &after) && after == before, "leaked direct handle");
}
#endif

int main(int argc, char** argv) try {
  require(argc == 3 || argc == 4, "usage: ple_table_test file.gguf q5|iq4|reject [file.hgn]");
  gguf::File file;
  file.open(argv[1]);
  hgn::Checkpoint ck;
  const std::string mode = argv[2];
  if (mode == "reject") {
    try { gguf_map::add_ple_table(ck, file); }
    catch (const std::runtime_error&) { puts("PASS rejected unsupported PLE table"); return 0; }
    throw std::runtime_error("unexpected PLE encoding accepted");
  }
  const auto& t = file.at("per_layer_token_embd.weight");
  const bool q5 = mode == "q5";
  require(q5 || mode == "iq4", "invalid encoding argument");
  gguf_map::add_ple_table(ck, file);
  const auto& view = ck.at("layers.1.ple.ngram_embedding.weight");
  require(t.type == (q5 ? gguf::Q5_0 : gguf::IQ4_NL) && t.row_bytes() == (q5 ? 110u : 90u),
          "packed row geometry");
  require(view.data == t.data && view.data_size == t.nbytes && view.ndims == 2 &&
          view.dims[0] == t.rows() && view.dims[1] == 160 &&
          view.dtype == (q5 ? hgn::kPleQ5_0 : hgn::kPleIq4Nl) && hgn::flash_host_only_dtype(view.dtype),
          "expected a borrowed, host-only PLE table");
  if (q5) {
    for (const uint64_t row : {uint64_t(0), t.rows() / 2, t.rows() - 1}) {
      const uint8_t* src = t.data + row * t.row_bytes();
      std::array<float, 160> decoded;
      gguf::dequant_row(t.type, src, decoded.data(), decoded.size());
      for (unsigned i = 0; i < decoded.size(); ++i) {
        const uint8_t* block = src + i / 32 * 22;
        uint16_t scale_bits; memcpy(&scale_bits, block, sizeof(scale_bits));
        const unsigned lane = i % 32;
        const int fifth_bit = (block[2 + lane / 8] >> (lane % 8)) & 1;
        const int nibble = (block[6 + lane % 16] >> (lane < 16 ? 0 : 4)) & 15;
        const float expected = (nibble + 16 * fifth_bit - 16) * hgn::fp16_to_f32(scale_bits);
        require(!memcmp(&decoded[i], &expected, sizeof(float)), "incorrect Q5_0 row dequantization");
      }
    }
  }
#ifdef _WIN32
  if (argc == 4) {
    // Exercise reopening only on the tiny synthetic files, never on a real PLE sidecar.
    check_handles(file.mappings()[0].os_handle, file.mappings()[0].base);
    hgn::Checkpoint hgn(argv[3]);
    check_handles(hgn.mappings()[0].os_handle, hgn.mappings()[0].base);
    hgn.close();
  }
#endif
  printf("PASS %s PLE: %llu rows of %llu bytes\n", mode.c_str(),
         (unsigned long long)t.rows(), (unsigned long long)t.row_bytes());
  return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
