#pragma once

#include <windows.h>
#include <cstdio>
#include <map>

// The loader owns these handles only until its last upload completes. Reopen
// the mapped file object so a replaced pathname cannot redirect an upload.
class ArenaFileReads {
 public:
  ArenaFileReads() = default;
  ArenaFileReads(const ArenaFileReads&) = delete;
  ArenaFileReads& operator=(const ArenaFileReads&) = delete;
  ~ArenaFileReads() {
    for (const auto& entry : handles_)
      if (entry.second != INVALID_HANDLE_VALUE) CloseHandle(entry.second);
  }

  HANDLE for_mapping(HANDLE mapping) {
    if (!mapping) return nullptr;  // synthetic host tensor
    auto entry = handles_.try_emplace(mapping, INVALID_HANDLE_VALUE);
    HANDLE& direct = entry.first->second;
    if (entry.second) {
      direct = ReOpenFile(mapping, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING);
      if (direct == INVALID_HANDLE_VALUE)
        std::fprintf(stderr, "pload: direct read handle unavailable (%lu), using mapped weights\n", GetLastError());
    }
    return direct == INVALID_HANDLE_VALUE ? nullptr : direct;
  }

 private:
  std::map<HANDLE, HANDLE> handles_;
};
