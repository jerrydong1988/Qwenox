#pragma once
#include <string>
namespace api_key {
// Bearer token characters that round-trip through service.conf without shell
// expansion. Empty means authentication is disabled; never log a rejected key.
inline bool valid(const std::string& key) {
    return key.size() <= 256 && key.find_first_not_of(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._~+/=-") == std::string::npos;
}
inline bool equal(const std::string& actual, const std::string& expected) {
    volatile size_t difference = actual.size() ^ expected.size();
    for (size_t i = 0; i < expected.size(); ++i)
        difference |= static_cast<unsigned char>(expected[i]) ^
                      static_cast<unsigned char>(i < actual.size() ? actual[i] : 0);
    return difference == 0;
}
}
