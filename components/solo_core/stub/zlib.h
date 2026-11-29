// The one zlib call Solo's wire code makes (crc32, for call-sign hashes and session keys), for the ESP32-S3 builds:
// ESP-IDF has no zlib. The standard reflected CRC-32 (polynomial 0xEDB88320), as zlib's crc32: crc32(0, Z_NULL, 0) is
// 0, and crc32(c, buf, len) continues c over buf.
#pragma once

#include <cstddef>
#include <cstdint>

typedef unsigned long uLong;
typedef unsigned int uInt;
typedef unsigned char Bytef;
#define Z_NULL nullptr

inline uLong crc32(uLong crc, const Bytef* buf, uInt len) {
    if (buf == nullptr) return 0;
    std::uint32_t c = ~static_cast<std::uint32_t>(crc);
    for (uInt i = 0; i < len; ++i) {
        c ^= buf[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}
