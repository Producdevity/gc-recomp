#include "module_entries.hpp"

#include "starlet/disc/fst.hpp"
#include "starlet/disc/image.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace gcr {

namespace {

std::uint32_t be32(const std::uint8_t* p) { return std::uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

bool ends_with(const std::string& name, const char* suffix) {
    const std::string s(suffix);
    if (name.size() < s.size()) return false;
    return std::equal(s.begin(), s.end(), name.end() - static_cast<std::ptrdiff_t>(s.size()),
                      [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); });
}

constexpr std::uint8_t kRelocAddr32 = 1, kRelocAddr16Lo = 4, kRelocAddr16Hi = 5, kRelocAddr16Ha = 6;
constexpr std::uint8_t kRelocRel24 = 10, kRelocEnd = 203;

} // namespace

bool lz_decompress(const std::uint8_t* data, std::size_t size, std::vector<std::uint8_t>& out) {
    out.clear();
    if (size < 4 || (data[0] != 0x10 && data[0] != 0x11)) return false;
    const bool lz11 = data[0] == 0x11;
    std::size_t length = data[1] | data[2] << 8 | data[3] << 16, p = 4;
    if (length == 0) {
        if (size < 8) return false;
        length = data[4] | data[5] << 8 | data[6] << 16 | std::size_t(data[7]) << 24;
        p = 8;
    }
    out.reserve(length);
    while (out.size() < length) {
        if (p >= size) return false;
        const std::uint8_t flags = data[p++];
        for (int bit = 7; bit >= 0 && out.size() < length; --bit) {
            if (!(flags >> bit & 1)) {
                if (p >= size) return false;
                out.push_back(data[p++]);
                continue;
            }
            if (p + 1 >= size) return false;
            std::size_t count, distance;
            const unsigned kind = data[p] >> 4;
            if (!lz11) {
                count = kind + 3;
                distance = ((data[p] & 0xF) << 8 | data[p + 1]) + 1;
                p += 2;
            } else if (kind == 0) {
                if (p + 2 >= size) return false;
                count = ((data[p] & 0xF) << 4 | data[p + 1] >> 4) + 0x11;
                distance = ((data[p + 1] & 0xF) << 8 | data[p + 2]) + 1;
                p += 3;
            } else if (kind == 1) {
                if (p + 3 >= size) return false;
                count = ((data[p] & 0xF) << 12 | data[p + 1] << 4 | data[p + 2] >> 4) + 0x111;
                distance = ((data[p + 2] & 0xF) << 8 | data[p + 3]) + 1;
                p += 4;
            } else {
                count = kind + 1;
                distance = ((data[p] & 0xF) << 8 | data[p + 1]) + 1;
                p += 2;
            }
            if (distance > out.size()) return false;
            for (; count && out.size() < length; --count) out.push_back(out[out.size() - distance]);
        }
    }
    return true;
}

bool rel_module_entries(const std::uint8_t* rel, std::size_t size, std::vector<ModuleEntry>& out) {
    if (size < 0x40) return false;
    const std::uint32_t sections = be32(rel + 0xC), version = be32(rel + 0x1C);
    const std::uint32_t imports = be32(rel + 0x28), import_size = be32(rel + 0x2C);
    if (be32(rel + 4) || be32(rel + 8) || !sections || sections > 255 || version < 1 || version > 3) return false;
    if (import_size % 8 || imports > size || import_size > size - imports) return false;
    for (std::uint32_t i = 0; i < import_size; i += 8) {
        if (be32(rel + imports + i) != 0) continue;
        for (std::size_t r = be32(rel + imports + i + 4); r + 8 <= size; r += 8) {
            const std::uint8_t type = rel[r + 2];
            const std::uint32_t target = be32(rel + r + 4);
            if (type == kRelocEnd) break;
            if (type == kRelocRel24) out.push_back({target, true});
            else if (type == kRelocAddr32 || type == kRelocAddr16Lo || type == kRelocAddr16Hi || type == kRelocAddr16Ha)
                out.push_back({target, false});
        }
    }
    return true;
}

std::vector<ModuleEntry> module_entries(starlet::disc::GameVolume& volume) {
    const starlet::disc::FileTable table(volume.fst(), volume.shift());
    std::vector<ModuleEntry> entries;
    std::vector<std::uint8_t> bytes, plain;
    for (std::uint32_t n = 0; n < table.size(); ++n) {
        const starlet::disc::FstEntry& e = table.entry(n);
        if (e.directory) continue;
        const bool packed = ends_with(e.name, ".rel.LZ");
        if (!packed && !ends_with(e.name, ".rel")) continue;
        bytes.resize(e.length);
        volume.read(e.offset, bytes.data(), bytes.size());
        if (packed && !lz_decompress(bytes.data(), bytes.size(), plain)) continue;
        const std::vector<std::uint8_t>& rel = packed ? plain : bytes;
        rel_module_entries(rel.data(), rel.size(), entries);
    }
    std::sort(entries.begin(), entries.end(), [](const ModuleEntry& a, const ModuleEntry& b) {
        return a.address != b.address ? a.address < b.address : a.call > b.call;
    });
    entries.erase(std::unique(entries.begin(), entries.end(),
                              [](const ModuleEntry& a, const ModuleEntry& b) { return a.address == b.address; }),
                  entries.end());
    return entries;
}

} // namespace gcr
