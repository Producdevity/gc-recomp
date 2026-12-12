// Addresses in main.dol that the disc's REL modules reach, from their relocations against the
// DOL (module 0), for discovery. Modules are files named *.rel, or *.rel.LZ compressed with
// LZ10 or LZ11.
#pragma once

#include "discover.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlet::disc {
class GameVolume;
}

namespace gcr {

// Sorted and without repeats; empty when the disc has no modules.
std::vector<ModuleEntry> module_entries(starlet::disc::GameVolume& volume);

// The relocations of one REL module against module 0 (R_PPC_REL24 targets as calls, ADDR32 and
// ADDR16 targets as pointers); false when it is not a REL.
bool rel_module_entries(const std::uint8_t* rel, std::size_t size, std::vector<ModuleEntry>& out);

// LZ10 or LZ11 (first byte 0x10 or 0x11, then the 24-bit size); false when malformed.
bool lz_decompress(const std::uint8_t* data, std::size_t size, std::vector<std::uint8_t>& out);

} // namespace gcr
