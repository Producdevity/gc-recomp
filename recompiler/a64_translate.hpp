// On-device translation entry point: DOL (or disc image), function list and game
// configuration in, translated code image (gcbe/blob.h) out. Without a function list the
// functions are found in the DOL.
#pragma once

#include "a64_backend.hpp"
#include "discover.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace gcbe {

struct Request {
    std::string dol, disc, symbols, config, out;
    std::vector<std::uint8_t> dol_bytes;   // used instead of dol/disc when not empty
    std::vector<gcr::ModuleEntry> module_entries;   // for discovery (module_entries.hpp)
    std::vector<std::uint8_t> module_key;            // gcr::module_key of the disc's modules
    Options options;
    bool exact = false;   // every function synchronises all registers (gekko-recomp --exact)
    bool natives = true;  // false: translate recognised SDK functions too (gcbe --no-natives)
};

// The blob's source key (gcbe_cache_valid): SHA-1 of the DOL followed by the module key, so a
// disc without modules keeps the DOL's own hash and a launch need not read the modules to check it.
void source_sha1(const std::vector<std::uint8_t>& dol, const std::vector<std::uint8_t>& module_key, std::uint8_t out[20]);

// Writes `out` atomically (temporary file, then rename).
bool translate_files(const Request& request, Stats& stats, const Progress& progress, std::string& error);

} // namespace gcbe
