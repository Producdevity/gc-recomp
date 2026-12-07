// REL modules (OSLink): read the modules the game has linked from guest memory, and translate
// them when the module list changes. Layout from the SDK's OSModule.h (OSModuleInfo,
// OSModuleHeader, OSSectionInfo).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gcbe {

// Guest address to host pointer, or null outside guest memory.
using GuestBytes = std::function<const std::uint8_t*(std::uint32_t address, std::uint32_t size)>;

struct ModuleSection {
    std::uint32_t address = 0, size = 0;
    bool exec = false, bss = false;
};

struct Module {
    std::uint32_t info = 0;   // guest address of its OSModuleInfo
    std::uint32_t id = 0, version = 0;
    std::vector<ModuleSection> sections;   // nonempty sections, in section order
    std::uint32_t prolog = 0, epilog = 0, unresolved = 0;
};

// __OSModuleInfoList: head and tail at 0x800030C8.
constexpr std::uint32_t kModuleList = 0x800030C8u;

// Modules in list order. Stops at a link outside memory or after 4096 entries.
std::vector<std::uint32_t> module_list(const GuestBytes&);

// A module as OSLink leaves it: section offsets are addresses, the bss section has its buffer.
bool read_linked_module(const GuestBytes&, std::uint32_t info, Module&, std::string& error);

// DOL image of the module at its linked addresses: executable sections as text, the others
// as data, the bss section as the DOL's bss, the prolog as entry.
bool module_dol(const GuestBytes&, const Module&, std::vector<std::uint8_t>& dol, std::string& error);

// Identifies the module's code: its id, section layout and executable bytes. Data changes
// at run time; code changes only when a later link or unlink patches its branches.
std::uint64_t module_code_key(const GuestBytes&, const Module&);

// Translates linked modules into dir (created if needed) and makes their functions callable,
// whenever the game links or unlinks one. Translated code that a guest stack may still
// return into stays mapped.
void enable_module_translation(const std::string& dir);

} // namespace gcbe
