// REL modules: two modules laid out in guest memory as OSLink leaves them, read back, turned
// into DOL images, searched for functions and translated.
// Usage: gc-rel-modules-test WORKDIR
#include "a64_translate.hpp"
#include "discover.hpp"
#include "gcbe/loader.h"
#include "gcbe/modules.hpp"
#include "image.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kBase = 0x80000000u, kSize = 0x40000;
std::vector<std::uint8_t> ram(kSize);
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

const std::uint8_t* guest(std::uint32_t address, std::uint32_t size) {
    if (address < kBase || address - kBase > kSize || size > kSize - (address - kBase)) return nullptr;
    return ram.data() + (address - kBase);
}

void put32(std::uint32_t address, std::uint32_t v) {
    std::uint8_t* p = ram.data() + (address - kBase);
    p[0] = std::uint8_t(v >> 24);
    p[1] = std::uint8_t(v >> 16);
    p[2] = std::uint8_t(v >> 8);
    p[3] = std::uint8_t(v);
}

std::uint32_t bl(std::uint32_t from, std::uint32_t to) { return 0x48000001u | ((to - from) & 0x03FFFFFCu); }

// OSModuleInfo and OSModuleHeader (version 3) with absolute offsets, as after OSLink.
void header(std::uint32_t info, std::uint32_t id, std::uint32_t next, std::uint32_t prev, std::uint32_t sections,
            std::uint32_t count, std::uint32_t version, std::uint8_t bss_section, std::uint32_t prolog,
            std::uint32_t epilog, std::uint32_t unresolved) {
    put32(info, id);
    put32(info + 4, next);
    put32(info + 8, prev);
    put32(info + 0x0C, count);
    put32(info + 0x10, sections);
    put32(info + 0x1C, version);
    ram[info - kBase + 0x30] = 1;
    ram[info - kBase + 0x31] = 1;
    ram[info - kBase + 0x32] = 1;
    ram[info - kBase + 0x33] = bss_section;
    put32(info + 0x34, prolog);
    put32(info + 0x38, epilog);
    put32(info + 0x3C, unresolved);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: gc-rel-modules-test WORKDIR\n");
        return 2;
    }
    const std::uint32_t a = 0x80010000u, a_sections = a + 0x100, text = a + 0x200, ctors = a + 0x400,
                        data = a + 0x420, bss = 0x80020000u;
    // Module A: prolog (calls internal), epilog, unresolved, a function reached only through
    // .ctors, one reached by the prolog's bl, one called through a vtable in .data.
    const std::uint32_t prolog = text, epilog = text + 0x20, unresolved = text + 0x24, by_ctor = text + 0x28,
                        internal = text + 0x30, by_vtable = text + 0x38;
    const std::uint32_t code[] = {
        0x9421FFF0u, 0x7C0802A6u, 0x90010014u, bl(text + 0x0C, internal), 0x80010014u, 0x7C0803A6u, 0x38210010u,
        0x4E800020u,                // prolog
        0x4E800020u,                // epilog
        0x4E800020u,                // unresolved
        0x38600001u, 0x4E800020u,   // by_ctor
        0x38600002u, 0x4E800020u,   // internal
        0x38600003u, 0x4E800020u,   // by_vtable
    };
    for (std::uint32_t k = 0; k < sizeof code / 4; ++k) put32(text + 4 * k, code[k]);
    put32(ctors, by_ctor);
    put32(data + 4, by_vtable);
    // Sections: null, .text (exec bit), .ctors, .data, .bss.
    const std::uint32_t a_table[][2] = {
        {0, 0}, {text | 1, sizeof code}, {ctors, 8}, {data, 0x10}, {bss, 0x40}};
    for (std::uint32_t i = 0; i < 5; ++i) {
        put32(a_sections + 8 * i, a_table[i][0]);
        put32(a_sections + 8 * i + 4, a_table[i][1]);
    }
    // Module B: version 2, one text section, after A in the list.
    const std::uint32_t b = 0x80030000u, b_sections = b + 0x100, b_text = b + 0x200;
    put32(b_text, 0x4E800020u);
    put32(b_sections, 0);
    put32(b_sections + 4, 0);
    put32(b_sections + 8, b_text | 1);
    put32(b_sections + 12, 4);
    header(a, 7, b, 0, a_sections, 5, 3, 4, prolog, epilog, unresolved);
    header(b, 9, 0, a, b_sections, 2, 2, 0, b_text, b_text, b_text);
    put32(gcbe::kModuleList, a);
    put32(gcbe::kModuleList + 4, b);

    const auto list = gcbe::module_list(guest);
    check(list == std::vector<std::uint32_t>{a, b}, "module list order");

    gcbe::Module m;
    std::string error;
    check(gcbe::read_linked_module(guest, a, m, error), "read module A");
    check(m.id == 7 && m.version == 3 && m.prolog == prolog && m.epilog == epilog && m.unresolved == unresolved,
          "module A header");
    check(m.sections.size() == 4, "module A: the null section is left out");
    check(m.sections.size() == 4 && m.sections[0].exec && m.sections[0].address == text && !m.sections[1].exec &&
              m.sections[3].bss && m.sections[3].address == bss,
          "module A sections");

    std::vector<std::uint8_t> dol;
    check(gcbe::module_dol(guest, m, dol, error), "module A as a DOL");
    gcr::Image image;
    check(image.load_dol_bytes(dol, error), "DOL image parses");
    check(image.entry() == prolog && image.in_text(by_vtable) && !image.in_text(ctors), "DOL entry and text");
    check(image.read32(data + 4) == by_vtable && image.read32(text) == code[0], "DOL bytes");

    std::set<std::uint32_t> starts;
    for (const auto& f : gcr::discover_functions(image)) starts.insert(f.start);
    for (std::uint32_t f : {prolog, epilog, unresolved, by_ctor, internal, by_vtable})
        if (!starts.count(f)) {
            std::fprintf(stderr, "FAIL: function %08x not found\n", f);
            ++failures;
        }

    const std::uint64_t key = gcbe::module_code_key(guest, m);
    put32(data, 0x12345678u);
    check(gcbe::module_code_key(guest, m) == key, "a data write keeps the code key");
    put32(internal, 0x38600004u);
    check(gcbe::module_code_key(guest, m) != key, "a code change changes the code key");
    put32(internal, code[12]);

    gcbe::Request request;
    request.dol_bytes = dol;
    request.out = std::string(argv[1]) + "/module.gcbe";
    gcbe::Stats stats;
    check(gcbe::translate_files(request, stats, [](std::size_t, std::size_t) {}, error), "translate module A");
    char message[256] = "";
    gcbe_program* program = gcbe_load(request.out.c_str(), message, sizeof message);
    check(program != nullptr, "load module A's code");
    if (program) {
        std::set<std::uint32_t> translated;
        for (unsigned n = 0; n < gcbe_function_count(program); ++n) translated.insert(gcbe_functions(program)[n].start);
        check(translated == starts, "every discovered function translated");
    }

    check(gcbe::read_linked_module(guest, b, m, error) && m.version == 2 && m.sections.size() == 1, "module B");
    put32(b + 0x1C, 7);
    check(!gcbe::read_linked_module(guest, b, m, error), "unknown version rejected");
    put32(b + 0x1C, 2);
    put32(b_sections + 12, 0x01000000u);
    check(!gcbe::read_linked_module(guest, b, m, error), "section outside memory rejected");

    if (failures) return 1;
    std::printf("rel modules: ok\n");
    return 0;
}
