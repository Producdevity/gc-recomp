// REL modules: two modules laid out in guest memory as OSLink leaves them, read back, turned
// into DOL images, searched for functions and translated. A third, with relocations against a
// module not linked yet, is translated once and run before and after its sites change.
// Usage: gc-rel-modules-test WORKDIR
#include "a64_translate.hpp"
#include "discover.hpp"
#include "gcbe/blob.h"
#include "gcbe/loader.h"
#include "gcbe/modules.hpp"
#include "gcrt/program.hpp"
#include "gcrt/runtime.hpp"
#include "image.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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

void put_guest32(std::uint32_t address, std::uint32_t v) {
    std::uint8_t* p = gcrt::host(address);
    p[0] = std::uint8_t(v >> 24);
    p[1] = std::uint8_t(v >> 16);
    p[2] = std::uint8_t(v >> 8);
    p[3] = std::uint8_t(v);
}

std::uint32_t get_guest32(std::uint32_t address) {
    const std::uint8_t* p = gcrt::host(address);
    return std::uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3];
}

const std::uint8_t* guest_mem1(std::uint32_t address, std::uint32_t size) {
    if (address < kBase || address - kBase > gcrt::kRamSize || size > gcrt::kRamSize - (address - kBase)) return nullptr;
    return gcrt::host(address);
}

// One relocation entry: offset from the previous one, type, section, addend.
void reloc(std::uint32_t& at, std::uint16_t offset, std::uint8_t type, std::uint8_t section) {
    put_guest32(at, std::uint32_t(offset) << 16 | std::uint32_t(type) << 8 | section);
    put_guest32(at + 4, 0);
    at += 8;
}

// OSLink of module 6, as far as module 5 sees it: its sites get the callee and data addresses.
void link_other(std::uint32_t text, std::uint32_t callee, std::uint32_t load, std::uint32_t store) {
    put_guest32(text + 0x0C, bl(text + 0x0C, callee));
    put_guest32(text + 0x10, 0x3C600000u | ((load + 0x8000) >> 16));   // lis r3, load@ha
    put_guest32(text + 0x14, 0x38630000u | (load & 0xFFFF));            // addi r3, r3, load@l
    put_guest32(text + 0x1C, 0x3CC00000u | ((store + 0x8000) >> 16));  // lis r6, store@ha
    put_guest32(text + 0x20, 0x90860000u | (store & 0xFFFF));           // stw r4, store@l(r6)
}

void run_sites(const std::string& dir) {
    if (!gcrt::memory_init()) {
        check(false, "guest memory");
        return;
    }
    gcrt::cpu_init(gcrt::Program{});
    const std::uint32_t c = 0x80100000u, sections = c + 0x100, imports = c + 0x140, text = c + 0x200;
    const std::uint32_t f = text, g = text + 0x40, h = text + 0x50, unresolved = text + 0x60, called = 0x80140000u;
    const std::uint32_t code[] = {
        0x7C0802A6u, 0x90010004u, 0x9421FFF0u,
        bl(text + 0x0C, unresolved),   // site: bl into module 6
        0x3C600000u, 0x38630000u,      // sites: lis/addi r3 of module 6's data
        0x80830000u,                   // lwz r4, 0(r3)
        0x3CC00000u, 0x90860000u,      // sites: lis r6 and stw r4 into module 6's data
        0x80010014u, 0x38210010u, 0x7C0803A6u, 0x4E800020u,
        0, 0, 0,
        0x38A00055u, 0x3CE08014u, 0x90A70000u, 0x4E800020u,   // g: stores 0x55 at `called`
        0x38A00066u, 0x3CE08014u, 0x90A70000u, 0x4E800020u,   // h: stores 0x66 there
        0x4E800020u,                   // unresolved
    };
    for (std::uint32_t k = 0; k < sizeof code / 4; ++k) put_guest32(text + 4 * k, code[k]);
    put_guest32(sections, 0);
    put_guest32(sections + 4, 0);
    put_guest32(sections + 8, text | 1);
    put_guest32(sections + 12, sizeof code);
    // Imports: the DOL and module 5 itself are resolved; module 6 is not linked yet.
    std::uint32_t rel = c + 0x180;
    put_guest32(imports, 0);
    put_guest32(imports + 4, rel);
    reloc(rel, 0, 203, 0);
    put_guest32(imports + 8, 6);
    put_guest32(imports + 12, rel);
    reloc(rel, 0, 202, 1);
    reloc(rel, 0x0C, 10, 0);
    reloc(rel, 0x06, 6, 0);
    reloc(rel, 0x04, 4, 0);
    reloc(rel, 0x08, 6, 0);
    reloc(rel, 0x04, 4, 0);
    reloc(rel, 0, 203, 0);
    put_guest32(c, 5);
    put_guest32(c + 0x0C, 2);
    put_guest32(c + 0x10, sections);
    put_guest32(c + 0x1C, 3);
    put_guest32(c + 0x28, imports);
    put_guest32(c + 0x2C, 16);
    gcrt::host(c + 0x30)[0] = 1;
    gcrt::host(c + 0x32)[0] = 1;
    put_guest32(c + 0x34, f);
    put_guest32(c + 0x3C, unresolved);

    gcbe::Module m;
    std::string error;
    check(gcbe::read_linked_module(guest_mem1, c, m, error), "read module 5");
    std::vector<std::uint32_t> at;
    for (const auto& s : m.sites) at.push_back(s.address);
    check(at == std::vector<std::uint32_t>{text + 0x0C, text + 0x10, text + 0x14, text + 0x1C, text + 0x20} &&
              m.sites[0].branch && !m.sites[1].branch,
          "sites of the relocations against module 6 only");

    const std::uint64_t key = gcbe::module_code_key(guest_mem1, m);
    std::vector<std::uint8_t> dol;
    check(gcbe::module_dol(guest_mem1, m, dol, error), "module 5 as a DOL");
    const std::uint32_t d0 = 0x80120000u, d1 = 0x80128000u, out0 = 0x80121000u, out1 = 0x80129000u;
    link_other(text, g, d0, out0);
    check(gcbe::module_code_key(guest_mem1, m) == key, "linking module 6 keeps the code key");
    std::vector<std::uint8_t> linked_dol;
    gcbe::module_dol(guest_mem1, m, linked_dol, error);
    check(linked_dol == dol, "linking module 6 keeps the DOL image");
    put_guest32(text + 0x18, 0x80830004u);
    check(gcbe::module_code_key(guest_mem1, m) != key, "a change outside the sites changes the code key");
    put_guest32(text + 0x18, code[6]);

    gcbe::Request request;
    request.dol_bytes = dol;
    request.out = dir + "/sites.gcbe";
    for (const auto& s : m.sites) request.options.sites.push_back(s.address);
    request.module_entries = {{g, true}, {h, true}, {unresolved, true}};
    gcbe::Stats stats;
    check(gcbe::translate_files(request, stats, [](std::size_t, std::size_t) {}, error), "translate module 5");
    char message[256] = "";
    gcbe_program* program = gcbe_load(request.out.c_str(), message, sizeof message);
    check(program != nullptr, "load module 5's code");
    if (!program) return;
    gcrt::register_functions(gcbe_functions(program), gcbe_function_count(program));
    check(gcrt::lookup(f) && gcrt::lookup(g) && gcrt::lookup(h), "module 5's functions callable");
    if (!gcrt::lookup(f)) return;

    put_guest32(d0, 0x11111111u);
    put_guest32(d1, 0x22222222u);
    auto run = [&](std::uint32_t data, std::uint32_t value, std::uint32_t out, std::uint32_t callee, const char* what) {
        gc_ctx ctx{};
        ctx.mem = gc_mem;
        ctx.r[1] = 0x80130000u;
        put_guest32(called, 0);
        gcrt::lookup(f)(&ctx);
        check(ctx.r[3] == data && ctx.r[4] == value && get_guest32(out) == value && get_guest32(called) == callee, what);
    };
    run(d0, 0x11111111u, out0, 0x55, "sites as module 6 first links");
    link_other(text, h, d1, out1);
    run(d1, 0x22222222u, out1, 0x66, "the same code after module 6 links elsewhere");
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
        std::uint8_t sha[20];
        gcbe_dol_sha1(program, sha);
        check(gcbe_cache_valid(request.out.c_str(), sha, gcbe_flags(program)), "the image is a valid cache");
        // A build with other natives: the image names a symbol this executable lacks.
        std::ifstream in(request.out, std::ios::binary);
        std::vector<char> image((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        gcbe_header h;
        std::memcpy(&h, image.data(), sizeof h);
        check(h.import_count > 0, "the image has imports");
        image[h.imports_offset] = 'X';
        const std::string other = std::string(argv[1]) + "/module-other.gcbe";
        std::ofstream(other, std::ios::binary).write(image.data(), static_cast<std::streamsize>(image.size()));
        check(!gcbe_cache_valid(other.c_str(), sha, gcbe_flags(program)), "an image with a missing import is stale");
    }

    check(gcbe::read_linked_module(guest, b, m, error) && m.version == 2 && m.sections.size() == 1, "module B");
    put32(b + 0x1C, 7);
    check(!gcbe::read_linked_module(guest, b, m, error), "unknown version rejected");
    put32(b + 0x1C, 2);
    put32(b_sections + 12, 0x01000000u);
    check(!gcbe::read_linked_module(guest, b, m, error), "section outside memory rejected");

    run_sites(argv[1]);

    if (failures) return 1;
    std::printf("rel modules: ok\n");
    return 0;
}
