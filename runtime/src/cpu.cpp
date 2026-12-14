// Processor state outside the per-thread register file: MSR, special registers,
// time base, decrementer, locked-cache DMA, and dispatch of computed branches.
#include <atomic>
#include "gcrt/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <ctime>
#include <sys/mman.h>

uint32_t gc_msr = 0x00002032u;  // FP, IR, DR, RI
uint64_t gc_steps = 0, gc_step_deadline = ~0ull;
uint32_t gc_sr[16];
volatile uint32_t gc_attn = 0;

namespace gcrt {

int verbosity = 1;

void log(const char* format, ...) {
    va_list args;
    va_start(args, format);
    std::vfprintf(stdout, format, args);
    va_end(args);
    std::fflush(stdout);
}

[[noreturn]] void fatal(const char* format, ...) {
    va_list args;
    va_start(args, format);
    std::fprintf(stderr, "gcrt: fatal: ");
    std::vfprintf(stderr, format, args);
    std::fprintf(stderr, "\n");
    va_end(args);
    std::fflush(nullptr);
    std::abort();
}

namespace {
std::uint32_t sprs[1024];
std::uint64_t tb_offset = 0;          // timebase = ticks(now) + offset
std::uint64_t dec_written_tb = 0;     // timebase when DEC was written
std::uint32_t dec_value = 0xFFFFFFFFu;
bool dec_armed = false;
EventId dec_event = 0;
bool dec_fired = false;

// One entry per word from table_base, MEM1 included; pages stay untouched until written.
gc_func* table = nullptr;
std::size_t table_size = 0, table_bytes = 0;
std::uint32_t table_base = 0;
// Indirect calls in front of the table, whose entries for a few hundred hot targets are spread
// over megabytes and miss the cache and the TLB.
struct Recent {
    std::uint32_t address;
    gc_func func;
};
Recent recent[2048];
std::function<void()> module_sync;
} // namespace

// Virtual time for deterministic runs: guest time advances by kStepNs per loop back-edge
// counted by the recompiled code, and jumps forward when every guest thread waits.
namespace {
constexpr std::uint64_t kStepNs = 20;
std::uint64_t virtual_base = 1000000000ull, counted_steps = 0;
}
bool virtual_time = false;

std::uint64_t now_ns() {
    if (virtual_time) return virtual_base + (gc_steps - counted_steps) * kStepNs;
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return std::uint64_t(t.tv_sec) * 1000000000ull + std::uint64_t(t.tv_nsec);
}

void advance_virtual_time(std::uint64_t to_ns) {
    std::uint64_t now = now_ns();
    virtual_base = std::max(now, to_ns);
    counted_steps = gc_steps;
}

void set_virtual_deadline(std::uint64_t when_ns) {
    if (!virtual_time) return;
    std::uint64_t now = now_ns();
    gc_step_deadline = when_ns <= now ? gc_steps : gc_steps + (when_ns - now + kStepNs - 1) / kStepNs;
}
// Ticks per nanosecond: 81/2000 (40.5 MHz) on GameCube, 243/4000 (60.75 MHz) on Wii.
std::uint64_t ns_to_ticks(std::uint64_t ns) {
    if (wii()) return ns / 4000 * 243 + ns % 4000 * 243 / 4000;
    return ns / 2000 * 81 + ns % 2000 * 81 / 2000;
}
std::uint64_t ticks_to_ns(std::uint64_t t) {
    if (wii()) return t / 243 * 4000 + t % 243 * 4000 / 243;
    return t / 81 * 2000 + t % 81 * 2000 / 81;
}
std::uint64_t timebase() { return ns_to_ticks(now_ns()) + tb_offset; }
void set_timebase(std::uint64_t value) { tb_offset = value - ns_to_ticks(now_ns()); }

namespace {
std::atomic<gc_ctx*> attention_context{nullptr};
}

void raise_attention() {
    interrupt_check.store(true, std::memory_order_release);
    gc_attn = 1;
    // A context switch publishes the new context, then copies gc_attn into it: either it
    // sees this store or this thread sees the new context.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (gc_ctx* c = attention_context.load()) c->attn = 1;
}

void set_attention_context(gc_ctx* c) {
    c->mem = gc_mem;
    attention_context.store(c);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    c->attn = gc_attn;
}

std::uint32_t& spr(std::uint32_t n) { return sprs[n & 1023]; }

bool decrementer_pending() { return dec_fired; }
void clear_decrementer() { dec_fired = false; }

static std::uint32_t read_dec() {
    if (!dec_armed) return dec_value;
    return dec_value - static_cast<std::uint32_t>(timebase() - dec_written_tb);
}

static void write_dec(std::uint32_t value) {
    dec_value = value;
    dec_written_tb = timebase();
    dec_armed = true;
    dec_fired = false;
    if (dec_event) cancel(dec_event);
    dec_event = 0;
    // The exception is requested when the count passes zero into negative values.
    if (static_cast<std::int32_t>(value) < 0) {
        dec_fired = true;
        raise_attention();
        return;
    }
    std::uint64_t ticks = std::uint64_t(value) + 1;
    dec_event = schedule_in(ticks_to_ns(ticks), [] {
        dec_event = 0;
        dec_fired = true;
        interrupts_changed();
    });
}

// Locked-cache DMA (HID2[LCE], DMA_U/DMA_L).
static void locked_cache_dma() {
    std::uint32_t u = sprs[922], l = sprs[923];
    std::uint32_t lines = ((u & 0x1F) << 2) | ((l >> 2) & 3);
    if (!lines) lines = 128;
    std::uint32_t mem = u & 0xFFFFFFE0u, cache = l & 0xFFFFFFE0u;
    std::uint8_t* lc = gc_mem + 0xE0000000u + (cache & 0x3FFF);
    std::uint32_t bytes = lines * 32;
    if ((cache & 0x3FFF) + bytes > 0x4000) bytes = 0x4000 - (cache & 0x3FFF);
    if (!phys_ok(mem, bytes)) fatal("locked-cache DMA outside RAM: %08x", mem);
    if (l & 0x10) std::memcpy(lc, phys(mem), bytes);     // LD: memory to cache
    else std::memcpy(phys(mem), lc, bytes);
    sprs[923] &= ~2u;
}

void cpu_init(const Program& program) {
    std::memset(sprs, 0, sizeof sprs);
    sprs[287] = 0x00083214;   // PVR: Gekko
    sprs[1008] = 0x0011C464;  // HID0 as the IPL leaves it: caches and BHT enabled
    sprs[920] = 0xE0000000;   // HID2: LSQE, WPE, PSE
    set_timebase(0);
    std::uint32_t lo = 0x80000000u, hi = 0x80000000u + kRamSize;
    for (unsigned i = 0; i < program.count; ++i) {
        lo = std::min(lo, program.functions[i].start);
        hi = std::max(hi, program.functions[i].start + 4);
    }
    if (table) munmap(table, table_bytes);
    table_base = lo;
    table_size = (hi - lo) / 4;
    table_bytes = table_size * sizeof(gc_func);
    void* mem = mmap(nullptr, table_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (mem == MAP_FAILED) fatal("cannot map the function table");
    table = static_cast<gc_func*>(mem);
    register_functions(program.functions, program.count);
}

void register_functions(const gc_func_entry* functions, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        std::uint32_t index = (functions[i].start - table_base) / 4;
        if ((functions[i].start & 3) || index >= table_size) fatal("function %08x outside the function table", functions[i].start);
        table[index] = functions[i].func;
    }
    std::memset(recent, 0, sizeof recent);
}

void unregister_functions(std::uint32_t start, std::uint32_t end) {
    for (std::uint32_t a = start & ~3u; a < end; a += 4)
        if (std::uint32_t index = (a - table_base) / 4; index < table_size) table[index] = nullptr;
    std::memset(recent, 0, sizeof recent);
}

void set_module_sync(std::function<void()> sync) { module_sync = std::move(sync); }

static void modules_changed() {
    if (module_sync) return module_sync();
    static bool reported = false;
    if (!reported) log("gcrt: the game linked a REL module; this build cannot translate it\n");
    reported = true;
}

gc_func lookup(std::uint32_t address) {
    Recent& r = recent[(address >> 2) % std::size(recent)];
    if (r.address == address && r.func) return r.func;
    std::uint32_t index = (address - table_base) / 4;
    if ((address & 3) || index >= table_size) return nullptr;
    if (gc_func f = table[index]) {
        r = {address, f};
        return f;
    }
    return nullptr;
}

} // namespace gcrt

using namespace gcrt;

extern "C" {

void gc_call(gc_ctx* c, uint32_t target) {
    gc_func f = lookup(target);
    if (!f) fatal("call to %08x: no recompiled function there (lr %08x)", target, c->lr);
    f(c);
}

void gc_jump(gc_ctx* c, uint32_t target, uint32_t from) {
    gc_func f = lookup(target);
    if (!f) fatal("indirect jump from %08x to %08x: not a function start", from, target);
    f(c);
}

uint32_t gc_mfspr(gc_ctx*, uint32_t n) {
    switch (n) {
    case 22: return read_dec();
    case 268: return static_cast<uint32_t>(timebase());
    case 269: return static_cast<uint32_t>(timebase() >> 32);
    case 921: return sprs[921] & ~1u;   // WPAR: gather buffer always drained
    default: return sprs[n & 1023];
    }
}

void gc_mtspr(gc_ctx* c, uint32_t n, uint32_t value) {
    switch (n) {
    case 912:
        // Translated code handles psq with GQR0 as the float format, which the EABI keeps.
        if (value & 0x00070007u) fatal("GQR0 set to %08x: quantized formats in GQR0 are not supported", value);
        c->gqr[0] = value;
        return;
    case 22: write_dec(value); return;
    case 284: set_timebase((timebase() & 0xFFFFFFFF00000000ull) | value); return;
    case 285: set_timebase((timebase() & 0xFFFFFFFFull) | (std::uint64_t(value) << 32)); return;
    case 923:
        sprs[923] = value;
        if (value & 2) locked_cache_dma();
        return;
    default: sprs[n & 1023] = value; return;
    }
}

uint32_t gc_mftb(uint32_t tbr) {
    std::uint64_t t = timebase();
    return tbr == 269 ? static_cast<uint32_t>(t >> 32) : static_cast<uint32_t>(t);
}

void gc_sc(gc_ctx*) {}

void hle_OSNotifyLink(gc_ctx*) { modules_changed(); }
void hle_OSNotifyUnlink(gc_ctx*) { modules_changed(); }

void gc_rfi(gc_ctx*, uint32_t pc) { fatal("rfi at %08x outside the replaced OS context code", pc); }

void gc_trap(gc_ctx* c, uint32_t pc) {
    fatal("trap at %08x (lr %08x r3 %08x r4 %08x)", pc, c->lr, c->r[3], c->r[4]);
}

void gc_illegal(gc_ctx*, uint32_t pc, uint32_t word) { fatal("illegal instruction %08x at %08x", word, pc); }

void gc_call_site(gc_ctx* c, uint32_t pc) {
    const uint32_t w = gc_ld32(gc_mem, pc);
    const uint32_t li = (w & 0x03FFFFFCu) | ((w & 0x02000000u) ? 0xFC000000u : 0);
    if (w >> 26 != 18) fatal("module branch at %08x holds %08x", pc, w);
    gc_call(c, (w & 2 ? 0 : pc) + li);
}

void gc_site(gc_ctx* c, uint32_t pc) {
    uint8_t* m = gc_mem;
    const uint32_t w = gc_ld32(m, pc), op = w >> 26, d = (w >> 21) & 31, a = (w >> 16) & 31;
    const uint32_t simm = static_cast<uint32_t>(static_cast<int16_t>(w)), ea = (a ? c->r[a] : 0) + simm;
    switch (op) {
    case 14: c->r[d] = ea; return;                                              // addi
    case 15: c->r[d] = (a ? c->r[a] : 0) + (simm << 16); return;                // addis
    case 24: c->r[a] = c->r[d] | (w & 0xFFFF); return;                          // ori
    case 25: c->r[a] = c->r[d] | (w << 16); return;                             // oris
    case 32: case 33: c->r[d] = gc_ld32(m, ea); break;                         // lwz(u)
    case 34: case 35: c->r[d] = gc_ld8(m, ea); break;                          // lbz(u)
    case 40: case 41: c->r[d] = gc_ld16(m, ea); break;                         // lhz(u)
    case 42: case 43: c->r[d] = static_cast<uint32_t>(static_cast<int16_t>(gc_ld16(m, ea))); break;   // lha(u)
    case 36: case 37: gc_st32(m, ea, c->r[d]); break;                          // stw(u)
    case 38: case 39: gc_st8(m, ea, c->r[d]); break;                           // stb(u)
    case 44: case 45: gc_st16(m, ea, c->r[d]); break;                          // sth(u)
    case 48: case 49: c->f[d] = c->ps1[d] = static_cast<double>(gc_u2f(gc_ld32(m, ea))); break;   // lfs(u)
    case 50: case 51: c->f[d] = gc_u2d(gc_ld64(m, ea)); break;                 // lfd(u)
    case 52: case 53: gc_st32(m, ea, gc_f2u(static_cast<float>(c->f[d]))); break;   // stfs(u)
    case 54: case 55: gc_st64(m, ea, gc_d2u(c->f[d])); break;                  // stfd(u)
    default: fatal("module site at %08x holds %08x, which gc_site does not execute", pc, w);
    }
    if (op & 1) c->r[a] = ea;   // the update forms
}

void gc_bad_return(uint32_t pc, uint32_t lr, uint32_t expected) {
    static unsigned reported = 0;
    if (reported++ < 20) log("gcrt: return at %08x with lr %08x, entered from %08x\n", pc, lr, expected);
}

double gc_fctiw(gc_ctx* c, double d) {
    double r;
    switch (c->fpscr & 3) {
    case 0: r = std::nearbyint(d); break;
    case 1: r = std::trunc(d); break;
    case 2: r = std::ceil(d); break;
    default: r = std::floor(d); break;
    }
    return gc_u2d(0xFFF8000000000000ull | gc_saturate_s32(r));
}

void gc_mtfsf(gc_ctx* c, uint32_t fm, uint32_t value) {
    for (unsigned f = 0; f < 8; ++f) {
        if (!(fm >> (7 - f) & 1)) continue;
        uint32_t mask = 0xFu << (28 - 4 * f);
        c->fpscr = (c->fpscr & ~mask) | (value & mask);
    }
}

} // extern "C"
