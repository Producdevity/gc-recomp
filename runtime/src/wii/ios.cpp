// IOS request dispatch: reads a request from guest memory, routes it to the service or open
// handle it names and writes the reply back as IOS does: the result at +4, the request's own
// command at +8 (where the descriptor was) and kReply at +0.
#include "wii/ios.hpp"

#include "gcrt/gx.hpp"
#include "gcrt/runtime.hpp"
#include "wii/hollywood.hpp"

#include <cstdlib>
#include <cstring>
#include <map>

namespace gcrt::ios {
namespace {

constexpr int kMaxFds = 24;
constexpr std::uint64_t kRequestNs = 20000;   // a typical request's turnaround

std::map<std::string, Service*> services;
Service* files = nullptr;
std::unique_ptr<Handle> fds[kMaxFds];
std::map<std::uint32_t, std::int32_t> results;   // replies not yet written, by request address
Title running;
int trace = 0;

const char* command_name(std::uint32_t c) {
    static const char* names[] = {"?", "open", "close", "read", "write", "seek", "ioctl", "ioctlv", "reply"};
    return c < 9 ? names[c] : "?";
}

void finish(const Request& r, std::int32_t value, std::uint64_t delay_ns) {
    if (trace) log("IOS: %08x %s fd %d -> %d\n", r.address, command_name(r.command), r.fd, value);
    const std::uint32_t address = r.address;
    schedule_in(delay_ns ? delay_ns : kRequestNs, [address, value] {
        results[address] = value;
        hollywood::reply(address);
    });
}

Result open(Request& r) {
    const std::string path = string_at(r.arg[0], 64);
    const std::uint32_t mode = r.arg[1];
    int fd = 0;
    while (fd < kMaxFds && fds[fd]) ++fd;
    if (fd == kMaxFds) return done(kEMax);
    std::int32_t error = kENoent;
    std::unique_ptr<Handle> handle;
    if (auto it = services.find(path); it != services.end()) handle = it->second->open(path, mode, error);
    else if (path.rfind("/dev/", 0) != 0 && files) handle = files->open(path, mode, error);
    if (trace || !handle) log("IOS: open %s mode %u -> %d\n", path.c_str(), mode, handle ? fd : error);
    if (!handle) return done(error);
    fds[fd] = std::move(handle);
    return done(fd);
}

Result dispatch(Request& r) {
    if (r.command == kOpen) return open(r);
    if (r.fd < 0 || r.fd >= kMaxFds || !fds[r.fd]) {
        log("IOS: %s on closed descriptor %d\n", command_name(r.command), r.fd);
        return done(kEInval);
    }
    Handle& h = *fds[r.fd];
    switch (r.command) {
    case kClose:
        h.close();
        fds[r.fd].reset();
        return done(kOk);
    case kRead: return h.read(r);
    case kWrite: return h.write(r);
    case kSeek: return h.seek(r);
    case kIoctl: return h.ioctl(r);
    case kIoctlv: {
        const std::uint32_t count = r.arg[1] + r.arg[2];
        for (std::uint32_t i = 0; i < count && i < 64; ++i) {
            const Vec v{load32(r.arg[3] + i * 8), load32(r.arg[3] + i * 8 + 4)};
            (i < r.arg[1] ? r.in : r.io).push_back(v);
        }
        return h.ioctlv(r);
    }
    default:
        log("IOS: unknown command %u\n", r.command);
        return done(kEInval);
    }
}

} // namespace

void add_service(const std::string& path, Service* s) { services[path] = s; }
void set_file_service(Service* s) { files = s; }

std::uint8_t* bytes(std::uint32_t physical, std::uint32_t size) {
    return phys_ok(physical, size) ? phys(physical) : nullptr;
}
std::uint32_t load32(std::uint32_t physical) {
    const std::uint8_t* p = bytes(physical, 4);
    return p ? std::uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3] : 0;
}
void store32(std::uint32_t physical, std::uint32_t v) {
    if (std::uint8_t* p = bytes(physical, 4)) {
        p[0] = std::uint8_t(v >> 24);
        p[1] = std::uint8_t(v >> 16);
        p[2] = std::uint8_t(v >> 8);
        p[3] = std::uint8_t(v);
    }
}
bool put32(const Vec& v, std::uint32_t value) {
    const std::uint8_t b[4] = {std::uint8_t(value >> 24), std::uint8_t(value >> 16), std::uint8_t(value >> 8),
                               std::uint8_t(value)};
    return v.size >= 4 && write_guest(v.address, b, 4);
}
std::string string_at(std::uint32_t physical, std::uint32_t max) {
    std::string s;
    for (std::uint32_t i = 0; i < max; ++i) {
        const std::uint8_t* p = bytes(physical + i, 1);
        if (!p || !*p) break;
        s.push_back(static_cast<char>(*p));
    }
    return s;
}

bool write_guest(std::uint32_t physical, const void* data, std::uint32_t size) {
    if (!size) return true;
    std::uint8_t* p = bytes(physical, size);
    if (!p) return false;
    physical &= 0x3FFFFFFFu;
    gx_before_dma(physical, size, true);
    ram_will_write(physical, size);
    std::memcpy(p, data, size);
    return true;
}

void complete(const Request& r, std::int32_t value, std::uint64_t delay_ns) { finish(r, value, delay_ns); }

void submit(std::uint32_t address) {
    Request r;
    r.address = address;
    r.command = load32(address);
    r.fd = static_cast<std::int32_t>(load32(address + 8));
    for (int i = 0; i < 5; ++i) r.arg[i] = load32(address + 12 + 4 * i);
    if (trace > 1)
        log("IOS: %08x %s fd %d args %08x %08x %08x %08x %08x\n", address, command_name(r.command), r.fd, r.arg[0],
            r.arg[1], r.arg[2], r.arg[3], r.arg[4]);
    const Result result = dispatch(r);
    if (!result.pending) finish(r, result.value, result.delay_ns);
}

void write_reply(std::uint32_t address) {
    const std::uint32_t command = load32(address);
    auto it = results.find(address);
    const std::int32_t value = it == results.end() ? kEInval : it->second;
    if (it != results.end()) results.erase(it);
    ram_will_write(address & 0x3FFFFFFFu, 12);
    store32(address + 4, static_cast<std::uint32_t>(value));
    store32(address + 8, command);
    store32(address, kReply);
}

const Title& title() { return running; }

bool init(const std::string& nand, Title t, std::string& error) {
    (void)error;
    if (const char* v = std::getenv("GCRT_IOS_TRACE")) trace = std::atoi(v);
    running = std::move(t);
    add_es();
    add_fs(nand);
    add_di();
    add_stm();
    return true;
}

} // namespace gcrt::ios
