// A high-level IOS: serves the requests the game sends over IPC with host code, at the level
// of IOS's device interface (open, read, write, seek, ioctl, ioctlv on paths like /dev/fs).
// Request layout and error codes follow WiiBrew's IOS pages.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gcrt::ios {

enum Command : std::uint32_t { kOpen = 1, kClose = 2, kRead = 3, kWrite = 4, kSeek = 5, kIoctl = 6, kIoctlv = 7, kReply = 8 };

// IOS kernel errors.
constexpr std::int32_t kOk = 0, kEAccess = -1, kEExist = -2, kEInval = -4, kENoent = -6, kEMax = -8;

struct Vec {
    std::uint32_t address = 0, size = 0;   // physical
};

struct Request {
    std::uint32_t address = 0;   // physical
    std::uint32_t command = 0;
    std::int32_t fd = -1;
    std::uint32_t arg[5] = {};
    // ioctl: arg[0] number, arg[1]/arg[2] input, arg[3]/arg[4] output.
    // ioctlv: arg[0] number, then the vectors.
    std::vector<Vec> in, io;
};

// What a handler did: finished with a result (delivered after delay_ns), or not yet, in
// which case it calls complete() later.
struct Result {
    std::int32_t value = 0;
    std::uint64_t delay_ns = 0;
    bool pending = false;
};
inline Result done(std::int32_t value, std::uint64_t delay_ns = 0) { return {value, delay_ns, false}; }
inline Result later() { return {0, 0, true}; }

// Finishes a request a handler left pending.
void complete(const Request&, std::int32_t value, std::uint64_t delay_ns = 0);

// One open file descriptor.
class Handle {
public:
    virtual ~Handle() = default;
    virtual Result read(const Request&) { return done(kEInval); }
    virtual Result write(const Request&) { return done(kEInval); }
    virtual Result seek(const Request&) { return done(kEInval); }
    virtual Result ioctl(const Request&) { return done(kEInval); }
    virtual Result ioctlv(const Request&) { return done(kEInval); }
    virtual void close() {}
};

// What a path opens. error is an IOS (or FS) error when the result is null.
class Service {
public:
    virtual ~Service() = default;
    virtual std::unique_ptr<Handle> open(const std::string& path, std::uint32_t mode, std::int32_t& error) = 0;
};

// Device paths ("/dev/fs") and the service for every other path (NAND files).
void add_service(const std::string& path, Service*);
void set_file_service(Service*);

// Guest memory at a physical address, or null when [address, address+size) is outside RAM.
std::uint8_t* bytes(std::uint32_t physical, std::uint32_t size);
std::uint32_t load32(std::uint32_t physical);
void store32(std::uint32_t physical, std::uint32_t value);
// Writes a value into an output vector of at least 4 bytes; false if it is too small.
bool put32(const Vec&, std::uint32_t value);
std::string string_at(std::uint32_t physical, std::uint32_t max);
// Host code writing guest memory as a DMA would: earlier GX commands and resident texture
// copies see it, write-tracked pages are opened. False when the range is outside RAM.
bool write_guest(std::uint32_t physical, const void* data, std::uint32_t size);

// From Hollywood: a request the PPC sent (X1), and the reply written into memory just before
// its address goes to the PPC.
void submit(std::uint32_t request);
void write_reply(std::uint32_t request);

// Title the running game belongs to (from its ticket and TMD).
struct Title {
    std::uint64_t id = 0;
    std::uint16_t group = 0;
    std::vector<std::uint8_t> ticket, tmd;
};
const Title& title();

// The services a disc game uses. nand is the host folder that holds the console's NAND.
bool init(const std::string& nand, Title, std::string& error);

// Service set-up, one per source file.
void add_es();
void add_fs(const std::string& nand);
void add_di();
void add_stm();

} // namespace gcrt::ios
