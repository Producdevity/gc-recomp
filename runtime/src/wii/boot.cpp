// Wii boot: what the system menu, the apploader and IOS leave before the DOL's entry point.
// Low-memory globals after WiiBrew's Memory Map page; the ticket and TMD come from the DATA
// partition's header, found through the partition table at 0x40000.
#include "wii/wii.hpp"

#include "gcrt/devices.hpp"
#include "gcrt/runtime.hpp"
#include "wii/bluetooth.hpp"
#include "wii/hollywood.hpp"
#include "wii/ios.hpp"

#include <cerrno>
#include <sys/stat.h>
#include <vector>

namespace gcrt {
namespace {

std::uint32_t be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}

// The DATA partition's ticket and TMD.
bool read_title(ios::Title& title, std::string& error) {
    std::uint8_t table[0x20];
    if (!disc_read(0x40000, table, sizeof table)) {
        error = "cannot read the partition table";
        return false;
    }
    for (int group = 0; group < 4; ++group) {
        const std::uint32_t count = be32(table + 8 * group);
        const std::uint64_t at = std::uint64_t(be32(table + 8 * group + 4)) << 2;
        for (std::uint32_t i = 0; i < count && i < 64; ++i) {
            std::uint8_t entry[8];
            if (!disc_read(at + 8 * i, entry, 8) || be32(entry + 4) != 0) continue;
            const std::uint64_t partition = std::uint64_t(be32(entry)) << 2;
            std::uint8_t header[0x2C0];
            if (!disc_read(partition, header, sizeof header)) break;
            title.ticket.assign(header, header + 0x2A4);
            const std::uint32_t tmd_size = be32(header + 0x2A4);
            const std::uint64_t tmd_at = std::uint64_t(be32(header + 0x2A8)) << 2;
            if (tmd_size < 0x1E4 || tmd_size > 0x49E4) break;
            title.tmd.resize(tmd_size);
            if (!disc_read(partition + tmd_at, title.tmd.data(), tmd_size)) break;
            title.id = std::uint64_t(be32(&title.tmd[0x18C])) << 32 | be32(&title.tmd[0x190]);
            title.group = static_cast<std::uint16_t>(title.tmd[0x198] << 8 | title.tmd[0x199]);
            return true;
        }
    }
    error = "the disc has no readable DATA partition";
    return false;
}

} // namespace

constexpr std::uint64_t kSingleLayerSize = 0x118240000ull;

bool wii_boot(const std::uint8_t* boot_bin, const std::string& saves, RemoteSource remotes, std::string& error) {
    ios::Title title;
    if (!read_title(title, error)) return false;
    const std::uint32_t ios_version = be32(&title.tmd[0x188]);   // low word of the IOS title ID

    write32(0x80000018, 0x5D1C9EA3);      // Wii disc magic
    write32(0x80003100, kRamSize);        // MEM1: physical and simulated size, end
    write32(0x80003104, kRamSize);
    write32(0x80003108, 0x81800000);
    write32(0x8000310C, 0);               // MEM1 arena: zero makes OSInit take the linker's and 0x34
    write32(0x80003110, 0);
    write32(0x80003118, kMem2Size);       // MEM2: physical and simulated size, end
    write32(0x8000311C, kMem2Size);
    write32(0x80003120, 0x93400000);
    write32(0x80003124, 0x90000800);      // MEM2 arena
    write32(0x80003128, 0x933E0000);
    write32(0x80003130, 0x933E0000);      // IOS IPC heap
    write32(0x80003134, 0x93400000);
    write32(0x80003138, 0x00000011);      // Hollywood revision
    write32(0x80003140, ios_version << 16 | 0xFFFF);   // running IOS: version, revision
    write32(0x80003144, 0x00062507);      // its build date
    write32(0x80003158, 0x0000FF16);      // GDDR vendor
    write32(0x8000315C, 0x80);            // legacy DI mode off
    write32(0x80003180, be32(boot_bin));  // game ID
    write32(0x80003184, 0x80000000u);     // launched from a disc
    write32(0x80003188, ios_version << 16 | 0xFFFF);
    write8(0x8000319C, disc_size() > kSingleLayerSize ? 0x81 : 0x80);   // disc layers

    std::string nand = (saves.empty() ? std::string("saves") : saves);
    mkdir(nand.c_str(), 0755);
    nand += "/nand";
    if (mkdir(nand.c_str(), 0755) != 0 && errno != EEXIST) {
        error = "cannot create the NAND folder " + nand;
        return false;
    }
    hollywood::init();
    log("gcrt: Wii title %016llx, IOS%u, NAND in %s\n", (unsigned long long)title.id, ios_version, nand.c_str());
    if (!ios::init(nand, std::move(title), error)) return false;
    ios::add_bluetooth(std::move(remotes));
    return true;
}

} // namespace gcrt
