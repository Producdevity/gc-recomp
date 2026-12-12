// The emulated Wii Remote's Bluetooth address (as SYSCONF stores it, most significant byte
// first) and the /dev/usb/oh1 service it connects through.
#pragma once

#include "gcrt/devices.hpp"

#include <cstdint>

namespace gcrt::ios {

constexpr std::uint8_t kRemoteAddress[6] = {0x00, 0x19, 0x1D, 0x52, 0x4D, 0x01};

void add_bluetooth(RemoteSource remotes);

} // namespace gcrt::ios
