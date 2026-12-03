// The DSP interface (runtime/src/dsp.cpp). Uploaded microcode is identified by a hash of its
// IRAM image and served by a Starlet host model (starlet/dsp/microcode.hpp).
#pragma once

namespace gcrt {

// Writes what the recorder or the comparison still holds (before a quick exit).
void dsp_finish();

} // namespace gcrt
