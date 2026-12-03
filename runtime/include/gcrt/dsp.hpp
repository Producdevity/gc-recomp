// Host models of DSP microcode, selected by a hash of the uploaded IRAM image.
#pragma once

#include <cstdint>

namespace gcrt {

class DspApi {
public:
    virtual ~DspApi() = default;
    // Queue a mail for the CPU, optionally raising the DSP interrupt.
    virtual void send_mail(std::uint32_t mail, bool interrupt) = 0;
    // Raise the DSP interrupt without a mail.
    virtual void raise_interrupt() = 0;
    virtual std::uint8_t* main_memory(std::uint32_t address, std::uint32_t size) = 0;
    // DSP data memory words to main memory, big-endian; false outside RAM.
    virtual bool dma_from_dsp(std::uint32_t address, const std::uint16_t* words, std::uint32_t count);
    virtual std::uint8_t* aram_memory() = 0;
    virtual unsigned output_rate() = 0;
    // The model's 4K-word data memory at a point the comparison can match in the
    // microcode (GCRT_DSP_PROBE); the comparison may overwrite it.
    virtual void checkpoint(std::uint16_t* /*dram*/) {}
};

class Microcode {
public:
    virtual ~Microcode() = default;
    virtual const char* name() const = 0;
    virtual void start() = 0;
    virtual void mail(std::uint32_t) = 0;
    virtual void cpu_interrupt() {}
};

// Microcode models run on the CPU thread: GCRT_DSP_RECORD, or GCRT_DSP_LLE's comparison.
bool dsp_models_inline();
// Writes what the recorder or the comparison still holds (before a quick exit).
void dsp_finish();
std::uint32_t ucode_hash(const std::uint8_t* data, std::uint32_t size);
// Returns nullptr for an unknown microcode.
Microcode* create_microcode(std::uint32_t hash, DspApi&);

} // namespace gcrt
