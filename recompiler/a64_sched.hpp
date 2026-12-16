// Instruction scheduling of emitted A64 code for the in-order, dual-issue Cortex-A53.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace a64 {

// Reorders the instructions of code[0, end) within basic blocks. leader[k] marks positions that
// branches or entries reach; blocks also end after every branch, call and return, which keep their
// positions. target[k] is the position a branch at k reaches (-1: another function or none).
// Instructions this pass does not decode stay in place and split blocks. refs[k] holds the RefKind
// bits of the guest access at k; accesses that might reach hardware registers keep their order.
// Returns the new position of the instruction that was at each position below end.
enum RefKind : std::uint8_t {
    kHostRef = 1,      // through the host address of a guest base
    kUnknownRef = 2,   // unchecked, and might be a hardware register
};
std::vector<std::uint32_t> schedule_a53(std::vector<std::uint32_t>& code, std::size_t end, const std::vector<bool>& leader,
                                        const std::vector<int>& target, const std::vector<std::uint8_t>& refs);

// Computes the host address of a guest base (ADD Xt, X28, Wr, UXTW, and the far part of an offset)
// once over straight-line code when a register is free to hold it, and removes the repeats from
// code. Returns the new position of each instruction, and of the end.
std::vector<std::uint32_t> share_bases(std::vector<std::uint32_t>& code, const std::vector<bool>& leader,
                                       const std::vector<int>& target);

} // namespace a64
