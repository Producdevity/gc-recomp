#include "a64_translate.hpp"

#include "discover.hpp"
#include "gcbe/blob.h"
#include "image.hpp"
#include "program.hpp"

#include <cstdio>

namespace gcbe {

void source_sha1(const std::vector<std::uint8_t>& dol, const std::vector<gcr::ModuleEntry>& entries, std::uint8_t out[20]) {
    std::vector<std::uint8_t> keyed = dol;
    for (const auto& e : entries)
        for (std::uint32_t v : {e.address, std::uint32_t(e.call)})
            for (int shift = 24; shift >= 0; shift -= 8) keyed.push_back(static_cast<std::uint8_t>(v >> shift));
    sha1(keyed.data(), keyed.size(), out);
}

bool translate_files(const Request& request, Stats& stats, const Progress& progress, std::string& error) {
    gcr::Image image;
    if (!(!request.dol_bytes.empty() ? image.load_dol_bytes(request.dol_bytes, error)
          : request.disc.empty()     ? image.load_dol(request.dol, error)
                                     : image.load_disc(request.disc, error)))
        return false;
    std::vector<gcr::FunctionSymbol> symbols;
    Options options = request.options;
    options.discovered = request.symbols.empty();
    if (options.discovered) symbols = gcr::discovered_symbols(gcr::discover_functions(image, nullptr, request.module_entries));
    else if (!gcr::load_dtk_symbols(request.symbols, symbols, error)) return false;
    gcr::Config config;
    if (!request.config.empty() && !gcr::load_config(request.config, config, error)) return false;
    gcr::Program program;
    gcr::ProgramOptions po;
    po.exact = request.exact;
    po.natives = request.natives;
    if (!gcr::build_program(image, symbols, config, po, program, error)) return false;
    std::vector<std::uint8_t> blob;
    if (!translate(program, options, blob, stats, progress, error)) return false;
    if (options.discovered && !request.module_entries.empty())
        source_sha1(image.bytes(), request.module_entries, reinterpret_cast<gcbe_header*>(blob.data())->dol_sha1);
    std::string temp = request.out + ".tmp";
    std::FILE* f = std::fopen(temp.c_str(), "wb");
    if (!f) {
        error = "cannot write " + temp;
        return false;
    }
    bool ok = std::fwrite(blob.data(), 1, blob.size(), f) == blob.size();
    ok = std::fclose(f) == 0 && ok;
    if (!ok || std::rename(temp.c_str(), request.out.c_str()) != 0) {
        std::remove(temp.c_str());
        error = "cannot write " + request.out;
        return false;
    }
    return true;
}

} // namespace gcbe
