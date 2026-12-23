// File layout and multithreaded CPU paths shared by both codecs. A codec is
// described by a spec type: RasterSpec here, BandSpec in band_codec_host.h.
#pragma once

#include "tile_codec.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace tilecodec {

struct RasterSpec {
    using Pixel = std::int16_t;
    using Header = FileHeader;

    int width;
    int height;
    int tile_size;
    bool has_nodata;
    int nodata;

    int tileCount() const {
        return ((width + tile_size - 1) / tile_size) *
               ((height + tile_size - 1) / tile_size);
    }
    int unitCount() const { return tileCount(); }
    std::size_t pixelCount() const {
        return static_cast<std::size_t>(width) * height;
    }
    std::size_t slotWords() const {
        return (static_cast<std::size_t>(tile_size) * tile_size + 1) / 2;
    }
};

TILE_FN TileEntry encodeUnit(const RasterSpec& spec, const std::int16_t* pixels,
                             int index, std::uint32_t* output) {
    return encodeTile(pixels, spec.width,
                      tileRect(spec.width, spec.height, spec.tile_size, index),
                      spec.has_nodata, spec.nodata, output);
}

inline void validateSpec(const RasterSpec& spec) {
    if (spec.width < 1 || spec.height < 1 || spec.width > (1 << 20) ||
        spec.height > (1 << 20) || spec.tile_size < kMinTile ||
        spec.tile_size > kMaxTile ||
        spec.pixelCount() > (std::size_t{1} << 30) ||
        (spec.has_nodata &&
         (spec.nodata < std::numeric_limits<std::int16_t>::min() ||
          spec.nodata > std::numeric_limits<std::int16_t>::max()))) {
        throw std::runtime_error("Unsupported raster size, tile size, or NoData.");
    }
}

// Runs work(first, last) over [0, count) in small chunks on `threads` threads.
template <typename Work>
void parallelFor(int count, int threads, const Work& work) {
    constexpr int kChunk = 16;
    std::atomic<int> next{0};
    const auto run = [&]() {
        for (int first = next.fetch_add(kChunk); first < count;
             first = next.fetch_add(kChunk)) {
            work(first, std::min(first + kChunk, count));
        }
    };
    std::vector<std::thread> pool;
    for (int index = 1; index < threads; ++index) {
        pool.emplace_back(run);
    }
    run();
    for (std::thread& thread : pool) {
        thread.join();
    }
}

// Header types end with index_check, which this computes.
template <typename Header>
std::uint32_t indexCheck(const Header& header, const TileEntry* entries,
                         int count) {
    std::uint32_t fields[sizeof(Header) / 4];
    std::memcpy(fields, &header, sizeof(header));
    std::uint32_t check = 0;
    for (std::size_t index = 0; index + 1 < sizeof(Header) / 4; ++index) {
        check = mixCheck(check, fields[index]);
    }
    for (int index = 0; index < count; ++index) {
        check = mixCheck(check, entries[index].info);
        check = mixCheck(check, entries[index].check);
    }
    return check;
}

// Turns tile sizes into payload offsets; returns the total word count.
inline std::uint32_t payloadOffsets(const TileEntry* entries, int count,
                                    std::uint32_t* offsets) {
    std::uint64_t total = 0;
    for (int index = 0; index < count; ++index) {
        offsets[index] = static_cast<std::uint32_t>(total);
        total += entries[index].info >> 2;
        if (total > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("Encoded payload is too large.");
        }
    }
    return static_cast<std::uint32_t>(total);
}

template <typename Spec>
std::size_t payloadStart(const Spec& spec) {
    return sizeof(typename Spec::Header) +
           static_cast<std::size_t>(spec.unitCount()) * sizeof(TileEntry);
}

inline FileHeader makeHeader(const RasterSpec& spec,
                             std::uint32_t payload_words) {
    FileHeader header{};
    header.magic = kMagic;
    header.version = kVersion;
    header.width = static_cast<std::uint32_t>(spec.width);
    header.height = static_cast<std::uint32_t>(spec.height);
    header.tile_size = static_cast<std::uint32_t>(spec.tile_size);
    header.has_nodata = spec.has_nodata ? 1 : 0;
    header.nodata = spec.has_nodata ? spec.nodata : 0;
    header.tile_count = static_cast<std::uint32_t>(spec.tileCount());
    header.payload_words = payload_words;
    return header;
}

// Writes the header; entries must already be in place after it.
template <typename Spec>
void writeHeader(const Spec& spec, std::uint32_t payload_words,
                 std::uint8_t* file) {
    typename Spec::Header header = makeHeader(spec, payload_words);
    header.index_check = indexCheck(
        header, reinterpret_cast<const TileEntry*>(file + sizeof(header)),
        spec.unitCount());
    std::memcpy(file, &header, sizeof(header));
}

// scratch is reused between calls so benchmarks do not time page faults.
template <typename Spec>
std::vector<std::uint8_t> encodeCpu(const typename Spec::Pixel* pixels,
                                    const Spec& spec, int threads,
                                    std::vector<std::uint32_t>& scratch) {
    validateSpec(spec);
    const int count = spec.unitCount();
    const std::size_t slot = spec.slotWords();
    scratch.resize(slot * count);
    std::vector<TileEntry> entries(count);
    parallelFor(count, threads, [&](int first, int last) {
        for (int index = first; index < last; ++index) {
            entries[index] =
                encodeUnit(spec, pixels, index, scratch.data() + slot * index);
        }
    });

    std::vector<std::uint32_t> offsets(count);
    const std::uint32_t words =
        payloadOffsets(entries.data(), count, offsets.data());
    const std::size_t start = payloadStart(spec);
    std::vector<std::uint8_t> file(start + std::size_t{words} * 4);
    std::memcpy(file.data() + sizeof(typename Spec::Header), entries.data(),
                entries.size() * sizeof(TileEntry));
    writeHeader(spec, words, file.data());
    parallelFor(count, threads, [&](int first, int last) {
        for (int index = first; index < last; ++index) {
            std::memcpy(file.data() + start + std::size_t{offsets[index]} * 4,
                        scratch.data() + slot * index,
                        std::size_t{entries[index].info >> 2} * 4);
        }
    });
    return file;
}

struct DecodeResult {
    RasterSpec spec;
    std::vector<std::int16_t> pixels;
    int damaged_tiles;  // Filled with NoData, or zero if none is defined.
};

// Throws if the header or tile index is damaged; isolates damaged payloads.
inline DecodeResult decodeCpu(const std::vector<std::uint8_t>& file,
                              int threads) {
    FileHeader header;
    if (file.size() < sizeof(header)) {
        throw std::runtime_error("Encoded file is truncated.");
    }
    std::memcpy(&header, file.data(), sizeof(header));
    if (header.magic != kMagic || header.version != kVersion ||
        header.width > (1u << 20) || header.height > (1u << 20) ||
        header.tile_size > static_cast<std::uint32_t>(kMaxTile)) {
        throw std::runtime_error("Not a supported tile-codec file.");
    }
    DecodeResult result{};
    RasterSpec& spec = result.spec;
    spec = RasterSpec{static_cast<int>(header.width),
                      static_cast<int>(header.height),
                      static_cast<int>(header.tile_size),
                      header.has_nodata != 0, header.nodata};
    validateSpec(spec);
    const int count = spec.tileCount();
    const std::size_t start = payloadStart(spec);
    if (header.tile_count != static_cast<std::uint32_t>(count) ||
        file.size() < start) {
        throw std::runtime_error("Encoded file has an invalid tile index.");
    }
    std::vector<TileEntry> entries(count);
    std::memcpy(entries.data(), file.data() + sizeof(header),
                entries.size() * sizeof(TileEntry));
    std::vector<std::uint32_t> offsets(count);
    if (indexCheck(header, entries.data(), count) != header.index_check ||
        payloadOffsets(entries.data(), count, offsets.data()) !=
            header.payload_words) {
        throw std::runtime_error("Encoded header or tile index is damaged.");
    }

    // A truncated downlink still yields the tiles that arrived in full.
    const std::size_t available = (file.size() - start) / 4;
    std::vector<std::uint32_t> payload(available);
    if (available != 0) {
        std::memcpy(payload.data(), file.data() + start, available * 4);
    }
    result.pixels.resize(spec.pixelCount());
    std::atomic<int> damaged{0};
    parallelFor(count, threads, [&](int first, int last) {
        for (int index = first; index < last; ++index) {
            const TileRect rect =
                tileRect(spec.width, spec.height, spec.tile_size, index);
            const std::size_t end =
                std::size_t{offsets[index]} + (entries[index].info >> 2);
            if (end > available ||
                !decodeTile(payload.data() + offsets[index], entries[index],
                            result.pixels.data(), spec.width, rect,
                            spec.has_nodata, spec.nodata)) {
                fillTile(result.pixels.data(), spec.width, rect,
                         spec.has_nodata ? spec.nodata : 0);
                ++damaged;
            }
        }
    });
    result.damaged_tiles = damaged;
    return result;
}

}  // namespace tilecodec
