// File layout and CPU decoding for band_codec.h.
#pragma once

#include "band_codec.h"
#include "tile_codec_host.h"

namespace tilecodec {

struct BandHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t bands;
    std::uint32_t payload_words;
    std::uint32_t index_check;
};
static_assert(sizeof(BandHeader) == 28, "unexpected header padding");

// Units are ordered band by band, then tile by tile.
struct BandSpec {
    using Pixel = std::uint16_t;
    using Header = BandHeader;

    int width;
    int height;
    int bands;

    int tileCount() const {
        return ((width + kBandTile - 1) / kBandTile) *
               ((height + kBandTile - 1) / kBandTile);
    }
    int unitCount() const { return tileCount() * bands; }
    std::size_t pixelCount() const {
        return static_cast<std::size_t>(width) * height * bands;
    }
    std::size_t slotWords() const { return kBandTile * kBandTile / 2; }
};

TILE_FN BandTile bandTile(const BandSpec& spec, const std::uint16_t* pixels,
                          int tile, int band) {
    const TileRect rect = tileRect(spec.width, spec.height, kBandTile, tile);
    BandTile unit;
    unit.stride = spec.width;
    unit.band_samples = static_cast<std::size_t>(spec.width) * spec.height;
    unit.band = pixels + unit.band_samples * band +
                static_cast<std::size_t>(rect.y) * spec.width + rect.x;
    unit.width = rect.width;
    unit.height = rect.height;
    unit.index = band;
    return unit;
}

TILE_FN TileEntry encodeUnit(const BandSpec& spec, const std::uint16_t* pixels,
                             int index, std::uint32_t* output) {
    const int tiles = ((spec.width + kBandTile - 1) / kBandTile) *
                      ((spec.height + kBandTile - 1) / kBandTile);
    const BandTile tile = bandTile(spec, pixels, index % tiles, index / tiles);
    std::int64_t sums[kBandSums];
    accumulateSums(tile, sums);
    return encodeBandTile(tile, sums, output);
}

inline void validateSpec(const BandSpec& spec) {
    if (spec.width < 1 || spec.height < 1 || spec.bands < 1 ||
        spec.width > (1 << 20) || spec.height > (1 << 20) ||
        spec.bands > 1024 ||
        static_cast<std::uint64_t>(spec.width) * spec.height >
            (std::uint64_t{1} << 30) / spec.bands) {
        throw std::runtime_error("Unsupported raster size or band count.");
    }
}

inline BandHeader makeHeader(const BandSpec& spec, std::uint32_t payload_words) {
    return BandHeader{kBandMagic,
                      kBandVersion,
                      static_cast<std::uint32_t>(spec.width),
                      static_cast<std::uint32_t>(spec.height),
                      static_cast<std::uint32_t>(spec.bands),
                      payload_words,
                      0};
}

struct BandDecodeResult {
    BandSpec spec;
    std::vector<std::uint16_t> pixels;
    int damaged_units;  // Set to zero, along with later bands of that tile.
};

// Throws if the header or index is damaged; isolates damaged payloads.
inline BandDecodeResult decodeBandsCpu(const std::vector<std::uint8_t>& file,
                                       int threads) {
    BandHeader header;
    if (file.size() < sizeof(header)) {
        throw std::runtime_error("Encoded file is truncated.");
    }
    std::memcpy(&header, file.data(), sizeof(header));
    if (header.magic != kBandMagic || header.version != kBandVersion ||
        header.width > (1u << 20) || header.height > (1u << 20) ||
        header.bands > 1024) {
        throw std::runtime_error("Not a supported band-codec file.");
    }
    BandDecodeResult result{};
    result.spec = BandSpec{static_cast<int>(header.width),
                           static_cast<int>(header.height),
                           static_cast<int>(header.bands)};
    const BandSpec& spec = result.spec;
    validateSpec(spec);
    const int count = spec.unitCount();
    const std::size_t start = payloadStart(spec);
    if (file.size() < start) {
        throw std::runtime_error("Encoded file has an invalid index.");
    }
    std::vector<TileEntry> entries(count);
    std::memcpy(entries.data(), file.data() + sizeof(header),
                entries.size() * sizeof(TileEntry));
    std::vector<std::uint32_t> offsets(count);
    if (indexCheck(header, entries.data(), count) != header.index_check ||
        payloadOffsets(entries.data(), count, offsets.data()) !=
            header.payload_words) {
        throw std::runtime_error("Encoded header or index is damaged.");
    }

    const std::size_t available = (file.size() - start) / 4;
    std::vector<std::uint32_t> payload(available);
    if (available != 0) {
        std::memcpy(payload.data(), file.data() + start, available * 4);
    }
    result.pixels.resize(spec.pixelCount());
    std::atomic<int> damaged{0};
    const int tiles = spec.tileCount();
    parallelFor(tiles, threads, [&](int first, int last) {
        for (int tile = first; tile < last; ++tile) {
            bool intact = true;
            for (int band = 0; band < spec.bands; ++band) {
                const int index = band * tiles + tile;
                const BandTile unit =
                    bandTile(spec, result.pixels.data(), tile, band);
                std::uint16_t* origin =
                    result.pixels.data() + (unit.band - result.pixels.data());
                const std::size_t end =
                    std::size_t{offsets[index]} + (entries[index].info >> 2);
                intact = intact && end <= available &&
                         decodeBandTile(payload.data() + offsets[index],
                                        entries[index], unit, origin);
                if (!intact) {
                    for (int y = 0; y < unit.height; ++y) {
                        std::fill_n(origin + static_cast<std::size_t>(y) *
                                                 unit.stride,
                                    unit.width, std::uint16_t{0});
                    }
                    ++damaged;
                }
            }
        }
    });
    result.damaged_units = damaged;
    return result;
}

}  // namespace tilecodec
