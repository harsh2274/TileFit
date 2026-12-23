// Lossless Int16 raster tile codec shared by the CUDA encoder and CPU decoder.
//
// Every tile is self-contained, so tiles can be coded in parallel and damage to
// one tile's payload cannot spread to another. Within a tile:
//   1. Validity (pixel != NoData) is predicted from neighbouring pixels and the
//      lengths of correctly predicted runs are Exp-Golomb coded.
//   2. Valid samples use the LOCO-I median predictor. Residuals (modulo 2^16)
//      are Rice coded with a parameter that adapts per local-activity context.
// Tiles that would not shrink are stored raw. Both CPU and GPU compile exactly
// this code, so their output must be byte-identical.

#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define TILE_FN __host__ __device__ inline
#else
#define TILE_FN inline
#endif

namespace tilecodec {

constexpr std::uint32_t kMagic = 0x31435354u;  // "TSC1", little endian
constexpr std::uint32_t kVersion = 2;
constexpr int kMinTile = 8;
constexpr int kMaxTile = 256;
constexpr int kContexts = 17;
constexpr int kUnaryLimit = 16;
constexpr int kRunOrder = 3;

enum TileMode : std::uint32_t {
    kAllNoData = 0,
    kAllValid = 1,
    kMixed = 2,
    kRaw = 3,
};

struct FileHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t tile_size;
    std::uint32_t has_nodata;
    std::int32_t nodata;
    std::uint32_t tile_count;
    std::uint32_t payload_words;
    std::uint32_t index_check;  // Checksum of the header fields and tile index.
};
static_assert(sizeof(FileHeader) == 40, "unexpected header padding");

struct TileEntry {
    std::uint32_t info;   // payload words << 2 | TileMode
    std::uint32_t check;  // checksum of the payload words
};
static_assert(sizeof(TileEntry) == 8, "unexpected index padding");

struct TileRect {
    int x;
    int y;
    int width;
    int height;
};

TILE_FN std::uint32_t mixCheck(std::uint32_t check, std::uint32_t word) {
    check ^= word;
    check *= 0x9E3779B1u;  // Odd multiplier: each step is a bijection.
    return check ^ (check >> 15);
}

TILE_FN int minInt(int a, int b) { return a < b ? a : b; }
TILE_FN int maxInt(int a, int b) { return a > b ? a : b; }

TILE_FN int bitLength(std::uint32_t value) {
#if defined(__CUDA_ARCH__)
    return 32 - __clz(static_cast<int>(value));
#else
    int length = 0;
    while (value != 0) {
        ++length;
        value >>= 1;
    }
    return length;
#endif
}

TILE_FN TileRect tileRect(int width, int height, int tile_size, int index) {
    const int across = (width + tile_size - 1) / tile_size;
    TileRect rect;
    rect.x = (index % across) * tile_size;
    rect.y = (index / across) * tile_size;
    rect.width = minInt(tile_size, width - rect.x);
    rect.height = minInt(tile_size, height - rect.y);
    return rect;
}

TILE_FN std::uint32_t rawWords(const TileRect& rect) {
    return static_cast<std::uint32_t>(rect.width * rect.height + 1) / 2;
}

struct BitWriter {
    std::uint32_t* words;
    std::uint32_t capacity;
    std::uint32_t count = 0;  // Keeps counting past capacity to flag overflow.
    std::uint32_t check = 0;
    std::uint64_t buffer = 0;
    int bits = 0;

    TILE_FN BitWriter(std::uint32_t* output, std::uint32_t limit)
        : words(output), capacity(limit) {}

    TILE_FN void putWord(std::uint32_t word) {
        if (count < capacity) {
            words[count] = word;
        }
        ++count;
        check = mixCheck(check, word);
    }

    // length must be in [1, 32] and value must fit in length bits.
    TILE_FN void put(std::uint32_t value, int length) {
        buffer = (buffer << length) | value;
        bits += length;
        if (bits >= 32) {
            bits -= 32;
            putWord(static_cast<std::uint32_t>(buffer >> bits));
        }
    }

    TILE_FN void finish() {
        if (bits > 0) {
            putWord(static_cast<std::uint32_t>(buffer << (32 - bits)));
            bits = 0;
        }
    }
};

struct BitReader {
    const std::uint32_t* words;
    std::uint32_t count;
    std::uint32_t position = 0;
    std::uint64_t buffer = 0;
    int bits = 0;
    bool failed = false;

    TILE_FN BitReader(const std::uint32_t* input, std::uint32_t word_count)
        : words(input), count(word_count) {}

    TILE_FN std::uint32_t get(int length) {  // length in [1, 32]
        if (bits < length) {
            std::uint32_t word = 0;
            if (position < count) {
                word = words[position++];
            } else {
                failed = true;
            }
            buffer = (buffer << 32) | word;
            bits += 32;
        }
        bits -= length;
        return static_cast<std::uint32_t>(
            (buffer >> bits) & ((std::uint64_t{1} << length) - 1));
    }
};

TILE_FN void putRun(BitWriter& writer, std::uint32_t run) {
    const std::uint32_t value = run + (1u << kRunOrder);
    const int length = bitLength(value);
    const int zeros = length - kRunOrder - 1;
    if (zeros > 0) {
        writer.put(0, zeros);
    }
    writer.put(value, length);
}

TILE_FN std::uint32_t getRun(BitReader& reader) {
    int zeros = 0;
    while (reader.get(1) == 0) {
        if (++zeros > 20 || reader.failed) {
            reader.failed = true;
            return 0;
        }
    }
    const int low_bits = zeros + kRunOrder;
    return ((1u << low_bits) | reader.get(low_bits)) - (1u << kRunOrder);
}

// Adaptive Rice coder state. Contexts start at the magnitude they imply, which
// matters because a small tile gives each context few samples to learn from.
struct RiceModel {
    std::uint32_t sum[kContexts];
    std::uint32_t seen[kContexts];

    TILE_FN RiceModel() {
        for (int context = 0; context < kContexts; ++context) {
            sum[context] = 1u << context;
            seen[context] = 1;
        }
    }

    TILE_FN int parameter(int context) const {
        const std::uint32_t n = seen[context];
        const std::uint32_t total = sum[context];
        // floor(log2(mean)) is within a few percent of the best Rice parameter.
        int k = bitLength(total) - bitLength(n);
        if (k > 0 && (n << k) > total) {
            --k;
        }
        if (k < 0) {
            k = 0;
        }
        return k > 15 ? 15 : k;
    }

    TILE_FN void update(int context, std::uint32_t symbol) {
        sum[context] += symbol;
        if (++seen[context] == 64) {
            sum[context] = (sum[context] + 1) >> 1;
            seen[context] = 32;
        }
    }
};

TILE_FN void putRice(BitWriter& writer, std::uint32_t symbol, int k) {
    const std::uint32_t quotient = symbol >> k;
    if (quotient < static_cast<std::uint32_t>(kUnaryLimit)) {
        // quotient zeros, a one, then k remainder bits: at most 31 bits.
        writer.put((1u << k) | (symbol & ((1u << k) - 1)),
                   static_cast<int>(quotient) + 1 + k);
    } else {
        writer.put(0, kUnaryLimit);
        writer.put(symbol, 16);
    }
}

TILE_FN std::uint32_t getRice(BitReader& reader, int k) {
    int quotient = 0;
    while (quotient < kUnaryLimit && reader.get(1) == 0) {
        ++quotient;
    }
    if (quotient == kUnaryLimit) {
        return reader.get(16);
    }
    const std::uint32_t high = static_cast<std::uint32_t>(quotient) << k;
    return k == 0 ? high : high | reader.get(k);
}

TILE_FN std::uint32_t zigzag(int residual) {
    const std::int32_t wrapped = static_cast<std::int16_t>(residual);
    return (static_cast<std::uint32_t>(wrapped) << 1 ^
            static_cast<std::uint32_t>(wrapped >> 31)) & 0xFFFFu;
}

TILE_FN int unzigzag(std::uint32_t symbol) {
    return static_cast<int>(symbol >> 1) ^ -static_cast<int>(symbol & 1);
}

// Sliding causal neighbourhood. Encoder and decoder both use this class, which
// is what keeps their predictions identical.
struct Neighbours {
    const std::int16_t* image;
    std::size_t stride;
    TileRect rect;
    bool has_nodata;
    int nodata;
    const std::int16_t* above = nullptr;
    int west = 0, north = 0, north_west = 0, north_east = 0;
    bool west_ok = false, north_ok = false;
    bool north_west_ok = false, north_east_ok = false;

    TILE_FN Neighbours(const std::int16_t* pixels, std::size_t row_stride,
                       const TileRect& tile, bool use_nodata, int nodata_value)
        : image(pixels), stride(row_stride), rect(tile),
          has_nodata(use_nodata), nodata(nodata_value) {}

    TILE_FN bool isValid(int value) const {
        return !has_nodata || value != nodata;
    }

    TILE_FN void startRow(int y) {
        west_ok = north_west_ok = north_ok = north_east_ok = false;
        above = y == 0 ? nullptr
                       : image + static_cast<std::size_t>(rect.y + y - 1) *
                                     stride + rect.x;
        if (above != nullptr) {
            north = above[0];
            north_ok = isValid(north);
            if (rect.width > 1) {
                north_east = above[1];
                north_east_ok = isValid(north_east);
            }
        }
    }

    TILE_FN void advance(int x, int value, bool valid) {
        west = value;
        west_ok = valid;
        north_west = north;
        north_west_ok = north_ok;
        north = north_east;
        north_ok = north_east_ok;
        north_east_ok = false;
        if (above != nullptr && x + 2 < rect.width) {
            north_east = above[x + 2];
            north_east_ok = isValid(north_east);
        }
    }

    // Binary form of the median predictor.
    TILE_FN bool predictValid(int x, int y) const {
        if (y == 0) {
            return x == 0 || west_ok;
        }
        if (x == 0) {
            return north_ok;
        }
        return west_ok == north_ok ? west_ok : !north_west_ok;
    }

    // last is the most recent valid sample, used when no neighbour is valid.
    TILE_FN int predict(int last, int& context) const {
        const int a = west_ok ? west : north_ok ? north
                                     : north_east_ok ? north_east : last;
        const int b = north_ok ? north : north_east_ok ? north_east : a;
        const int c = north_west_ok ? north_west : b;
        const int d = north_east_ok ? north_east : b;
        const int high = maxInt(a, b);
        const int low = minInt(a, b);
        const int activity = (a > c ? a - c : c - a) + (b > c ? b - c : c - b) +
                             (d > b ? d - b : b - d);
        context = minInt(bitLength(static_cast<std::uint32_t>(activity)),
                         kContexts - 1);
        return c >= high ? low : c <= low ? high : a + b - c;
    }
};

// Encodes one tile. output must hold rawWords(rect) words.
TILE_FN TileEntry encodeTile(const std::int16_t* image, std::size_t stride,
                             const TileRect& rect, bool has_nodata, int nodata,
                             std::uint32_t* output) {
    const std::uint32_t raw_words = rawWords(rect);
    const std::int16_t* origin =
        image + static_cast<std::size_t>(rect.y) * stride + rect.x;
    BitWriter writer(output, raw_words);
    std::uint32_t mode = kAllValid;

    if (has_nodata) {
        // One pass codes the validity map and counts valid samples.
        Neighbours near(image, stride, rect, true, nodata);
        std::uint32_t run = 0;
        int valid_count = 0;
        for (int y = 0; y < rect.height; ++y) {
            const std::int16_t* row = origin + static_cast<std::size_t>(y) * stride;
            near.startRow(y);
            for (int x = 0; x < rect.width; ++x) {
                const int value = row[x];
                const bool valid = value != nodata;
                valid_count += valid;
                if (valid == near.predictValid(x, y)) {
                    ++run;
                } else {
                    putRun(writer, run);
                    run = 0;
                }
                near.advance(x, value, valid);
            }
        }
        if (valid_count == 0) {
            return TileEntry{kAllNoData, 0};
        }
        if (valid_count == rect.width * rect.height) {
            writer = BitWriter(output, raw_words);
        } else {
            mode = kMixed;
            putRun(writer, run);
        }
    }

    RiceModel model;
    Neighbours near(image, stride, rect, has_nodata, nodata);
    int last = 0;
    for (int y = 0; y < rect.height && writer.count < raw_words; ++y) {
        const std::int16_t* row = origin + static_cast<std::size_t>(y) * stride;
        near.startRow(y);
        for (int x = 0; x < rect.width; ++x) {
            const int value = row[x];
            const bool valid = near.isValid(value);
            if (valid) {
                int context;
                const int predicted = near.predict(last, context);
                const std::uint32_t symbol = zigzag(value - predicted);
                putRice(writer, symbol, model.parameter(context));
                model.update(context, symbol);
                last = value;
            }
            near.advance(x, value, valid);
        }
    }
    writer.finish();

    if (writer.count >= raw_words) {
        BitWriter raw(output, raw_words);
        for (int y = 0; y < rect.height; ++y) {
            const std::int16_t* row = origin + static_cast<std::size_t>(y) * stride;
            for (int x = 0; x < rect.width; ++x) {
                raw.put(static_cast<std::uint16_t>(row[x]), 16);
            }
        }
        raw.finish();
        return TileEntry{raw_words << 2 | kRaw, raw.check};
    }
    return TileEntry{writer.count << 2 | mode, writer.check};
}

TILE_FN void fillTile(std::int16_t* image, std::size_t stride,
                      const TileRect& rect, int value) {
    for (int y = 0; y < rect.height; ++y) {
        std::int16_t* row =
            image + static_cast<std::size_t>(rect.y + y) * stride + rect.x;
        for (int x = 0; x < rect.width; ++x) {
            row[x] = static_cast<std::int16_t>(value);
        }
    }
}

// Decodes one tile. Returns false, leaving the tile contents unspecified, if
// the payload is damaged. Never accesses memory outside the payload or tile.
TILE_FN bool decodeTile(const std::uint32_t* payload, const TileEntry& entry,
                        std::int16_t* image, std::size_t stride,
                        const TileRect& rect, bool has_nodata, int nodata) {
    const std::uint32_t mode = entry.info & 3u;
    const std::uint32_t words = entry.info >> 2;
    std::uint32_t check = 0;
    for (std::uint32_t index = 0; index < words; ++index) {
        check = mixCheck(check, payload[index]);
    }
    if (check != entry.check || (!has_nodata && mode != kAllValid && mode != kRaw)) {
        return false;
    }
    if (mode == kAllNoData) {
        fillTile(image, stride, rect, nodata);
        return words == 0;
    }

    BitReader reader(payload, words);
    std::int16_t* origin =
        image + static_cast<std::size_t>(rect.y) * stride + rect.x;
    if (mode == kRaw) {
        for (int y = 0; y < rect.height; ++y) {
            for (int x = 0; x < rect.width; ++x) {
                origin[static_cast<std::size_t>(y) * stride + x] =
                    static_cast<std::int16_t>(reader.get(16));
            }
        }
        return !reader.failed && reader.position == words;
    }

    if (mode == kMixed) {
        // Mark valid pixels with any non-NoData value, then overwrite them.
        const int marker = nodata == 0 ? 1 : 0;
        Neighbours near(image, stride, rect, true, nodata);
        std::uint32_t run = getRun(reader);
        for (int y = 0; y < rect.height; ++y) {
            near.startRow(y);
            for (int x = 0; x < rect.width; ++x) {
                bool valid = near.predictValid(x, y);
                if (run == 0) {
                    valid = !valid;
                    run = getRun(reader);
                } else {
                    --run;
                }
                if (reader.failed) {
                    return false;
                }
                const int value = valid ? marker : nodata;
                origin[static_cast<std::size_t>(y) * stride + x] =
                    static_cast<std::int16_t>(value);
                near.advance(x, value, valid);
            }
        }
        if (run != 0) {
            return false;
        }
    }

    RiceModel model;
    Neighbours near(image, stride, rect, mode == kMixed, nodata);
    int last = 0;
    for (int y = 0; y < rect.height; ++y) {
        std::int16_t* row = origin + static_cast<std::size_t>(y) * stride;
        near.startRow(y);
        for (int x = 0; x < rect.width; ++x) {
            const bool valid = mode != kMixed || row[x] != nodata;
            if (valid) {
                int context;
                const int predicted = near.predict(last, context);
                const std::uint32_t symbol =
                    getRice(reader, model.parameter(context));
                if (reader.failed) {
                    return false;
                }
                model.update(context, symbol);
                last = static_cast<std::int16_t>(predicted + unzigzag(symbol));
                row[x] = static_cast<std::int16_t>(last);
            }
            near.advance(x, row[x], valid);
        }
    }
    return reader.position == words;
}

}  // namespace tilecodec
