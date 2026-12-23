// Lossless codec for co-registered UInt16 bands, built on tile_codec.h.
//
// Each unit is one band of one tile. The encoder fits up to kBandTaps linear
// prediction weights to the unit by least squares and stores them, using
// neighbours in the same band, the previous band (including pixels to the right
// and below, which the decoder already has) and the band before that.
// Residuals are Rice coded in contexts chosen from neighbouring residuals.
//
// Encoding a unit only reads original pixels, so all units encode in parallel.
// Decoding needs the same tile in earlier bands, never another tile.
#pragma once

#include "tile_codec.h"

namespace tilecodec {

constexpr std::uint32_t kBandMagic = 0x31434254u;  // "TBC1", little endian
constexpr std::uint32_t kBandVersion = 1;
constexpr int kBandTile = 64;
constexpr int kBandTaps = 12;
constexpr int kOwnTaps = 5;       // Taps in the band being coded.
constexpr int kWeightBits = 12;   // Fractional bits of a stored weight.
constexpr int kFitRowStep = 2;    // Fit on every second row to save time.

// Least-squares sums: tap products (row >= column), then tap-target products.
// Row r starts at r * (r + 1) / 2 in a packed triangle with the target as the
// last row, so dropping taps simply leaves entries unused.
constexpr int kBandSums = (kBandTaps + 1) * (kBandTaps + 2) / 2 - 1;

TILE_FN int sumIndex(int row, int column) {
    return row * (row + 1) / 2 + column;
}

// Mode 0 (kAllNoData) means every sample is zero, which is Landsat fill.

TILE_FN int tapCount(int band) {
    return band == 0 ? kOwnTaps : band == 1 ? kOwnTaps + 6 : kBandTaps;
}

struct BandTile {
    const std::uint16_t* band;   // Tile origin in the band being coded.
    std::size_t stride;
    std::size_t band_samples;    // Distance between bands.
    int width;
    int height;
    int index;                   // Band number.

    TILE_FN int at(int back, int y, int x) const {
        return *(band - static_cast<std::size_t>(back) * band_samples +
                 static_cast<std::size_t>(y) * stride + x);
    }

    // Reference sample: the west neighbour, or north in the first column.
    TILE_FN int base(int back, int y, int x) const {
        return x > 0 ? at(back, y, x - 1) : at(back, y - 1, x);
    }

    // Predictor inputs, all relative to base(). Not defined at (0, 0).
    TILE_FN void inputs(int y, int x, int* tap) const {
        const int own = base(0, y, x);
        const int left = x > 0 ? x - 1 : 0;
        const int right = x + 1 < width ? x + 1 : x;
        tap[0] = y > 0 ? at(0, y - 1, x) - own : 0;
        tap[1] = y > 0 ? at(0, y - 1, left) - own : 0;
        tap[2] = y > 0 ? at(0, y - 1, right) - own : 0;
        tap[3] = x > 1 ? at(0, y, x - 2) - own : 0;
        tap[4] = y > 1 ? at(0, y - 2, x) - own : 0;
        if (index >= 1) {
            const int previous = base(1, y, x);
            const int above = y > 0 ? y - 1 : 0;
            const int below = y + 1 < height ? y + 1 : y;
            tap[5] = at(1, y, x) - previous;
            tap[6] = at(1, above, x) - previous;
            tap[7] = at(1, above, left) - previous;
            tap[8] = at(1, above, right) - previous;
            tap[9] = at(1, y, right) - previous;
            tap[10] = at(1, below, x) - previous;
        }
        if (index >= 2) {
            tap[11] = at(2, y, x) - base(2, y, x);
        }
    }

    TILE_FN int predict(int y, int x, const std::int32_t* weights,
                        int taps) const {
        if (x == 0 && y == 0) {
            return index > 0 ? at(1, 0, 0) : 0;
        }
        int tap[kBandTaps];
        inputs(y, x, tap);
        std::int64_t sum = std::int64_t{1} << (kWeightBits - 1);
        for (int i = 0; i < taps; ++i) {
            sum += static_cast<std::int64_t>(weights[i]) * tap[i];
        }
        const std::int64_t value = base(0, y, x) + (sum >> kWeightBits);
        return value < 0 ? 0 : value > 65535 ? 65535 : static_cast<int>(value);
    }
};

// Solves the regularised normal equations. Sums are exact integers; only this
// small solve uses floating point, and the decoder never repeats it.
TILE_FN void solveWeights(const std::int64_t* sums, int taps,
                          std::int32_t* weights) {
    double matrix[kBandTaps][kBandTaps + 1];
    for (int row = 0; row < taps; ++row) {
        for (int column = 0; column < taps; ++column) {
            matrix[row][column] = static_cast<double>(
                sums[column <= row ? sumIndex(row, column)
                                   : sumIndex(column, row)]);
        }
        matrix[row][taps] = static_cast<double>(sums[sumIndex(kBandTaps, row)]);
        matrix[row][row] = matrix[row][row] * 1.0001 + 1.0;
    }
    for (int pivot = 0; pivot < taps; ++pivot) {
        for (int row = pivot + 1; row < taps; ++row) {
            const double factor = matrix[row][pivot] / matrix[pivot][pivot];
            for (int column = pivot; column <= taps; ++column) {
                matrix[row][column] -= factor * matrix[pivot][column];
            }
        }
    }
    double solution[kBandTaps];
    for (int row = taps - 1; row >= 0; --row) {
        double value = matrix[row][taps];
        for (int column = row + 1; column < taps; ++column) {
            value -= matrix[row][column] * solution[column];
        }
        solution[row] = value / matrix[row][row];
        const double scaled = solution[row] * (1 << kWeightBits);
        weights[row] = scaled >= 32767.0    ? 32767
                       : scaled <= -32767.0 ? -32767
                                            : static_cast<std::int32_t>(
                                                  scaled + (scaled < 0 ? -0.5 : 0.5));
    }
}

TILE_FN bool isFitted(int y, int x) { return x > 0 || y > 0; }

// The GPU encoder computes these same integer sums with its own kernel.
TILE_FN void accumulateSums(const BandTile& tile, std::int64_t* sums) {
    const int taps = tapCount(tile.index);
    for (int i = 0; i < kBandSums; ++i) {
        sums[i] = 0;
    }
    for (int y = 0; y < tile.height; y += kFitRowStep) {
        for (int x = 0; x < tile.width; ++x) {
            if (!isFitted(y, x)) {
                continue;
            }
            int tap[kBandTaps];
            tile.inputs(y, x, tap);
            const int target = tile.at(0, y, x) - tile.base(0, y, x);
            for (int row = 0; row < taps; ++row) {
                const std::int64_t value = tap[row];
                for (int column = 0; column <= row; ++column) {
                    sums[sumIndex(row, column)] += value * tap[column];
                }
                sums[sumIndex(kBandTaps, row)] += value * target;
            }
        }
    }
}

// Residual magnitudes of the causal neighbours select the coding context.
struct ErrorRow {
    std::uint16_t row[kBandTile];
    std::uint32_t west = 0;
    std::uint32_t north_west = 0;

    TILE_FN int context(int y, int x, int width) const {
        if (x == 0 && y == 0) {
            return kContexts - 1;
        }
        const std::uint32_t north = y > 0 ? row[x] : west;
        const std::uint32_t left = x > 0 ? west : north;
        const std::uint32_t corner = x > 0 && y > 0 ? north_west : north;
        const std::uint32_t right = y > 0 && x + 1 < width ? row[x + 1] : north;
        return minInt(bitLength(2 * (left + north) + corner + right),
                      kContexts - 1);
    }

    TILE_FN void store(int x, std::uint32_t symbol) {
        north_west = row[x];
        row[x] = static_cast<std::uint16_t>(symbol);
        west = symbol;
    }
};

TILE_FN TileEntry encodeBandTile(const BandTile& tile, const std::int64_t* sums,
                                 std::uint32_t* output) {
    const std::uint32_t raw_words =
        static_cast<std::uint32_t>(tile.width * tile.height + 1) / 2;
    std::uint32_t any = 0;
    for (int y = 0; y < tile.height && any == 0; ++y) {
        for (int x = 0; x < tile.width; ++x) {
            any |= static_cast<std::uint32_t>(tile.at(0, y, x));
        }
    }
    if (any == 0) {
        return TileEntry{kAllNoData, 0};
    }

    BitWriter writer(output, raw_words);
    const int taps = tapCount(tile.index);
    std::int32_t weights[kBandTaps];
    solveWeights(sums, taps, weights);
    for (int i = 0; i < taps; ++i) {
        writer.put(static_cast<std::uint32_t>(weights[i]) & 0xFFFFu, 16);
    }
    RiceModel model;
    ErrorRow errors;
    for (int y = 0; y < tile.height && writer.count < raw_words; ++y) {
        for (int x = 0; x < tile.width; ++x) {
            const std::uint32_t symbol =
                zigzag(tile.at(0, y, x) - tile.predict(y, x, weights, taps));
            const int context = errors.context(y, x, tile.width);
            putRice(writer, symbol, model.parameter(context));
            model.update(context, symbol);
            errors.store(x, symbol);
        }
    }
    writer.finish();
    if (writer.count < raw_words) {
        return TileEntry{writer.count << 2 | kAllValid, writer.check};
    }

    BitWriter raw(output, raw_words);
    for (int y = 0; y < tile.height; ++y) {
        for (int x = 0; x < tile.width; ++x) {
            raw.put(static_cast<std::uint32_t>(tile.at(0, y, x)), 16);
        }
    }
    raw.finish();
    return TileEntry{raw_words << 2 | kRaw, raw.check};
}

// Decodes one band of one tile in place; earlier bands must be decoded already.
// Returns false, leaving the unit unspecified, if the payload is damaged.
TILE_FN bool decodeBandTile(const std::uint32_t* payload, const TileEntry& entry,
                            const BandTile& tile, std::uint16_t* origin) {
    const std::uint32_t mode = entry.info & 3u;
    const std::uint32_t words = entry.info >> 2;
    std::uint32_t check = 0;
    for (std::uint32_t index = 0; index < words; ++index) {
        check = mixCheck(check, payload[index]);
    }
    if (check != entry.check || mode == kMixed) {
        return false;
    }
    if (mode == kAllNoData) {
        for (int y = 0; y < tile.height; ++y) {
            for (int x = 0; x < tile.width; ++x) {
                origin[static_cast<std::size_t>(y) * tile.stride + x] = 0;
            }
        }
        return words == 0;
    }

    BitReader reader(payload, words);
    const int taps = tapCount(tile.index);
    std::int32_t weights[kBandTaps];
    if (mode == kAllValid) {
        for (int i = 0; i < taps; ++i) {
            weights[i] = static_cast<std::int16_t>(reader.get(16));
        }
    }
    RiceModel model;
    ErrorRow errors;
    for (int y = 0; y < tile.height; ++y) {
        std::uint16_t* row = origin + static_cast<std::size_t>(y) * tile.stride;
        for (int x = 0; x < tile.width; ++x) {
            if (mode == kRaw) {
                row[x] = static_cast<std::uint16_t>(reader.get(16));
            } else {
                const int context = errors.context(y, x, tile.width);
                const std::uint32_t symbol =
                    getRice(reader, model.parameter(context));
                model.update(context, symbol);
                errors.store(x, symbol);
                row[x] = static_cast<std::uint16_t>(
                    tile.predict(y, x, weights, taps) + unzigzag(symbol));
            }
        }
        if (reader.failed) {
            return false;
        }
    }
    return !reader.failed && reader.position == words;
}

}  // namespace tilecodec
