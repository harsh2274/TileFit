// Reports the lossless size CCSDS 123.0-B-1 would produce, as a reference.
//
// Written from the standard's equations: full prediction mode, neighbour-
// oriented local sums, default weights, and the sample-adaptive entropy coder.
// It counts bits rather than writing a file, and omits the 19-byte header.
//
// Checked against Emporda (https://github.com/gici-uab/emporda), the CCSDS 123
// implementation from Universitat Autonoma de Barcelona: with equal settings,
// sizes agree exactly apart from that header on crops of six Landsat scenes,
// using 3 and 6 previous bands.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using std::int64_t;
constexpr int kDepth = 16;
constexpr int kMaxPrevious = 6;
constexpr int kOmega = 14;          // Weight resolution.
constexpr int kUnaryLimit = 18;

int64_t clamp(int64_t value, int64_t low, int64_t high) {
    return std::max(low, std::min(high, value));
}

int64_t encodedBits(const std::vector<std::uint16_t>& image, int width, int height,
                    int bands, int previous_bands) {
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    std::vector<int> central(image.size());
    int64_t bits = 0;
    for (int band = 0; band < bands; ++band) {
        const std::uint16_t* samples = image.data() + plane * band;
        const int previous = std::min(band, previous_bands);
        const int taps = 3 + previous;
        int64_t weights[3 + kMaxPrevious] = {};
        for (int i = 0; i < previous; ++i) {
            weights[3 + i] = i == 0 ? (int64_t{7} << kOmega) / 8 : weights[2 + i] / 8;
        }
        int64_t counter = 2;
        int64_t accumulator = ((int64_t{3} << 13) - 49) * counter / 128;
        for (int y = 0; y < height; ++y) {
            const std::uint16_t* row = samples + static_cast<std::size_t>(y) * width;
            const std::uint16_t* above = row - width;
            for (int x = 0; x < width; ++x) {
                const std::size_t t = static_cast<std::size_t>(y) * width + x;
                const int sample = row[x];
                int64_t sum = 0;
                if (y == 0) {
                    sum = x > 0 ? 4 * row[x - 1] : 0;
                } else if (x == 0) {
                    sum = 2 * (above[0] + above[width > 1 ? 1 : 0]);
                } else if (x == width - 1) {
                    sum = row[x - 1] + above[x - 1] + 2 * above[x];
                } else {
                    sum = row[x - 1] + above[x - 1] + above[x] + above[x + 1];
                }
                int64_t inputs[3 + kMaxPrevious] = {};
                if (y > 0) {
                    inputs[0] = 4 * above[x] - sum;
                    inputs[1] = x > 0 ? 4 * row[x - 1] - sum : inputs[0];
                    inputs[2] = x > 0 ? 4 * above[x - 1] - sum : inputs[0];
                }
                for (int i = 0; i < previous; ++i) {
                    inputs[3 + i] = central[plane * (band - 1 - i) + t];
                }

                int64_t scaled = 65536;
                if (t == 0) {
                    if (band > 0) {
                        scaled = 2 * image[plane * (band - 1)];
                    }
                } else {
                    int64_t dot = 0;
                    for (int i = 0; i < taps; ++i) {
                        dot += weights[i] * inputs[i];
                    }
                    scaled = clamp(((dot + (sum - 4 * 32768) * (1 << kOmega)) >>
                                    (kOmega + 1)) + 65537, 0, 131071);
                }
                const int predicted = static_cast<int>(scaled >> 1);
                const int residual = sample - predicted;
                const int limit = std::min(predicted, 65535 - predicted);
                const int size = std::abs(residual);
                const int directed = (scaled & 1) ? -residual : residual;
                const int symbol = size > limit ? size + limit
                                   : directed >= 0 ? 2 * size : 2 * size - 1;

                if (t == 0) {
                    bits += kDepth;
                } else {
                    int k = 0;
                    while (k < kDepth - 2 && (counter << (k + 1)) <=
                                                 accumulator + 49 * counter / 128) {
                        ++k;
                    }
                    const int quotient = symbol >> k;
                    bits += quotient < kUnaryLimit ? quotient + 1 + k
                                                   : kUnaryLimit + kDepth;
                    if (counter < 63) {
                        accumulator += symbol;
                        ++counter;
                    } else {
                        accumulator = (accumulator + symbol + 1) >> 1;
                        counter = (counter + 1) >> 1;
                    }
                    const int64_t steps =
                        (static_cast<int64_t>(t) - width) >> 6;
                    const int shift = static_cast<int>(clamp(steps - 1, -1, 3)) +
                                      kDepth - kOmega;
                    const bool negative = 2 * int64_t{sample} < scaled;
                    for (int i = 0; i < taps; ++i) {
                        const int64_t step = negative ? -inputs[i] : inputs[i];
                        weights[i] = clamp(weights[i] + (((step >> shift) + 1) >> 1),
                                           -(int64_t{1} << (kOmega + 2)),
                                           (int64_t{1} << (kOmega + 2)) - 1);
                    }
                }
                central[plane * band + t] =
                    t > 0 ? static_cast<int>(4 * sample - sum) : 0;
            }
        }
    }
    return bits;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: ccsds123_reference <in.raw> <width> <height> "
                             "<bands> <previous bands 0-6>\n");
        return 1;
    }
    const int width = std::atoi(argv[2]);
    const int height = std::atoi(argv[3]);
    const int bands = std::atoi(argv[4]);
    const int previous = std::atoi(argv[5]);
    if (width < 1 || height < 1 || bands < 1 || previous < 0 ||
        previous > kMaxPrevious) {
        std::fprintf(stderr, "Invalid dimensions or band count.\n");
        return 1;
    }
    std::vector<std::uint16_t> image(static_cast<std::size_t>(width) * height * bands);
    std::FILE* file = std::fopen(argv[1], "rb");
    if (file == nullptr ||
        std::fread(image.data(), 2, image.size(), file) != image.size()) {
        std::fprintf(stderr, "Could not read %s\n", argv[1]);
        return 1;
    }
    std::fclose(file);
    std::printf("%lld\n", static_cast<long long>(
        (encodedBits(image, width, height, bands, previous) + 7) / 8));
    return 0;
}
