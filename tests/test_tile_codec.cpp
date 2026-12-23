// CPU-only tests for the tile codec. Build with a C++17 compiler; exits nonzero
// on the first failure.
#include "../tile_codec_host.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>

using namespace tilecodec;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

std::vector<std::uint8_t> encode(const std::vector<std::int16_t>& pixels,
                                 const RasterSpec& spec, int threads = 4) {
    std::vector<std::uint32_t> scratch;
    return encodeCpu(pixels.data(), spec, threads, scratch);
}

void testRoundTrips() {
    std::mt19937 random(7);
    using Pattern = std::function<int(int, int, int)>;
    const std::pair<const char*, Pattern> patterns[] = {
        {"constant", [](int, int, int) { return 123; }},
        {"all nodata", [](int, int, int nodata) { return nodata; }},
        {"gradient", [](int x, int y, int) { return x * 7 - y * 5; }},
        {"noise", [&](int, int, int) { return int(random() & 0xFFFF) - 32768; }},
        {"extremes", [](int x, int y, int) { return (x + y) & 1 ? 32767 : -32768; }},
        {"checkerboard nodata", [](int x, int y, int nodata) {
             return (x + y) & 1 ? nodata : 500 + x; }},
        {"scattered nodata", [&](int x, int y, int nodata) {
             return random() % 9 == 0 ? nodata : 4000 + x + y + int(random() % 90); }},
        {"half nodata", [](int x, int y, int nodata) {
             return x > y ? nodata : x * y; }},
        {"single valid", [](int x, int y, int nodata) {
             return x == 3 && y == 0 ? -7 : nodata; }},
        {"rare spikes", [&](int, int, int) {
             return random() % 50 == 0 ? 32767 : -32768; }},
    };
    const int sizes[][2] = {{1, 1}, {1, 90}, {90, 1}, {64, 64}, {65, 63}, {200, 131}};
    int cases = 0;
    for (const auto& pattern : patterns) {
        for (const auto& size : sizes) {
            for (int tile : {8, 32, 64, 256}) {
                for (int nodata : {-19999, 0, 32767, -32768}) {
                    for (bool has_nodata : {true, false}) {
                        const RasterSpec spec{size[0], size[1], tile, has_nodata, nodata};
                        std::vector<std::int16_t> pixels(spec.pixelCount());
                        for (int y = 0; y < size[1]; ++y) {
                            for (int x = 0; x < size[0]; ++x) {
                                pixels[std::size_t(y) * size[0] + x] =
                                    static_cast<std::int16_t>(pattern.second(x, y, nodata));
                            }
                        }
                        const auto file = encode(pixels, spec);
                        const DecodeResult decoded = decodeCpu(file, 3);
                        const std::string name = std::string(pattern.first) + " " +
                            std::to_string(size[0]) + "x" + std::to_string(size[1]) +
                            " tile " + std::to_string(tile);
                        require(decoded.damaged_tiles == 0, name + ": damaged tiles");
                        require(decoded.pixels == pixels, name + ": pixels differ");
                        // Raw fallback bounds growth to the index and padding.
                        require(file.size() <= payloadStart(spec.tileCount()) +
                                    pixels.size() * 2 + 2 * std::size_t(spec.tileCount()),
                                name + ": expanded beyond raw size");
                        require(file == encode(pixels, spec, 1),
                                name + ": depends on thread count");
                        ++cases;
                    }
                }
            }
        }
    }
    std::printf("round trips: %d cases\n", cases);
}

void testDamage() {
    std::mt19937 random(11);
    const RasterSpec spec{256, 256, 32, true, -19999};
    std::vector<std::int16_t> pixels(spec.pixelCount());
    for (std::size_t index = 0; index < pixels.size(); ++index) {
        pixels[index] = random() % 12 == 0
            ? std::int16_t(-19999) : std::int16_t(index % 256 * 9 + random() % 64);
    }
    const auto file = encode(pixels, spec);
    const std::size_t start = payloadStart(spec.tileCount());

    for (int trial = 0; trial < 3000; ++trial) {
        auto damaged = file;
        const std::size_t position = start + random() % (file.size() - start);
        damaged[position] ^= std::uint8_t(1u << random() % 8);
        const DecodeResult decoded = decodeCpu(damaged, 1);
        require(decoded.damaged_tiles == 1, "bit flip should damage one tile");
        int differing = 0;
        for (int index = 0; index < spec.tileCount(); ++index) {
            const TileRect rect = tileRect(256, 256, 32, index);
            bool same = true;
            for (int y = rect.y; y < rect.y + rect.height; ++y) {
                for (int x = rect.x; x < rect.x + rect.width; ++x) {
                    same &= decoded.pixels[y * 256 + x] == pixels[y * 256 + x];
                }
            }
            differing += !same;
        }
        require(differing == 1, "bit flip leaked outside its tile");
    }

    auto truncated = file;
    truncated.resize(start + (file.size() - start) / 2);
    const int lost = decodeCpu(truncated, 2).damaged_tiles;
    require(lost > 0 && lost < spec.tileCount(), "truncation should keep early tiles");

    for (std::size_t position = 0; position < start; ++position) {
        auto damaged = file;
        damaged[position] ^= 0x10;
        bool rejected = false;
        try {
            decodeCpu(damaged, 1);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "damaged header or index was accepted");
    }

    // Bypass the checksum so the entropy decoder itself sees garbage.
    std::vector<std::int16_t> output(32 * 32);
    for (int trial = 0; trial < 200000; ++trial) {
        std::vector<std::uint32_t> payload(random() % 40);
        std::uint32_t check = 0;
        for (std::uint32_t& word : payload) {
            word = random() % 3 ? random() : 0;
            check = mixCheck(check, word);
        }
        const TileEntry entry{
            std::uint32_t(payload.size()) << 2 | std::uint32_t(random() % 4), check};
        decodeTile(payload.data(), entry, output.data(), 32, TileRect{0, 0, 32, 32},
                   true, -19999);
    }
    std::printf("damage isolation: passed\n");
}

}  // namespace

int main() {
    testRoundTrips();
    testDamage();
    std::printf("OK\n");
    return 0;
}
