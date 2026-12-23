// CPU-only tests for the band codec; exits nonzero on the first failure.
#include "../band_codec_host.h"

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

std::vector<std::uint8_t> encode(const std::vector<std::uint16_t>& pixels,
                                 const BandSpec& spec, int threads = 4) {
    std::vector<std::uint32_t> scratch;
    return encodeCpu(pixels.data(), spec, threads, scratch);
}

std::vector<std::uint16_t> render(const BandSpec& spec,
                                  const std::function<int(int, int, int)>& value) {
    std::vector<std::uint16_t> pixels;
    pixels.reserve(spec.pixelCount());
    for (int band = 0; band < spec.bands; ++band) {
        for (int y = 0; y < spec.height; ++y) {
            for (int x = 0; x < spec.width; ++x) {
                pixels.push_back(static_cast<std::uint16_t>(value(band, y, x)));
            }
        }
    }
    return pixels;
}

void testRoundTrips() {
    std::mt19937 random(5);
    const std::pair<const char*, std::function<int(int, int, int)>> patterns[] = {
        {"zero", [](int, int, int) { return 0; }},
        {"maximum", [](int, int, int) { return 65535; }},
        {"noise", [&](int, int, int) { return int(random() & 0xFFFF); }},
        {"extremes", [](int b, int y, int x) { return (x + y + b) & 1 ? 65535 : 0; }},
        {"correlated", [&](int b, int y, int x) {
             return 9000 + b * 700 + (x * 37 ^ y * 11) % 900 * (b + 3) + int(random() % 20); }},
        {"half fill", [](int b, int y, int x) { return x > y ? 0 : 5000 + x * y % 77 + b; }},
        {"empty band", [&](int b, int, int) { return b == 1 ? 0 : 300 + int(random() % 9); }},
        {"spikes", [&](int, int, int) { return random() % 60 ? 7 : 65535; }},
    };
    const int sizes[][2] = {{1, 1}, {1, 90}, {90, 1}, {2, 2}, {64, 64}, {65, 63}, {200, 131}};
    int cases = 0;
    for (const auto& pattern : patterns) {
        for (const auto& size : sizes) {
            for (int bands : {1, 2, 3, 7}) {
                const BandSpec spec{size[0], size[1], bands};
                const auto pixels = render(spec, pattern.second);
                const auto file = encode(pixels, spec);
                const BandDecodeResult decoded = decodeBandsCpu(file, 3);
                const std::string name = std::string(pattern.first) + " " +
                    std::to_string(size[0]) + "x" + std::to_string(size[1]) + "x" +
                    std::to_string(bands);
                require(decoded.damaged_units == 0, name + ": damaged units");
                require(decoded.pixels == pixels, name + ": pixels differ");
                require(file.size() <= payloadStart(spec) + pixels.size() * 2 +
                            2 * std::size_t(spec.unitCount()),
                        name + ": expanded beyond raw size");
                require(file == encode(pixels, spec, 1),
                        name + ": depends on thread count");
                ++cases;
            }
        }
    }
    std::printf("round trips: %d cases\n", cases);
}

void testDamage() {
    std::mt19937 random(9);
    const BandSpec spec{256, 192, 4};
    const auto pixels = render(spec, [&](int b, int y, int x) {
        return 8000 + 300 * b + x * 9 + y * 4 + int(random() % 64); });
    const auto file = encode(pixels, spec);
    const std::size_t start = payloadStart(spec);
    for (int trial = 0; trial < 500; ++trial) {
        auto damaged = file;
        damaged[start + random() % (file.size() - start)] ^=
            std::uint8_t(1u << random() % 8);
        const BandDecodeResult decoded = decodeBandsCpu(damaged, 1);
        require(decoded.damaged_units >= 1 && decoded.damaged_units <= spec.bands,
                "bit flip should damage one tile");
        std::vector<bool> bad_tiles(spec.tileCount());
        int bad_units = 0;
        for (int index = 0; index < spec.unitCount(); ++index) {
            const int band = index / spec.tileCount();
            const int tile = index % spec.tileCount();
            const TileRect rect = tileRect(256, 192, kBandTile, tile);
            bool same = true;
            for (int y = rect.y; y < rect.y + rect.height; ++y) {
                for (int x = rect.x; x < rect.x + rect.width; ++x) {
                    const std::size_t at = (std::size_t(band) * 192 + y) * 256 + x;
                    same &= decoded.pixels[at] == pixels[at];
                }
            }
            if (!same) {
                bad_tiles[tile] = true;
                ++bad_units;
            }
        }
        require(std::count(bad_tiles.begin(), bad_tiles.end(), true) == 1 &&
                    bad_units == decoded.damaged_units,
                "bit flip leaked outside its tile");
    }
    for (std::size_t position = 0; position < start; ++position) {
        auto damaged = file;
        damaged[position] ^= 0x10;
        bool rejected = false;
        try {
            decodeBandsCpu(damaged, 1);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "damaged header or index was accepted");
    }
    // Valid checksums over garbage exercise the entropy decoder itself.
    std::vector<std::uint16_t> output(3 * 64 * 64);
    const BandSpec small{64, 64, 3};
    for (int trial = 0; trial < 50000; ++trial) {
        std::vector<std::uint32_t> payload(random() % 60);
        std::uint32_t check = 0;
        for (std::uint32_t& word : payload) {
            word = random() % 3 ? random() : 0;
            check = mixCheck(check, word);
        }
        const TileEntry entry{std::uint32_t(payload.size()) << 2 |
                                  std::uint32_t(random() % 4), check};
        const int band = random() % 3;
        decodeBandTile(payload.data(), entry, bandTile(small, output.data(), 0, band),
                       output.data() + band * 64 * 64);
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
