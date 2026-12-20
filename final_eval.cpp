#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <webp/decode.h>
#include <webp/encode.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRuns = 5;
constexpr int kLosslessEffort = 6;

struct WebPPictureOwner {
    WebPPicture value{};

    WebPPictureOwner() {
        if (!WebPPictureInit(&value)) {
            throw std::runtime_error("Could not initialize the WebP picture.");
        }
    }

    ~WebPPictureOwner() {
        WebPPictureFree(&value);
    }
};

struct WebPMemoryWriterOwner {
    WebPMemoryWriter value{};

    WebPMemoryWriterOwner() {
        WebPMemoryWriterInit(&value);
    }

    ~WebPMemoryWriterOwner() {
        WebPMemoryWriterClear(&value);
    }
};

struct EncodingMode {
    const char* name;
    int thread_level;
};

std::vector<std::uint8_t> encodeLossless(const cv::Mat& image, int thread_level) {
    if (image.step > static_cast<std::size_t>(
                         std::numeric_limits<int>::max())) {
        throw std::runtime_error("Input image stride exceeds WebP's limit.");
    }

    WebPConfig config;
    if (!WebPConfigInit(&config) ||
        !WebPConfigLosslessPreset(&config, kLosslessEffort)) {
        throw std::runtime_error("Could not initialize lossless WebP settings.");
    }
    config.thread_level = thread_level;
    config.exact = 1;
    if (!WebPValidateConfig(&config)) {
        throw std::runtime_error("Invalid WebP encoder settings.");
    }

    WebPPictureOwner picture;
    WebPMemoryWriterOwner writer;
    picture.value.width = image.cols;
    picture.value.height = image.rows;
    picture.value.use_argb = 1;
    picture.value.writer = WebPMemoryWrite;
    picture.value.custom_ptr = &writer.value;

    if (!WebPPictureImportBGR(&picture.value, image.data,
                              static_cast<int>(image.step))) {
        throw std::runtime_error("Could not import the BGR image into WebP.");
    }
    if (!WebPEncode(&config, &picture.value)) {
        throw std::runtime_error(
            "WebP encoding failed with error code " +
            std::to_string(static_cast<int>(picture.value.error_code)) + ".");
    }
    if (writer.value.mem == nullptr || writer.value.size == 0) {
        throw std::runtime_error("WebP encoder returned an empty image.");
    }

    return std::vector<std::uint8_t>(
        writer.value.mem, writer.value.mem + writer.value.size);
}

cv::Mat decodeBGR(const std::vector<std::uint8_t>& encoded,
                  int expected_width, int expected_height) {
    int width = 0;
    int height = 0;
    if (!WebPGetInfo(encoded.data(), encoded.size(), &width, &height)) {
        throw std::runtime_error("Encoded WebP data is invalid.");
    }
    if (width != expected_width || height != expected_height) {
        throw std::runtime_error("Decoded WebP dimensions do not match the input.");
    }

    cv::Mat decoded(height, width, CV_8UC3);
    if (WebPDecodeBGRInto(encoded.data(), encoded.size(), decoded.data,
                          decoded.total() * decoded.elemSize(),
                          static_cast<int>(decoded.step)) == nullptr) {
        throw std::runtime_error("WebP decoding failed.");
    }
    return decoded;
}

bool hasExactPixels(const cv::Mat& expected, const cv::Mat& actual) {
    return expected.size() == actual.size() &&
           expected.type() == actual.type() &&
           cv::norm(expected, actual, cv::NORM_INF) == 0.0;
}

std::string csvEscape(const std::string& value) {
    std::string escaped = "\"";
    for (char character : value) {
        if (character == '"') {
            escaped += "\"\"";
        } else {
            escaped += character;
        }
    }
    escaped += '"';
    return escaped;
}

double megapixelsPerSecond(std::size_t pixels, double milliseconds) {
    if (milliseconds <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(pixels) / (milliseconds * 1000.0);
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_image> <output_csv>\n";
        return 1;
    }

    try {
        const cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (image.empty()) {
            throw std::runtime_error("Could not read input image: " +
                                     std::string(argv[1]));
        }
        if (image.type() != CV_8UC3) {
            throw std::runtime_error(
                "Input must be an 8-bit, three-channel color image.");
        }

        std::ifstream source_file(argv[1], std::ios::binary | std::ios::ate);
        if (!source_file) {
            throw std::runtime_error("Could not measure input file size: " +
                                     std::string(argv[1]));
        }
        const std::streamoff source_file_size = source_file.tellg();
        if (source_file_size < 0) {
            throw std::runtime_error("Could not measure input file size: " +
                                     std::string(argv[1]));
        }
        const std::uint64_t source_file_bytes =
            static_cast<std::uint64_t>(source_file_size);

        std::ofstream output_file(argv[2], std::ios::out | std::ios::trunc);
        if (!output_file) {
            throw std::runtime_error("Could not open output CSV: " +
                                     std::string(argv[2]));
        }
        output_file
            << "run,mode,input_file,width,height,raw_pixel_bytes,"
               "source_file_bytes,webp_bytes,compression_ratio,"
               "raw_space_saved_pct,source_space_saved_pct,encode_ms,"
               "decode_ms,encode_mpix_per_s,decode_mpix_per_s,exact_match\n"
            << std::fixed << std::setprecision(3);

        const std::size_t raw_bytes = image.total() * image.elemSize();
        const std::size_t pixel_count = image.total();
        const EncodingMode modes[] = {{"single_thread", 0}, {"threaded", 1}};

        for (const EncodingMode& mode : modes) {
            const std::vector<std::uint8_t> warmup =
                encodeLossless(image, mode.thread_level);
            const cv::Mat warmup_decoded =
                decodeBGR(warmup, image.cols, image.rows);
            if (!hasExactPixels(image, warmup_decoded)) {
                throw std::runtime_error(
                    "Lossless WebP warm-up did not reproduce the input pixels.");
            }

            for (int run = 1; run <= kRuns; ++run) {
                const auto encode_start = std::chrono::steady_clock::now();
                const std::vector<std::uint8_t> encoded =
                    encodeLossless(image, mode.thread_level);
                const auto encode_end = std::chrono::steady_clock::now();

                const auto decode_start = std::chrono::steady_clock::now();
                const cv::Mat decoded =
                    decodeBGR(encoded, image.cols, image.rows);
                const auto decode_end = std::chrono::steady_clock::now();

                const double encode_ms =
                    std::chrono::duration<double, std::milli>(
                        encode_end - encode_start)
                        .count();
                const double decode_ms =
                    std::chrono::duration<double, std::milli>(
                        decode_end - decode_start)
                        .count();
                const bool exact_match = hasExactPixels(image, decoded);
                const double compression_ratio =
                    static_cast<double>(raw_bytes) / encoded.size();
                const double raw_space_saved_pct =
                    (1.0 - static_cast<double>(encoded.size()) / raw_bytes) *
                    100.0;
                const double source_space_saved_pct =
                    (1.0 - static_cast<double>(encoded.size()) /
                               source_file_bytes) *
                    100.0;

                output_file << run << ',' << mode.name << ','
                            << csvEscape(argv[1]) << ',' << image.cols << ','
                            << image.rows << ',' << raw_bytes << ','
                            << source_file_bytes << ',' << encoded.size() << ','
                            << compression_ratio << ',' << raw_space_saved_pct
                            << ','
                            << source_space_saved_pct << ',' << encode_ms << ','
                            << decode_ms << ','
                            << megapixelsPerSecond(pixel_count, encode_ms) << ','
                            << megapixelsPerSecond(pixel_count, decode_ms) << ','
                            << (exact_match ? "true" : "false") << '\n';
                if (!output_file) {
                    throw std::runtime_error("Failed while writing benchmark CSV.");
                }

                if (!exact_match) {
                    throw std::runtime_error(
                        "Lossless WebP did not reproduce the input pixels.");
                }
            }
        }

        output_file.close();
        if (!output_file) {
            throw std::runtime_error("Failed while closing benchmark CSV.");
        }

        std::cout << "Wrote " << kRuns * 2 << " benchmark rows to " << argv[2]
                  << ". Both encoding modes passed exact pixel validation.\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
