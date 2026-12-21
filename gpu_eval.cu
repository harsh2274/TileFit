#define NOMINMAX
#include <Windows.h>
#include <wincodec.h>

#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRuns = 5;
constexpr int kJpegQuality = 95;

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

void checkNvjpeg(nvjpegStatus_t status, const char* operation) {
    if (status != NVJPEG_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with nvJPEG status " +
                                 std::to_string(static_cast<int>(status)) +
                                 ".");
    }
}

void checkHresult(HRESULT status, const char* operation) {
    if (FAILED(status)) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with HRESULT " +
                                 std::to_string(static_cast<unsigned long>(
                                     status)) +
                                 ".");
    }
}

template <typename T>
class ComOwner {
public:
    ComOwner() = default;
    ComOwner(const ComOwner&) = delete;
    ComOwner& operator=(const ComOwner&) = delete;

    ~ComOwner() {
        if (value_ != nullptr) {
            value_->Release();
        }
    }

    T** put() {
        return &value_;
    }

    T* get() const {
        return value_;
    }

private:
    T* value_ = nullptr;
};

struct NvjpegOwner {
    nvjpegHandle_t handle = nullptr;
    nvjpegEncoderState_t encoder = nullptr;
    nvjpegEncoderParams_t params = nullptr;
    nvjpegJpegState_t decoder = nullptr;

    ~NvjpegOwner() {
        if (decoder != nullptr) {
            nvjpegJpegStateDestroy(decoder);
        }
        if (params != nullptr) {
            nvjpegEncoderParamsDestroy(params);
        }
        if (encoder != nullptr) {
            nvjpegEncoderStateDestroy(encoder);
        }
        if (handle != nullptr) {
            nvjpegDestroy(handle);
        }
    }
};

struct DeviceBuffer {
    unsigned char* data = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data), bytes),
                  "CUDA device allocation");
    }

    ~DeviceBuffer() {
        if (data != nullptr) {
            cudaFree(data);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Image {
    UINT width = 0;
    UINT height = 0;
    std::vector<std::uint8_t> bgr;
};

Image loadBgrImage(const wchar_t* path) {
    const HRESULT com_status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    checkHresult(com_status, "COM initialization");

    struct ComUninitializer {
        ~ComUninitializer() {
            CoUninitialize();
        }
    } com_uninitializer;

    ComOwner<IWICImagingFactory> factory;
    checkHresult(CoCreateInstance(CLSID_WICImagingFactory, nullptr,
                                  CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(factory.put())),
                 "Creating the Windows Imaging Component factory");

    ComOwner<IWICBitmapDecoder> decoder;
    checkHresult(factory.get()->CreateDecoderFromFilename(
                     path, nullptr, GENERIC_READ,
                     WICDecodeMetadataCacheOnDemand, decoder.put()),
                 "Opening input image");

    ComOwner<IWICBitmapFrameDecode> frame;
    checkHresult(decoder.get()->GetFrame(0, frame.put()),
                 "Reading input image frame");

    Image image;
    checkHresult(frame.get()->GetSize(&image.width, &image.height),
                 "Reading input image dimensions");
    if (image.width == 0 || image.height == 0 ||
        image.width > static_cast<UINT>(std::numeric_limits<int>::max()) ||
        image.height > static_cast<UINT>(std::numeric_limits<int>::max()) ||
        image.width > std::numeric_limits<UINT>::max() / 3) {
        throw std::runtime_error("Input image dimensions are unsupported.");
    }

    const std::size_t row_bytes =
        static_cast<std::size_t>(image.width) * 3;
    if (image.height > std::numeric_limits<std::size_t>::max() / row_bytes ||
        row_bytes > std::numeric_limits<UINT>::max()) {
        throw std::runtime_error("Input image is too large.");
    }
    const UINT stride = static_cast<UINT>(row_bytes);
    const std::size_t image_bytes = row_bytes * image.height;
    if (image_bytes > std::numeric_limits<UINT>::max()) {
        throw std::runtime_error("Input image exceeds the decoder size limit.");
    }

    ComOwner<IWICFormatConverter> converter;
    checkHresult(factory.get()->CreateFormatConverter(converter.put()),
                 "Creating BGR image converter");
    checkHresult(converter.get()->Initialize(
                     frame.get(), GUID_WICPixelFormat24bppBGR,
                     WICBitmapDitherTypeNone, nullptr, 0.0,
                     WICBitmapPaletteTypeCustom),
                 "Converting input image to BGR");

    image.bgr.resize(image_bytes);
    checkHresult(converter.get()->CopyPixels(
                     nullptr, stride, static_cast<UINT>(image_bytes),
                     image.bgr.data()),
                 "Decoding input image pixels");
    return image;
}

std::vector<std::uint8_t> encodeJpeg(
    NvjpegOwner& codec, const nvjpegImage_t& source, int width, int height,
    cudaStream_t stream) {
    checkNvjpeg(nvjpegEncodeImage(codec.handle, codec.encoder, codec.params,
                                  &source, NVJPEG_INPUT_BGRI, width, height,
                                  stream),
                "nvJPEG encoding");
    std::size_t bitstream_size = 0;
    checkNvjpeg(nvjpegEncodeRetrieveBitstream(
                    codec.handle, codec.encoder, nullptr, &bitstream_size,
                    stream),
                "Getting encoded JPEG size");
    if (bitstream_size == 0) {
        throw std::runtime_error("nvJPEG returned an empty image.");
    }

    std::vector<std::uint8_t> encoded(bitstream_size);
    checkNvjpeg(nvjpegEncodeRetrieveBitstream(
                    codec.handle, codec.encoder, encoded.data(),
                    &bitstream_size, stream),
                "Retrieving encoded JPEG");
    encoded.resize(bitstream_size);
    return encoded;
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

std::string utf8FromWide(const wchar_t* value) {
    const int length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS,
                                           value, -1, nullptr, 0, nullptr,
                                           nullptr);
    if (length == 0) {
        throw std::runtime_error("Could not encode input image path as UTF-8.");
    }

    std::string result(static_cast<std::size_t>(length), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1,
                            &result[0], length, nullptr, nullptr) == 0) {
        throw std::runtime_error("Could not encode input image path as UTF-8.");
    }
    result.resize(static_cast<std::size_t>(length - 1));
    return result;
}

double calculatePsnr(const std::vector<std::uint8_t>& expected,
                     const std::vector<std::uint8_t>& actual) {
    long double squared_error = 0.0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const int difference =
            static_cast<int>(expected[index]) - actual[index];
        squared_error += static_cast<long double>(difference) * difference;
    }
    const long double mse = squared_error / expected.size();
    return mse == 0.0
               ? std::numeric_limits<double>::infinity()
               : 10.0 * std::log10(255.0 * 255.0 /
                                   static_cast<double>(mse));
}

}  // namespace

int wmain(int argc, wchar_t* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: gpu_eval.exe <input_image> <output_csv>\n";
        return 1;
    }

    try {
        const std::string input_path = utf8FromWide(argv[1]);
        const std::string output_path = utf8FromWide(argv[2]);
        const Image image = loadBgrImage(argv[1]);
        const std::size_t row_bytes =
            static_cast<std::size_t>(image.width) * 3;
        const std::size_t raw_bytes = image.bgr.size();
        const std::size_t pixel_count =
            static_cast<std::size_t>(image.width) * image.height;

        std::ifstream source_file(std::filesystem::path(argv[1]),
                                  std::ios::binary | std::ios::ate);
        if (!source_file) {
            throw std::runtime_error("Could not measure input file size.");
        }
        const std::streamoff source_size = source_file.tellg();
        if (source_size <= 0) {
            throw std::runtime_error("Input file has an invalid size.");
        }

        NvjpegOwner codec;
        checkNvjpeg(nvjpegCreateSimple(&codec.handle),
                    "Creating nvJPEG handle");
        checkNvjpeg(nvjpegEncoderStateCreate(codec.handle, &codec.encoder,
                                             nullptr),
                    "Creating nvJPEG encoder");
        checkNvjpeg(nvjpegEncoderParamsCreate(codec.handle, &codec.params,
                                              nullptr),
                    "Creating nvJPEG encoder parameters");
        checkNvjpeg(nvjpegEncoderParamsSetQuality(codec.params, kJpegQuality,
                                                  nullptr),
                    "Setting JPEG quality");
        checkNvjpeg(nvjpegEncoderParamsSetSamplingFactors(
                        codec.params, NVJPEG_CSS_444, nullptr),
                    "Setting JPEG chroma sampling");
        checkNvjpeg(nvjpegJpegStateCreate(codec.handle, &codec.decoder),
                    "Creating nvJPEG decoder");

        DeviceBuffer input_device(raw_bytes);
        DeviceBuffer output_device(raw_bytes);
        nvjpegImage_t source{};
        source.channel[0] = input_device.data;
        source.pitch[0] = row_bytes;
        nvjpegImage_t destination{};
        destination.channel[0] = output_device.data;
        destination.pitch[0] = row_bytes;

        checkCuda(cudaMemcpy(input_device.data, image.bgr.data(), raw_bytes,
                             cudaMemcpyHostToDevice),
                  "Copying input image to GPU");
        const std::vector<std::uint8_t> warmup =
            encodeJpeg(codec, source, static_cast<int>(image.width),
                       static_cast<int>(image.height), nullptr);
        checkNvjpeg(nvjpegDecode(codec.handle, codec.decoder, warmup.data(),
                                 warmup.size(), NVJPEG_OUTPUT_BGRI,
                                 &destination, nullptr),
                    "nvJPEG warm-up decode");
        checkCuda(cudaDeviceSynchronize(), "Waiting for GPU warm-up");

        std::ofstream output_file(std::filesystem::path(argv[2]),
                                  std::ios::out | std::ios::trunc);
        if (!output_file) {
            throw std::runtime_error("Could not open output CSV.");
        }
        output_file
            << "run,mode,format,codec,quality,sampling,input_file,width,height,"
               "raw_pixel_bytes,source_file_bytes,encoded_bytes,"
               "compression_ratio,"
               "raw_space_saved_pct,source_space_saved_pct,encode_ms,"
               "decode_ms,encode_mpix_per_s,decode_mpix_per_s,psnr_db,"
               "exact_match\n"
            << std::fixed << std::setprecision(3);

        for (int run = 1; run <= kRuns; ++run) {
            const auto encode_start = std::chrono::steady_clock::now();
            checkCuda(cudaMemcpy(input_device.data, image.bgr.data(), raw_bytes,
                                 cudaMemcpyHostToDevice),
                      "Copying input image to GPU");
            const std::vector<std::uint8_t> encoded =
                encodeJpeg(codec, source, static_cast<int>(image.width),
                           static_cast<int>(image.height), nullptr);
            const auto encode_end = std::chrono::steady_clock::now();

            const auto decode_start = std::chrono::steady_clock::now();
            checkNvjpeg(nvjpegDecode(
                            codec.handle, codec.decoder, encoded.data(),
                            encoded.size(), NVJPEG_OUTPUT_BGRI, &destination,
                            nullptr),
                        "nvJPEG decoding");
            checkCuda(cudaDeviceSynchronize(), "Waiting for GPU decode");
            std::vector<std::uint8_t> decoded(raw_bytes);
            checkCuda(cudaMemcpy(decoded.data(), output_device.data, raw_bytes,
                                 cudaMemcpyDeviceToHost),
                      "Copying decoded image from GPU");
            const auto decode_end = std::chrono::steady_clock::now();

            const double encode_ms =
                std::chrono::duration<double, std::milli>(encode_end -
                                                           encode_start)
                    .count();
            const double decode_ms =
                std::chrono::duration<double, std::milli>(decode_end -
                                                           decode_start)
                    .count();
            const double psnr_db = calculatePsnr(image.bgr, decoded);
            const bool exact_match = image.bgr == decoded;
            const double encoded_bytes =
                static_cast<double>(encoded.size());
            const double raw_space_saved_pct =
                (1.0 - encoded_bytes / raw_bytes) * 100.0;
            const double source_space_saved_pct =
                (1.0 - encoded_bytes / source_size) * 100.0;

            output_file << run << ",gpu_jpeg,jpeg,nvjpeg," << kJpegQuality
                        << ",444," << csvEscape(input_path) << ','
                        << image.width << ',' << image.height << ',' << raw_bytes
                        << ',' << source_size << ',' << encoded.size() << ','
                        << static_cast<double>(raw_bytes) / encoded.size()
                        << ',' << raw_space_saved_pct << ','
                        << source_space_saved_pct << ',' << encode_ms << ','
                        << decode_ms << ','
                        << static_cast<double>(pixel_count) /
                               (encode_ms * 1000.0)
                        << ','
                        << static_cast<double>(pixel_count) /
                               (decode_ms * 1000.0)
                        << ',' << psnr_db << ',' << (exact_match ? "true" : "false")
                        << '\n';
            if (!output_file) {
                throw std::runtime_error("Failed while writing benchmark CSV.");
            }
        }

        output_file.close();
        if (!output_file) {
            throw std::runtime_error("Failed while closing benchmark CSV.");
        }

        std::cout << "Wrote " << kRuns
                  << " nvJPEG GPU benchmark rows to " << output_path
                  << " (JPEG quality " << kJpegQuality
                  << ", 4:4:4 sampling; JPEG is lossy).\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
