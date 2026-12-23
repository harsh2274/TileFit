// GPU lossless encoder for Int16 rasters, with a CPU decoder for the receiver.
// The bitstream is defined in tile_codec.h.
#include <cuda_runtime.h>

#include "tile_codec_host.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

using namespace tilecodec;
using Clock = std::chrono::steady_clock;

constexpr int kEncodeThreadsPerBlock = 32;
constexpr int kGatherThreadsPerBlock = 64;

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
                  "Allocating GPU buffer");
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) {
        checkCuda(cudaMallocHost(reinterpret_cast<void**>(&data_),
                                 count * sizeof(T)),
                  "Allocating pinned host buffer");
    }
    ~PinnedBuffer() { cudaFreeHost(data_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

// One thread per tile: coding is sequential within a tile, parallel across.
__global__ void encodeTilesKernel(const std::int16_t* pixels, RasterSpec spec,
                                  int tile_count, std::uint32_t slot_words,
                                  std::uint32_t* slots, TileEntry* entries) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < tile_count) {
        entries[index] = encodeTile(
            pixels, spec.width,
            tileRect(spec.width, spec.height, spec.tile_size, index),
            spec.has_nodata, spec.nodata,
            slots + static_cast<std::size_t>(slot_words) * index);
    }
}

// One block per tile: packs the variable-length tiles together.
__global__ void gatherTilesKernel(const std::uint32_t* slots,
                                  std::uint32_t slot_words,
                                  const TileEntry* entries,
                                  const std::uint32_t* offsets,
                                  std::uint32_t* payload) {
    const int index = blockIdx.x;
    const std::uint32_t words = entries[index].info >> 2;
    const std::uint32_t* source =
        slots + static_cast<std::size_t>(slot_words) * index;
    for (std::uint32_t word = threadIdx.x; word < words; word += blockDim.x) {
        payload[offsets[index] + word] = source[word];
    }
}

struct Timing {
    double upload_ms;
    double encode_ms;
    double pack_ms;
    double download_ms;
    double total_ms;
};

class GpuEncoder {
public:
    explicit GpuEncoder(const RasterSpec& spec)
        : spec_(spec),
          count_(spec.tileCount()),
          slot_words_(static_cast<std::uint32_t>(spec.slotWords())),
          input_(spec.pixelCount()),
          file_(payloadStart(count_) + spec.slotWords() * count_ * 4),
          offsets_(count_),
          device_pixels_(spec.pixelCount()),
          device_slots_(spec.slotWords() * count_),
          device_payload_(spec.slotWords() * count_),
          device_entries_(count_),
          device_offsets_(count_) {}

    // Pinned buffer the raster must be written to before encode().
    std::int16_t* input() { return input_.get(); }

    // Encoded file in pinned memory, valid until the next encode().
    const std::uint8_t* file() const { return file_.get(); }
    std::size_t fileBytes() const { return file_bytes_; }

    Timing encode() {
        Timing timing{};
        const auto start = Clock::now();
        checkCuda(cudaMemcpy(device_pixels_.get(), input_.get(),
                             spec_.pixelCount() * sizeof(std::int16_t),
                             cudaMemcpyHostToDevice),
                  "Uploading raster");
        checkCuda(cudaDeviceSynchronize(), "Waiting for upload");
        timing.upload_ms = elapsedMs(start);

        auto stage = Clock::now();
        const int blocks =
            (count_ + kEncodeThreadsPerBlock - 1) / kEncodeThreadsPerBlock;
        encodeTilesKernel<<<blocks, kEncodeThreadsPerBlock>>>(
            device_pixels_.get(), spec_, count_, slot_words_,
            device_slots_.get(), device_entries_.get());
        checkCuda(cudaGetLastError(), "Launching encode kernel");
        checkCuda(cudaDeviceSynchronize(), "Running encode kernel");
        timing.encode_ms = elapsedMs(stage);

        stage = Clock::now();
        TileEntry* entries =
            reinterpret_cast<TileEntry*>(file_.get() + sizeof(FileHeader));
        checkCuda(cudaMemcpy(entries, device_entries_.get(),
                             count_ * sizeof(TileEntry), cudaMemcpyDeviceToHost),
                  "Downloading tile index");
        const std::uint32_t words =
            payloadOffsets(entries, count_, offsets_.get());
        checkCuda(cudaMemcpy(device_offsets_.get(), offsets_.get(),
                             count_ * sizeof(std::uint32_t),
                             cudaMemcpyHostToDevice),
                  "Uploading payload offsets");
        gatherTilesKernel<<<count_, kGatherThreadsPerBlock>>>(
            device_slots_.get(), slot_words_, device_entries_.get(),
            device_offsets_.get(), device_payload_.get());
        checkCuda(cudaGetLastError(), "Launching gather kernel");
        checkCuda(cudaDeviceSynchronize(), "Running gather kernel");
        timing.pack_ms = elapsedMs(stage);

        stage = Clock::now();
        const std::size_t payload_start = payloadStart(count_);
        if (words != 0) {
            checkCuda(cudaMemcpy(file_.get() + payload_start,
                                 device_payload_.get(), std::size_t{words} * 4,
                                 cudaMemcpyDeviceToHost),
                      "Downloading payload");
        }
        writeHeader(spec_, words, file_.get());
        file_bytes_ = payload_start + std::size_t{words} * 4;
        timing.download_ms = elapsedMs(stage);
        timing.total_ms = elapsedMs(start);
        return timing;
    }

private:
    RasterSpec spec_;
    int count_;
    std::uint32_t slot_words_;
    PinnedBuffer<std::int16_t> input_;
    PinnedBuffer<std::uint8_t> file_;
    PinnedBuffer<std::uint32_t> offsets_;
    DeviceBuffer<std::int16_t> device_pixels_;
    DeviceBuffer<std::uint32_t> device_slots_;
    DeviceBuffer<std::uint32_t> device_payload_;
    DeviceBuffer<TileEntry> device_entries_;
    DeviceBuffer<std::uint32_t> device_offsets_;
    std::size_t file_bytes_ = 0;
};

void readBytes(const std::string& path, void* destination, std::size_t bytes) {
    std::ifstream input(path, std::ios::binary);
    if (!input || std::filesystem::file_size(path) != bytes ||
        (bytes != 0 && !input.read(static_cast<char*>(destination),
                                   static_cast<std::streamsize>(bytes)))) {
        throw std::runtime_error("Could not read the expected " +
                                 std::to_string(bytes) + " bytes from " + path);
    }
}

void writeBytes(const std::string& path, const void* data, std::size_t bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(static_cast<const char*>(data),
                 static_cast<std::streamsize>(bytes));
    output.close();
    if (!output) {
        throw std::runtime_error("Could not write " + path);
    }
}

int hostThreads() {
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

int runEncode(int argc, char* argv[], bool benchmark) {
    const std::string input_path = argv[2];
    const std::string output_path = argv[3];
    RasterSpec spec{};
    spec.width = std::stoi(argv[4]);
    spec.height = std::stoi(argv[5]);
    spec.has_nodata = std::string(argv[6]) != "none";
    spec.nodata = spec.has_nodata ? std::stoi(argv[6]) : 0;
    spec.tile_size = argc > 7 ? std::stoi(argv[7]) : 64;
    const int runs = benchmark && argc > 8 ? std::stoi(argv[8]) : 1;
    validateSpec(spec);
    if (runs < 1 || runs > 1000) {
        throw std::runtime_error("Runs must be between 1 and 1000.");
    }

    GpuEncoder encoder(spec);
    readBytes(input_path, encoder.input(),
              spec.pixelCount() * sizeof(std::int16_t));
    encoder.encode();  // Warm-up, or the only pass when not benchmarking.
    if (!benchmark) {
        writeBytes(output_path, encoder.file(), encoder.fileBytes());
        std::printf("Encoded %zu bytes to %zu\n", spec.pixelCount() * 2,
                    encoder.fileBytes());
        return 0;
    }

    cudaDeviceProp properties{};
    int device = 0;
    checkCuda(cudaGetDevice(&device), "Querying CUDA device");
    checkCuda(cudaGetDeviceProperties(&properties, device),
              "Reading CUDA device properties");
    std::printf("device,%s\n", properties.name);
    std::printf("cpu_threads,%d\n", hostThreads());
    for (int run = 0; run < runs; ++run) {
        const Timing t = encoder.encode();
        std::printf("gpu,%.4f,%.4f,%.4f,%.4f,%.4f\n", t.upload_ms, t.encode_ms,
                    t.pack_ms, t.download_ms, t.total_ms);
    }

    // The CPU encoder is both a baseline and an independent check of the GPU.
    std::vector<std::uint32_t> scratch;
    std::vector<std::uint8_t> cpu_file;
    for (int threads : {1, hostThreads()}) {
        encodeCpu(encoder.input(), spec, threads, scratch);
        for (int run = 0; run < runs; ++run) {
            const auto start = Clock::now();
            cpu_file = encodeCpu(encoder.input(), spec, threads, scratch);
            std::printf("cpu,%d,%.4f\n", threads, elapsedMs(start));
        }
    }
    if (cpu_file.size() != encoder.fileBytes() ||
        std::memcmp(cpu_file.data(), encoder.file(), cpu_file.size()) != 0) {
        throw std::runtime_error("GPU and CPU encoders produced different files.");
    }
    writeBytes(output_path, encoder.file(), encoder.fileBytes());
    std::printf("bytes,%zu\n", encoder.fileBytes());
    return 0;
}

int runDecode(char* argv[]) {
    std::vector<std::uint8_t> file(std::filesystem::file_size(argv[2]));
    readBytes(argv[2], file.data(), file.size());
    const auto start = Clock::now();
    const DecodeResult result = decodeCpu(file, hostThreads());
    const double decode_ms = elapsedMs(start);
    writeBytes(argv[3], result.pixels.data(),
               result.pixels.size() * sizeof(std::int16_t));
    std::printf("decode,%d,%d,%d,%.4f\n", result.spec.width, result.spec.height,
                result.damaged_tiles, decode_ms);
    if (result.damaged_tiles != 0) {
        std::fprintf(stderr, "Warning: %d damaged tiles were filled.\n",
                     result.damaged_tiles);
        return 3;
    }
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    const std::string command = argc > 1 ? argv[1] : "";
    try {
        if (command == "encode" && (argc == 7 || argc == 8)) {
            return runEncode(argc, argv, false);
        }
        if (command == "bench" && argc >= 7 && argc <= 9) {
            return runEncode(argc, argv, true);
        }
        if (command == "decode" && argc == 4) {
            return runDecode(argv);
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    std::cerr
        << "Usage:\n"
           "  gpu_lossless_encode encode <in.raw> <out.tsc> <width> <height> "
           "<nodata|none> [tile]\n"
           "  gpu_lossless_encode bench  <in.raw> <out.tsc> <width> <height> "
           "<nodata|none> [tile] [runs]\n"
           "  gpu_lossless_encode decode <in.tsc> <out.raw>\n"
           "Rasters are little-endian Int16. Decode exits 3 if tiles were damaged.\n";
    return 1;
}
