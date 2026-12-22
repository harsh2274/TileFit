#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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

constexpr int kThreadsPerBlock = 256;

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
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::runtime_error("GPU buffer size overflow.");
        }
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&data_),
                             count * sizeof(T)),
                  "Allocating GPU buffer");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const {
        return data_;
    }

private:
    T* data_ = nullptr;
};

template <typename T>
std::vector<T> readRaw(const std::filesystem::path& path,
                       std::size_t element_count) {
    if (element_count >
        std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        throw std::runtime_error("Input file size overflow.");
    }
    const std::size_t expected_bytes = element_count * sizeof(T);
    if (std::filesystem::file_size(path) != expected_bytes ||
        expected_bytes >
            static_cast<std::size_t>(
                std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Raw input has an unexpected file size: " +
                                 path.string());
    }

    std::vector<T> values(element_count);
    std::ifstream input(path, std::ios::binary);
    if (!input ||
        !input.read(reinterpret_cast<char*>(values.data()),
                    static_cast<std::streamsize>(expected_bytes))) {
        throw std::runtime_error("Could not read raw input: " + path.string());
    }
    return values;
}

__global__ void applyClearLandMask(const std::int16_t* source,
                                   const std::uint8_t* quality,
                                   std::int16_t* destination,
                                   std::size_t pixel_count,
                                   std::int16_t nodata) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < pixel_count) {
        destination[index] =
            quality[index] == 1 ? source[index] : nodata;
    }
}

void writeRaw(const std::filesystem::path& path,
              const std::vector<std::int16_t>& values) {
    const std::size_t bytes = values.size() * sizeof(values.front());
    if (bytes > static_cast<std::size_t>(
                    std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Raw output is too large to write.");
    }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output ||
        !output.write(reinterpret_cast<const char*>(values.data()),
                      static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Could not write raw output: " + path.string());
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 7) {
        std::cerr << "Usage: gpu_quality_mask.exe <source_int16.raw> "
                     "<quality_uint8.raw> <output_int16.raw> <pixel_count> "
                     "<nodata> <runs>\n";
        return 1;
    }

    try {
        const std::filesystem::path source_path(argv[1]);
        const std::filesystem::path quality_path(argv[2]);
        const std::filesystem::path output_path(argv[3]);
        const std::size_t pixel_count =
            static_cast<std::size_t>(std::stoull(argv[4]));
        const int nodata_value = std::stoi(argv[5]);
        const int runs = std::stoi(argv[6]);
        if (pixel_count == 0 ||
            nodata_value < std::numeric_limits<std::int16_t>::min() ||
            nodata_value > std::numeric_limits<std::int16_t>::max() ||
            runs < 1 || runs > 100) {
            throw std::runtime_error(
                "Invalid pixel count, Int16 NoData value, or run count.");
        }

        int device_index = 0;
        checkCuda(cudaGetDevice(&device_index), "Querying active CUDA device");
        cudaDeviceProp device_properties{};
        checkCuda(cudaGetDeviceProperties(&device_properties, device_index),
                  "Reading CUDA device properties");
        std::string device_name(device_properties.name);
        std::replace(device_name.begin(), device_name.end(), ',', ' ');
        std::cout << "DEVICE," << device_name << '\n';

        const std::vector<std::int16_t> source =
            readRaw<std::int16_t>(source_path, pixel_count);
        const std::vector<std::uint8_t> quality =
            readRaw<std::uint8_t>(quality_path, pixel_count);
        std::vector<std::int16_t> destination(pixel_count);

        DeviceBuffer<std::int16_t> device_source(pixel_count);
        DeviceBuffer<std::uint8_t> device_quality(pixel_count);
        DeviceBuffer<std::int16_t> device_destination(pixel_count);

        checkCuda(cudaMemcpy(device_source.get(), source.data(),
                             pixel_count * sizeof(std::int16_t),
                             cudaMemcpyHostToDevice),
                  "Uploading source raster for warm-up");
        checkCuda(cudaMemcpy(device_quality.get(), quality.data(), pixel_count,
                             cudaMemcpyHostToDevice),
                  "Uploading quality mask for warm-up");
        const int block_count = static_cast<int>(
            (pixel_count + kThreadsPerBlock - 1) / kThreadsPerBlock);
        applyClearLandMask<<<block_count, kThreadsPerBlock>>>(
            device_source.get(), device_quality.get(),
            device_destination.get(), pixel_count,
            static_cast<std::int16_t>(nodata_value));
        checkCuda(cudaGetLastError(), "Launching warm-up mask kernel");
        checkCuda(cudaDeviceSynchronize(), "Synchronizing warm-up kernel");

        for (int run = 0; run < runs; ++run) {
            const auto upload_start = std::chrono::steady_clock::now();
            checkCuda(cudaMemcpy(device_source.get(), source.data(),
                                 pixel_count * sizeof(std::int16_t),
                                 cudaMemcpyHostToDevice),
                      "Uploading source raster");
            checkCuda(cudaMemcpy(device_quality.get(), quality.data(),
                                 pixel_count, cudaMemcpyHostToDevice),
                      "Uploading quality mask");
            const auto upload_end = std::chrono::steady_clock::now();

            const auto kernel_start = std::chrono::steady_clock::now();
            applyClearLandMask<<<block_count, kThreadsPerBlock>>>(
                device_source.get(), device_quality.get(),
                device_destination.get(), pixel_count,
                static_cast<std::int16_t>(nodata_value));
            checkCuda(cudaGetLastError(), "Launching clear-land mask kernel");
            checkCuda(cudaDeviceSynchronize(), "Synchronizing mask kernel");
            const auto kernel_end = std::chrono::steady_clock::now();

            const auto download_start = std::chrono::steady_clock::now();
            checkCuda(cudaMemcpy(destination.data(), device_destination.get(),
                                 pixel_count * sizeof(std::int16_t),
                                 cudaMemcpyDeviceToHost),
                      "Downloading masked raster");
            const auto download_end = std::chrono::steady_clock::now();

            const double upload_ms =
                std::chrono::duration<double, std::milli>(upload_end -
                                                          upload_start)
                    .count();
            const double kernel_ms =
                std::chrono::duration<double, std::milli>(kernel_end -
                                                          kernel_start)
                    .count();
            const double download_ms =
                std::chrono::duration<double, std::milli>(download_end -
                                                          download_start)
                    .count();
            std::cout << std::fixed << std::setprecision(6) << upload_ms << ','
                      << kernel_ms << ',' << download_ms << '\n';
        }

        writeRaw(output_path, destination);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
