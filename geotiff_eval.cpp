#include <gdal_priv.h>
#include <cpl_string.h>
#include <ogr_spatialref.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRuns = 3;
constexpr int kBlockWidth = 512;
constexpr int kBlockHeight = 128;

struct Compression {
    const char* name;
    const char* codec;
    const char* level;
};

const Compression kCompressions[] = {
    {"deflate", "DEFLATE", "9"},
    {"zstd", "ZSTD", "9"},
    {"lzw", "LZW", nullptr},
};

using DatasetPtr = std::unique_ptr<GDALDataset, void (*)(GDALDataset*)>;

void closeDataset(GDALDataset* dataset) {
    GDALClose(dataset);
}

DatasetPtr openDataset(const std::string& path, unsigned int flags) {
    auto* dataset = static_cast<GDALDataset*>(
        GDALOpenEx(path.c_str(), flags, nullptr, nullptr, nullptr));
    if (dataset == nullptr) {
        throw std::runtime_error("Could not open raster: " + path + ": " +
                                 CPLGetLastErrorMsg());
    }
    return DatasetPtr(dataset, closeDataset);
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

bool equalMetadata(CSLConstList expected, CSLConstList actual) {
    for (int index = 0; expected != nullptr && expected[index] != nullptr;
         ++index) {
        const char* separator = std::strchr(expected[index], '=');
        if (separator == nullptr) {
            return false;
        }
        const std::string key(
            expected[index],
            static_cast<std::size_t>(separator - expected[index]));
        const std::string value(separator + 1);
        const char* actual_value =
            CSLFetchNameValue(actual, key.c_str());
        if (actual_value == nullptr || value != actual_value) {
            return false;
        }
    }
    return true;
}

bool equalOptionalDouble(double expected, int expected_present,
                         double actual, int actual_present) {
    return expected_present == actual_present &&
           (!expected_present || expected == actual ||
            (std::isnan(expected) && std::isnan(actual)));
}

bool equalBandMetadata(GDALRasterBand& expected, GDALRasterBand& actual) {
    int expected_has_value = FALSE;
    int actual_has_value = FALSE;
    const double expected_nodata =
        expected.GetNoDataValue(&expected_has_value);
    const double actual_nodata = actual.GetNoDataValue(&actual_has_value);
    if (!equalOptionalDouble(expected_nodata, expected_has_value,
                             actual_nodata, actual_has_value)) {
        return false;
    }

    expected_has_value = FALSE;
    actual_has_value = FALSE;
    const double expected_scale = expected.GetScale(&expected_has_value);
    const double actual_scale = actual.GetScale(&actual_has_value);
    if (!equalOptionalDouble(expected_scale, expected_has_value, actual_scale,
                             actual_has_value)) {
        return false;
    }

    expected_has_value = FALSE;
    actual_has_value = FALSE;
    const double expected_offset = expected.GetOffset(&expected_has_value);
    const double actual_offset = actual.GetOffset(&actual_has_value);
    if (!equalOptionalDouble(expected_offset, expected_has_value,
                             actual_offset, actual_has_value)) {
        return false;
    }

    const char* expected_unit = expected.GetUnitType();
    const char* actual_unit = actual.GetUnitType();
    const char* expected_description = expected.GetDescription();
    const char* actual_description = actual.GetDescription();
    return std::string(expected_unit == nullptr ? "" : expected_unit) ==
               (actual_unit == nullptr ? "" : actual_unit) &&
           std::string(expected_description == nullptr ? "" :
                                                          expected_description) ==
               (actual_description == nullptr ? "" : actual_description) &&
           equalMetadata(expected.GetMetadata(), actual.GetMetadata());
}

bool equalSpatialMetadata(GDALDataset& expected, GDALDataset& actual) {
    if (expected.GetRasterXSize() != actual.GetRasterXSize() ||
        expected.GetRasterYSize() != actual.GetRasterYSize() ||
        expected.GetRasterCount() != actual.GetRasterCount()) {
        return false;
    }

    double expected_transform[6] = {};
    double actual_transform[6] = {};
    if (expected.GetGeoTransform(expected_transform) != CE_None ||
        actual.GetGeoTransform(actual_transform) != CE_None) {
        return false;
    }
    for (int index = 0; index < 6; ++index) {
        if (expected_transform[index] != actual_transform[index]) {
            return false;
        }
    }

    const OGRSpatialReference* expected_srs = expected.GetSpatialRef();
    const OGRSpatialReference* actual_srs = actual.GetSpatialRef();
    if (expected_srs == nullptr || actual_srs == nullptr ||
        !expected_srs->IsSame(actual_srs)) {
        return false;
    }

    if (!equalMetadata(expected.GetMetadata(), actual.GetMetadata())) {
        return false;
    }

    for (int band_index = 1; band_index <= expected.GetRasterCount();
         ++band_index) {
        GDALRasterBand* expected_band = expected.GetRasterBand(band_index);
        GDALRasterBand* actual_band = actual.GetRasterBand(band_index);
        if (expected_band == nullptr || actual_band == nullptr ||
            expected_band->GetRasterDataType() !=
                actual_band->GetRasterDataType() ||
            expected_band->GetOverviewCount() >
                actual_band->GetOverviewCount() ||
            !equalBandMetadata(*expected_band, *actual_band)) {
            return false;
        }
        for (int overview_index = 0;
             overview_index < expected_band->GetOverviewCount();
             ++overview_index) {
            GDALRasterBand* expected_overview =
                expected_band->GetOverview(overview_index);
            GDALRasterBand* actual_overview =
                actual_band->GetOverview(overview_index);
            if (expected_overview == nullptr || actual_overview == nullptr ||
                expected_overview->GetXSize() != actual_overview->GetXSize() ||
                expected_overview->GetYSize() != actual_overview->GetYSize() ||
                expected_overview->GetRasterDataType() !=
                    actual_overview->GetRasterDataType()) {
                return false;
            }
        }
        if ((expected_band->GetXSize() > 512 ||
             expected_band->GetYSize() > 512) &&
            actual_band->GetOverviewCount() == 0) {
            return false;
        }
    }
    return true;
}

bool equalBandPixels(GDALRasterBand& expected, GDALRasterBand& actual) {
    const GDALDataType data_type = expected.GetRasterDataType();
    const int bytes_per_sample = GDALGetDataTypeSizeBytes(data_type);
    if (bytes_per_sample <= 0 ||
        actual.GetRasterDataType() != data_type ||
        expected.GetXSize() != actual.GetXSize() ||
        expected.GetYSize() != actual.GetYSize()) {
        return false;
    }

    const std::size_t max_width = static_cast<std::size_t>(
        std::min(kBlockWidth, expected.GetXSize()));
    const std::size_t max_height = static_cast<std::size_t>(
        std::min(kBlockHeight, expected.GetYSize()));
    if (max_width > std::numeric_limits<std::size_t>::max() /
                        max_height / static_cast<std::size_t>(bytes_per_sample)) {
        throw std::runtime_error("Raster block is too large to verify.");
    }
    const std::size_t buffer_size =
        max_width * max_height * static_cast<std::size_t>(bytes_per_sample);
    std::vector<std::uint8_t> expected_buffer(buffer_size);
    std::vector<std::uint8_t> actual_buffer(buffer_size);

    for (int y = 0; y < expected.GetYSize(); y += kBlockHeight) {
        const int height =
            std::min(kBlockHeight, expected.GetYSize() - y);
        for (int x = 0; x < expected.GetXSize(); x += kBlockWidth) {
            const int width = std::min(kBlockWidth, expected.GetXSize() - x);
            const std::size_t bytes =
                static_cast<std::size_t>(width) * height * bytes_per_sample;
            if (expected.RasterIO(GF_Read, x, y, width, height,
                                 expected_buffer.data(), width, height,
                                 data_type, 0, 0, nullptr) != CE_None ||
                actual.RasterIO(GF_Read, x, y, width, height,
                                actual_buffer.data(), width, height, data_type,
                                0, 0, nullptr) != CE_None) {
                throw std::runtime_error("Could not read pixels for validation: " +
                                         std::string(CPLGetLastErrorMsg()));
            }
            if (std::memcmp(expected_buffer.data(), actual_buffer.data(),
                            bytes) != 0) {
                return false;
            }
        }
    }
    return true;
}

bool equalRasterPixels(GDALDataset& expected, GDALDataset& actual) {
    if (expected.GetRasterCount() != actual.GetRasterCount()) {
        return false;
    }
    for (int band_index = 1; band_index <= expected.GetRasterCount();
         ++band_index) {
        GDALRasterBand* expected_band = expected.GetRasterBand(band_index);
        GDALRasterBand* actual_band = actual.GetRasterBand(band_index);
        if (!equalBandPixels(*expected_band, *actual_band)) {
            return false;
        }
        for (int overview_index = 0;
             overview_index < expected_band->GetOverviewCount();
             ++overview_index) {
            if (!equalBandPixels(*expected_band->GetOverview(overview_index),
                                 *actual_band->GetOverview(overview_index))) {
                return false;
            }
        }
    }
    return true;
}

std::size_t uncompressedBytes(const GDALDataset& dataset) {
    std::size_t bytes = 0;
    for (int band_index = 1; band_index <= dataset.GetRasterCount();
         ++band_index) {
        const GDALRasterBand* band = dataset.GetRasterBand(band_index);
        const int sample_bytes =
            GDALGetDataTypeSizeBytes(band->GetRasterDataType());
        const std::size_t width =
            static_cast<std::size_t>(band->GetXSize());
        const std::size_t height =
            static_cast<std::size_t>(band->GetYSize());
        if (sample_bytes <= 0 ||
            width > std::numeric_limits<std::size_t>::max() / height /
                        static_cast<std::size_t>(sample_bytes)) {
            throw std::runtime_error("Raster dimensions are too large.");
        }
        const std::size_t band_bytes =
            width * height * static_cast<std::size_t>(sample_bytes);
        if (bytes > std::numeric_limits<std::size_t>::max() - band_bytes) {
            throw std::runtime_error("Raster byte count overflow.");
        }
        bytes += band_bytes;
    }
    return bytes;
}

std::string makeOutputPath(const std::filesystem::path& output_directory,
                           const std::filesystem::path& input_path,
                           const char* codec) {
    return (output_directory /
            (input_path.stem().string() + "_" + codec + "_cog.tif"))
        .string();
}

const char* overviewResampling(const std::string& input_path) {
    std::string filename = std::filesystem::path(input_path).filename().string();
    std::transform(filename.begin(), filename.end(), filename.begin(),
                   [](unsigned char value) {
                       return static_cast<char>(std::tolower(value));
                   });
    return filename.find("fmask") != std::string::npos ? "NEAREST" : "AVERAGE";
}

void benchmarkInput(const std::string& input_path,
                    const std::filesystem::path& output_directory,
                    std::ofstream& output_file) {
    DatasetPtr source = openDataset(input_path, GDAL_OF_RASTER | GDAL_OF_READONLY);
    if (source->GetRasterCount() == 0 || source->GetSpatialRef() == nullptr) {
        throw std::runtime_error("Input must have raster bands and a CRS: " +
                                 input_path);
    }
    double geotransform[6] = {};
    if (source->GetGeoTransform(geotransform) != CE_None) {
        throw std::runtime_error("Input has no geotransform: " + input_path);
    }

    const std::size_t raw_bytes = uncompressedBytes(*source);
    const std::size_t pixel_count =
        static_cast<std::size_t>(source->GetRasterXSize()) *
        static_cast<std::size_t>(source->GetRasterYSize());
    const std::uintmax_t source_bytes =
        std::filesystem::file_size(input_path);
    const char* resampling = overviewResampling(input_path);
    int overview_count = 0;
    for (int band_index = 1; band_index <= source->GetRasterCount();
         ++band_index) {
        overview_count = std::max(
            overview_count,
            source->GetRasterBand(band_index)->GetOverviewCount());
    }

    for (const Compression& compression : kCompressions) {
        const std::string output_path =
            makeOutputPath(output_directory, input_path, compression.name);
        if (std::filesystem::exists(output_path)) {
            throw std::runtime_error(
                "Refusing to overwrite existing output: " + output_path);
        }

        for (int run = 1; run <= kRuns; ++run) {
            char** options = nullptr;
            options = CSLSetNameValue(options, "COMPRESS", compression.codec);
            options = CSLSetNameValue(options, "PREDICTOR", "YES");
            options = CSLSetNameValue(options, "BLOCKSIZE", "512");
            options = CSLSetNameValue(options, "NUM_THREADS", "ALL_CPUS");
            options = CSLSetNameValue(
                options, "OVERVIEWS",
                overview_count > 0 ? "FORCE_USE_EXISTING" : "AUTO");
            options =
                CSLSetNameValue(options, "OVERVIEW_RESAMPLING", resampling);
            if (compression.level != nullptr) {
                options =
                    CSLSetNameValue(options, "LEVEL", compression.level);
            }

            GDALDriver* driver =
                GetGDALDriverManager()->GetDriverByName("COG");
            if (driver == nullptr) {
                CSLDestroy(options);
                throw std::runtime_error("GDAL COG driver is unavailable.");
            }

            CPLErrorReset();
            const auto encode_start = std::chrono::steady_clock::now();
            GDALDataset* encoded_raw = driver->CreateCopy(
                output_path.c_str(), source.get(), FALSE, options, nullptr,
                nullptr);
            const auto encode_end = std::chrono::steady_clock::now();
            CSLDestroy(options);
            if (encoded_raw == nullptr) {
                throw std::runtime_error(
                    std::string("Could not create ") + compression.name +
                    " COG: " +
                    CPLGetLastErrorMsg());
            }
            GDALClose(encoded_raw);

            DatasetPtr encoded = openDataset(
                output_path, GDAL_OF_RASTER | GDAL_OF_READONLY);
            const auto verify_start = std::chrono::steady_clock::now();
            const bool metadata_match =
                equalSpatialMetadata(*source, *encoded);
            const bool exact_match =
                metadata_match && equalRasterPixels(*source, *encoded);
            const auto verify_end = std::chrono::steady_clock::now();
            if (!metadata_match || !exact_match) {
                throw std::runtime_error(
                    "Validation failed for " + output_path +
                    ": raster values or geospatial metadata changed.");
            }

            const std::uintmax_t encoded_bytes =
                std::filesystem::file_size(output_path);
            const double encode_ms =
                std::chrono::duration<double, std::milli>(encode_end -
                                                           encode_start)
                    .count();
            const double verify_ms =
                std::chrono::duration<double, std::milli>(verify_end -
                                                           verify_start)
                    .count();
            const double source_saved_pct =
                (1.0 - static_cast<double>(encoded_bytes) /
                           static_cast<double>(source_bytes)) *
                100.0;
            const double compression_ratio =
                static_cast<double>(raw_bytes) /
                static_cast<double>(encoded_bytes);

            output_file << run << ',' << compression.name << ",COG,"
                        << csvEscape(input_path) << ','
                        << source->GetRasterXSize() << ','
                        << source->GetRasterYSize() << ','
                        << source->GetRasterCount() << ','
                        << GDALGetDataTypeName(
                               source->GetRasterBand(1)->GetRasterDataType())
                        << ',' << encoded->GetRasterBand(1)->GetOverviewCount()
                        << ',' << resampling << ',' << raw_bytes << ','
                        << source_bytes << ','
                        << encoded_bytes << ',' << compression_ratio << ','
                        << source_saved_pct << ',' << encode_ms << ','
                        << verify_ms << ','
                        << static_cast<double>(pixel_count) /
                               (encode_ms * 1000.0)
                        << ','
                        << static_cast<double>(pixel_count) /
                               (verify_ms * 1000.0)
                        << ",true,true,true\n";
            if (!output_file) {
                throw std::runtime_error("Failed while writing benchmark CSV.");
            }

            if (run < kRuns) {
                encoded.reset();
                std::error_code error;
                std::filesystem::remove(output_path, error);
                if (error) {
                    throw std::runtime_error(
                        "Could not remove temporary benchmark output: " +
                        error.message());
                }
            }
        }
        std::cout << "Validated " << compression.name << " COG for "
                  << input_path << '\n';
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <output_directory> <input.tif> [input2.tif ...]\n";
        return 1;
    }

    try {
        GDALAllRegister();
        const std::filesystem::path output_directory(argv[1]);
        std::filesystem::create_directories(output_directory);

        const std::filesystem::path csv_path =
            output_directory / "geotiff_benchmark.csv";
        if (std::filesystem::exists(csv_path)) {
            throw std::runtime_error(
                "Refusing to overwrite existing benchmark CSV: " +
                csv_path.string());
        }
        std::ofstream output_file(csv_path, std::ios::out | std::ios::trunc);
        if (!output_file) {
            throw std::runtime_error("Could not open benchmark CSV: " +
                                     csv_path.string());
        }
        output_file
            << "run,codec,format,input_file,width,height,bands,data_type,"
               "overview_count,overview_resampling,raw_pixel_bytes,"
               "source_file_bytes,encoded_bytes,"
               "compression_ratio,source_space_saved_pct,encode_ms,"
               "verify_ms,encode_mpix_per_s,verify_mpix_per_s,"
               "metadata_match,exact_pixels,cog_output\n"
            << std::fixed << std::setprecision(3);

        for (int argument = 2; argument < argc; ++argument) {
            benchmarkInput(argv[argument], output_directory, output_file);
        }

        output_file.close();
        if (!output_file) {
            throw std::runtime_error("Failed while closing benchmark CSV.");
        }
        std::cout << "Wrote geospatial benchmark results to "
                  << csv_path.string() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
