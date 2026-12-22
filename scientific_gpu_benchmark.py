"""Benchmark CUDA clear-land masking while writing validated scientific COGs."""

import argparse
import csv
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from osgeo import gdal
except ImportError as error:
    raise SystemExit(
        "GDAL Python bindings are required. Run this with the MSYS2 UCRT64 "
        "Python interpreter."
    ) from error


INDEX_NAMES = {"EVI", "MSAVI", "NBR", "NBR2", "NDMI", "NDVI", "NDWI", "SAVI", "TVI"}
SCENE_PATTERN = re.compile(
    r"(T\d{2}[A-Z]{3}\.\d{7}T\d{6}\.v\d+\.\d+)", re.IGNORECASE
)
INDEX_PATTERN = re.compile(r"\.([A-Z0-9]+)\.tif$", re.IGNORECASE)
CLEAR_LAND = 1
RUNS = 3
QUALITY_POLICY = (
    "Keep only quality-mask class 1 (clear land); set all other classes to "
    "the source Int16 NoData value."
)


def discover_indices(directory, scene):
    matches = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".tif":
            continue
        scene_match = SCENE_PATTERN.search(path.name)
        index_match = INDEX_PATTERN.search(path.name)
        if (
            scene_match is not None
            and scene_match.group(1).upper() == scene
            and index_match is not None
            and index_match.group(1).upper() in INDEX_NAMES
        ):
            matches.append((index_match.group(1).upper(), path))
    if not matches:
        raise FileNotFoundError(
            f"No HLS vegetation-index rasters for {scene} in {directory}"
        )
    return matches


def open_raster(path):
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Could not open raster: {path}")
    return dataset


def validate_alignment(reference, candidate, candidate_path):
    if (
        reference.RasterCount != 1
        or candidate.RasterCount != 1
        or reference.RasterXSize != candidate.RasterXSize
        or reference.RasterYSize != candidate.RasterYSize
    ):
        raise ValueError(
            f"Raster dimensions or band count do not match: {candidate_path}"
        )
    reference_transform = reference.GetGeoTransform()
    candidate_transform = candidate.GetGeoTransform()
    if any(
        abs(expected - actual) > 1e-9
        for expected, actual in zip(reference_transform, candidate_transform)
    ):
        raise ValueError(f"Geotransform does not match: {candidate_path}")
    reference_srs = reference.GetSpatialRef()
    candidate_srs = candidate.GetSpatialRef()
    if (
        reference_srs is None
        or candidate_srs is None
        or not reference_srs.IsSame(candidate_srs)
    ):
        raise ValueError(f"CRS does not match: {candidate_path}")


def apply_clear_land_mask(source, quality, nodata):
    return np.where(quality == CLEAR_LAND, source, nodata).astype(
        source.dtype, copy=False
    )


def filtered_metadata(metadata):
    return {
        key: value
        for key, value in (metadata or {}).items()
        if not key.upper().startswith("STATISTICS_")
    }


def create_memory_raster(source_dataset, source_band, values, quality_mask_path):
    driver = gdal.GetDriverByName("MEM")
    if driver is None:
        raise RuntimeError("GDAL MEM driver is unavailable.")
    dataset = driver.Create(
        "",
        source_dataset.RasterXSize,
        source_dataset.RasterYSize,
        1,
        gdal.GDT_Int16,
    )
    if dataset is None:
        raise RuntimeError("Could not allocate output raster in memory.")

    dataset.SetProjection(source_dataset.GetProjection())
    dataset.SetGeoTransform(source_dataset.GetGeoTransform())
    dataset.SetMetadata(filtered_metadata(source_dataset.GetMetadata()))
    dataset.SetMetadataItem("QUALITY_MASK_FILE", quality_mask_path.name)
    dataset.SetMetadataItem("QUALITY_MASK_POLICY", QUALITY_POLICY)
    band = dataset.GetRasterBand(1)
    band.SetDescription(source_band.GetDescription())
    nodata = source_band.GetNoDataValue()
    band.SetNoDataValue(nodata)
    scale = source_band.GetScale()
    offset = source_band.GetOffset()
    if scale is not None:
        band.SetScale(scale)
    if offset is not None:
        band.SetOffset(offset)
    unit = source_band.GetUnitType()
    if unit:
        band.SetUnitType(unit)
    band_metadata = filtered_metadata(source_band.GetMetadata())
    if band_metadata:
        band.SetMetadata(band_metadata)
    band.SetRasterColorInterpretation(source_band.GetRasterColorInterpretation())
    if band.WriteArray(values) != gdal.CE_None:
        raise RuntimeError("Could not populate output raster in memory.")
    dataset.FlushCache()
    return dataset


def create_zstd_cog(source_dataset, source_band, values, mask_path, output_path):
    memory_dataset = create_memory_raster(
        source_dataset, source_band, values, mask_path
    )
    driver = gdal.GetDriverByName("COG")
    if driver is None:
        raise RuntimeError("GDAL COG driver is unavailable.")
    options = [
        "COMPRESS=ZSTD",
        "LEVEL=9",
        "PREDICTOR=YES",
        "BLOCKSIZE=512",
        "NUM_THREADS=ALL_CPUS",
        "OVERVIEWS=AUTO",
        "OVERVIEW_RESAMPLING=AVERAGE",
    ]
    start = time.perf_counter()
    output = driver.CreateCopy(
        str(output_path), memory_dataset, strict=True, options=options
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if output is None:
        memory_dataset = None
        raise RuntimeError(
            f"Could not create COG {output_path}: {gdal.GetLastErrorMsg()}"
        )
    output = None
    memory_dataset = None
    return elapsed_ms


def validate_cog(source_dataset, source_band, expected, cog_path):
    candidate = open_raster(cog_path)
    if (
        candidate.RasterXSize != source_dataset.RasterXSize
        or candidate.RasterYSize != source_dataset.RasterYSize
        or candidate.RasterCount != 1
    ):
        raise RuntimeError(f"Output COG dimensions changed: {cog_path}")

    if candidate.GetGeoTransform() != source_dataset.GetGeoTransform():
        raise RuntimeError(f"Output COG geotransform changed: {cog_path}")
    source_srs = source_dataset.GetSpatialRef()
    candidate_srs = candidate.GetSpatialRef()
    if (
        source_srs is None
        or candidate_srs is None
        or not source_srs.IsSame(candidate_srs)
    ):
        raise RuntimeError(f"Output COG CRS changed: {cog_path}")

    output_band = candidate.GetRasterBand(1)
    if output_band.DataType != gdal.GDT_Int16:
        raise RuntimeError(f"Output COG data type changed: {cog_path}")
    if output_band.GetNoDataValue() != source_band.GetNoDataValue():
        raise RuntimeError(f"Output COG NoData changed: {cog_path}")
    if output_band.GetScale() != source_band.GetScale():
        raise RuntimeError(f"Output COG scale changed: {cog_path}")
    if output_band.GetOffset() != source_band.GetOffset():
        raise RuntimeError(f"Output COG offset changed: {cog_path}")
    if output_band.GetDescription() != source_band.GetDescription():
        raise RuntimeError(f"Output COG band description changed: {cog_path}")
    if output_band.GetUnitType() != source_band.GetUnitType():
        raise RuntimeError(f"Output COG band unit changed: {cog_path}")
    for key, value in filtered_metadata(source_dataset.GetMetadata()).items():
        if candidate.GetMetadataItem(key) != value:
            raise RuntimeError(f"Output COG metadata changed ({key}): {cog_path}")
    for key, value in filtered_metadata(source_band.GetMetadata()).items():
        if output_band.GetMetadataItem(key) != value:
            raise RuntimeError(f"Output COG band metadata changed ({key}): {cog_path}")
    actual = output_band.ReadAsArray()
    if actual is None or not np.array_equal(actual, expected):
        raise RuntimeError(f"Output COG pixels are not exact: {cog_path}")
    if output_band.GetOverviewCount() == 0:
        raise RuntimeError(f"Output COG has no internal overviews: {cog_path}")
    overview_count = output_band.GetOverviewCount()
    candidate = None
    return overview_count


def parse_gpu_output(result, run_count):
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines or not lines[0].startswith("DEVICE,"):
        raise RuntimeError("GPU executable did not report its CUDA device.")
    device_name = lines[0].split(",", 1)[1]
    timings = []
    for line in lines[1:]:
        fields = line.split(",")
        if len(fields) != 3:
            raise RuntimeError(f"Unexpected GPU timing row: {line}")
        timings.append(tuple(float(value) for value in fields))
    if len(timings) != run_count:
        raise RuntimeError(
            f"GPU executable returned {len(timings)} timing rows; "
            f"expected {run_count}."
        )
    return device_name, timings


def benchmark_index(
    index_name,
    source_path,
    quality_dataset,
    quality_array,
    output_directory,
    executable,
    run_count,
):
    source_dataset = open_raster(source_path)
    validate_alignment(quality_dataset, source_dataset, source_path)
    source_band = source_dataset.GetRasterBand(1)
    if source_band.DataType != gdal.GDT_Int16:
        raise ValueError(f"Expected an Int16 vegetation index: {source_path}")
    nodata = source_band.GetNoDataValue()
    if nodata is None or int(nodata) != nodata:
        raise ValueError(f"Expected an integer NoData value: {source_path}")
    nodata = int(nodata)

    start = time.perf_counter()
    source_array = source_band.ReadAsArray()
    if source_array is None or source_array.dtype != np.dtype(np.int16):
        raise RuntimeError(f"Could not read Int16 pixels from {source_path}")
    input_read_ms = (time.perf_counter() - start) * 1000.0
    if source_array.shape != quality_array.shape:
        raise ValueError(f"Quality mask shape does not match {source_path}")

    cpu_times = []
    cpu_result = None
    for _ in range(run_count):
        start = time.perf_counter()
        cpu_result = apply_clear_land_mask(source_array, quality_array, nodata)
        cpu_times.append((time.perf_counter() - start) * 1000.0)

    pixel_count = source_array.size
    stem = source_path.stem
    output_cog = output_directory / f"{stem}_clearland_zstd_cog.tif"
    if output_cog.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_cog}")

    with tempfile.TemporaryDirectory(
        prefix=f"{index_name.lower()}_gpu_", dir=str(output_directory)
    ) as temporary:
        temporary_directory = Path(temporary)
        cpu_reference_cog = (
            temporary_directory / f"{stem}_cpu_reference_zstd_cog.tif"
        )
        source_raw = temporary_directory / "source_int16.raw"
        quality_raw = temporary_directory / "quality_uint8.raw"
        gpu_raw = temporary_directory / "gpu_output_int16.raw"
        handoff_start = time.perf_counter()
        np.ascontiguousarray(source_array).tofile(source_raw)
        np.ascontiguousarray(quality_array, dtype=np.uint8).tofile(quality_raw)
        gpu_handoff_write_ms = (time.perf_counter() - handoff_start) * 1000.0

        command = [
            str(executable),
            str(source_raw),
            str(quality_raw),
            str(gpu_raw),
            str(pixel_count),
            str(nodata),
            str(run_count),
        ]
        process_start = time.perf_counter()
        process_result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        gpu_process_wall_ms = (time.perf_counter() - process_start) * 1000.0

        device_name, gpu_timings = parse_gpu_output(process_result, run_count)
        result_read_start = time.perf_counter()
        gpu_result = np.fromfile(gpu_raw, dtype=np.int16)
        gpu_output_read_ms = (time.perf_counter() - result_read_start) * 1000.0
        if gpu_result.size != pixel_count:
            raise RuntimeError(f"GPU output has an unexpected size for {index_name}")
        gpu_result = gpu_result.reshape(source_array.shape)

        cpu_gpu_exact = np.array_equal(cpu_result, gpu_result)
        if not cpu_gpu_exact:
            raise RuntimeError(
                f"CPU/GPU quality-mask results differ for {index_name}"
            )

        quality_mask_name = Path(quality_dataset.GetDescription()).name
        cpu_cog_encode_ms = create_zstd_cog(
            source_dataset,
            source_band,
            cpu_result,
            Path(quality_mask_name),
            cpu_reference_cog,
        )
        gpu_cog_encode_ms = create_zstd_cog(
            source_dataset,
            source_band,
            gpu_result,
            Path(quality_mask_name),
            output_cog,
        )
        cpu_overview_count = validate_cog(
            source_dataset, source_band, cpu_result, cpu_reference_cog
        )
        gpu_overview_count = validate_cog(
            source_dataset, source_band, gpu_result, output_cog
        )
        if cpu_overview_count != gpu_overview_count:
            raise RuntimeError(
                f"CPU/GPU COG overview counts differ for {index_name}"
            )

    gpu_upload = [row[0] for row in gpu_timings]
    gpu_kernel = [row[1] for row in gpu_timings]
    gpu_download = [row[2] for row in gpu_timings]
    gpu_data_path = [
        upload + kernel + download
        for upload, kernel, download in gpu_timings
    ]
    cpu_mean = statistics.mean(cpu_times)
    gpu_data_path_mean = statistics.mean(gpu_data_path)
    output_bytes = output_cog.stat().st_size
    clear_land_pixels = int(np.count_nonzero(quality_array == CLEAR_LAND))
    masked_pixels = pixel_count - clear_land_pixels
    row = {
        "index": index_name,
        "source_file": source_path.name,
        "gpu_device": device_name,
        "runs": run_count,
        "pixels": pixel_count,
        "input_read_ms": round(input_read_ms, 3),
        "cpu_filter_ms_mean": round(cpu_mean, 3),
        "cpu_filter_ms_stddev": round(
            statistics.stdev(cpu_times) if run_count > 1 else 0.0, 3
        ),
        "gpu_upload_ms_mean": round(statistics.mean(gpu_upload), 3),
        "gpu_kernel_ms_mean": round(statistics.mean(gpu_kernel), 3),
        "gpu_download_ms_mean": round(statistics.mean(gpu_download), 3),
        "gpu_transfer_kernel_ms_mean": round(gpu_data_path_mean, 3),
        "gpu_process_wall_ms": round(gpu_process_wall_ms, 3),
        "gpu_handoff_write_ms": round(gpu_handoff_write_ms, 3),
        "gpu_output_read_ms": round(gpu_output_read_ms, 3),
        "cpu_vs_gpu_transfer_kernel_speedup": round(
            cpu_mean / gpu_data_path_mean if gpu_data_path_mean > 0 else 0.0, 3
        ),
        "cpu_cog_encode_ms": round(cpu_cog_encode_ms, 3),
        "gpu_result_cog_encode_ms": round(gpu_cog_encode_ms, 3),
        "masked_output_bytes": output_bytes,
        "clear_land_pixels": clear_land_pixels,
        "masked_pixels": masked_pixels,
        "masked_pct": round(100.0 * masked_pixels / pixel_count, 3),
        "cpu_gpu_exact": cpu_gpu_exact,
        "cog_pixels_exact": True,
        "metadata_match": True,
        "cog_overview_count": gpu_overview_count,
        "cog_codec": "ZSTD",
        "cog_compression_runs_on_cpu": True,
    }
    source_dataset = None
    return row


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare CPU and CUDA clear-land masking for HLS Int16 rasters, "
            "then write exact ZSTD COG outputs."
        )
    )
    parser.add_argument("quality_mask", type=Path, help="quality_mask_cog.tif")
    parser.add_argument("--vi-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--gpu-exe",
        type=Path,
        default=Path(__file__).with_name("gpu_quality_mask.exe"),
    )
    parser.add_argument("--runs", type=int, default=RUNS)
    arguments = parser.parse_args()

    quality_path = arguments.quality_mask.resolve()
    vi_directory = arguments.vi_dir.resolve()
    output_directory = arguments.output_dir.resolve()
    executable = arguments.gpu_exe.resolve()
    if not quality_path.is_file():
        parser.error(f"Quality-mask COG not found: {quality_path}")
    if not vi_directory.is_dir():
        parser.error(f"Vegetation-index directory not found: {vi_directory}")
    if not executable.is_file():
        parser.error(
            f"CUDA executable not found: {executable}. Build gpu_quality_mask.cu "
            "with nvcc first."
        )
    if arguments.runs < 1 or arguments.runs > 100:
        parser.error("runs must be between 1 and 100")

    try:
        gdal.UseExceptions()
        quality_dataset = open_raster(quality_path)
        quality_band = quality_dataset.GetRasterBand(1)
        if (
            quality_dataset.RasterCount != 1
            or quality_band.DataType != gdal.GDT_Byte
            or quality_band.GetNoDataValue() != 255
        ):
            raise ValueError(
                "Expected the Byte HLS quality-mask COG with NoData value 255."
            )
        source_fmask = quality_dataset.GetMetadataItem("SOURCE_FMASK")
        if not source_fmask:
            raise ValueError(
                "Quality-mask COG is missing SOURCE_FMASK metadata; "
                "cannot select matching indices."
            )
        scene_match = SCENE_PATTERN.search(source_fmask)
        if scene_match is None:
            raise ValueError(
                f"Could not identify scene from quality-mask metadata: {source_fmask}"
            )
        scene = scene_match.group(1).upper()
        index_files = discover_indices(vi_directory, scene)
        output_directory.mkdir(parents=True, exist_ok=True)
        csv_path = output_directory / "scientific_gpu_benchmark.csv"
        if csv_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing benchmark CSV: {csv_path}"
            )

        quality_array = quality_band.ReadAsArray()
        if quality_array is None:
            raise RuntimeError("Could not read quality-mask pixels.")
        output_paths = [
            output_directory / f"{path.stem}_clearland_zstd_cog.tif"
            for _, path in index_files
        ]
        existing = [path for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing COG: {existing[0]}"
            )

        rows = []
        for index_name, source_path in index_files:
            print(f"Benchmarking {index_name}: {source_path.name}")
            row = benchmark_index(
                index_name,
                source_path,
                quality_dataset,
                quality_array,
                output_directory,
                executable,
                arguments.runs,
            )
            rows.append(row)
            print(
                f"  CPU filter {row['cpu_filter_ms_mean']} ms; "
                f"GPU transfer+kernel {row['gpu_transfer_kernel_ms_mean']} ms; "
                f"exact={row['cpu_gpu_exact']}"
            )

        with csv_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote benchmark results to {csv_path}")
        print(
            "Note: CUDA accelerates the mask operation only; both COG outputs "
            "are encoded by GDAL on the CPU."
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if error.stderr else str(error)
        parser.exit(2, f"CUDA benchmark failed: {detail}\n")
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
