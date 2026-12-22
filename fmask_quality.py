"""Summarize HLS Fmask quality and create a georeferenced analysis mask."""

import argparse
import csv
import re
import tempfile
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
BLOCK_SIZE = 512

FILL = 255
REJECTED = 0
CLEAR_LAND = 1
CLEAR_WATER = 2

FLAG_BITS = {
    "cirrus": 0,
    "cloud": 1,
    "adjacent_to_cloud": 2,
    "cloud_shadow": 3,
    "snow_ice": 4,
    "water": 5,
}
AEROSOL_LEVELS = ("climatology", "low", "average", "high")
EXCLUDED_FLAGS = (
    "cirrus",
    "cloud",
    "adjacent_to_cloud",
    "cloud_shadow",
    "snow_ice",
)
QUALITY_POLICY = (
    "Clear observation excludes cirrus, cloud, cloud-adjacent, cloud shadow, "
    "snow/ice, and high aerosol. Clear land additionally excludes water."
)


def decode_fmask_block(values, nodata):
    """Return class codes, validity, flags, aerosol levels, and clear masks."""
    values = np.asarray(values, dtype=np.uint8)
    valid = values != nodata
    flags = {
        name: valid & (((values >> bit) & 1).astype(bool))
        for name, bit in FLAG_BITS.items()
    }
    aerosol = ((values >> 6) & 0b11).astype(np.uint8)

    clear_observation = valid & (aerosol != 3)
    for name in EXCLUDED_FLAGS:
        clear_observation &= ~flags[name]

    clear_land = clear_observation & ~flags["water"]
    clear_water = clear_observation & flags["water"]

    classes = np.full(values.shape, REJECTED, dtype=np.uint8)
    classes[clear_land] = CLEAR_LAND
    classes[clear_water] = CLEAR_WATER
    classes[~valid] = FILL
    return classes, valid, flags, aerosol, clear_observation, clear_land


def validate_fmask_definition(dataset):
    description = dataset.GetMetadataItem("Fmask bit description")
    if not description:
        raise ValueError(
            "Fmask metadata is missing 'Fmask bit description'; refusing to "
            "assume a bit layout."
        )

    normalized = re.sub(r"\s+", " ", description.lower())
    required_fields = (
        r"\b7\s*-\s*6\s+aerosol\b",
        r"\b5\s+water\b",
        r"\b4\s+snow/ice\b",
        r"\b3\s+cloud shadow\b",
        r"\b2\s+adjacent to cloud\b",
        r"\b1\s+cloud\b",
        r"\b0\s+cirrus cloud\b",
    )
    if any(re.search(field, normalized) is None for field in required_fields):
        raise ValueError(
            "Unsupported Fmask bit definition. Expected HLS bit assignments "
            "for cirrus, cloud, adjacency, shadow, snow/ice, water, and aerosol."
        )

    aerosol_codes = (
        (r"\b00\s*-\s*climatology\b", "climatology"),
        (r"\b01\s*-\s*low\b", "low"),
        (r"\b10\s*-\s*average\b", "average"),
        (r"\b11\s*-\s*high\b", "high"),
    )
    if any(re.search(pattern, normalized) is None for pattern, _ in aerosol_codes):
        raise ValueError("Unsupported HLS aerosol-level codes in Fmask metadata.")
    return description


def scene_key(path):
    match = SCENE_PATTERN.search(path.name)
    if match is None:
        raise ValueError(
            f"Could not identify the HLS tile/date/version in {path.name}"
        )
    return match.group(1).upper()


def find_index_files(directory, expected_scene):
    matches = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".tif":
            continue
        scene_match = SCENE_PATTERN.search(path.name)
        index_match = INDEX_PATTERN.search(path.name)
        if (
            scene_match is not None
            and scene_match.group(1).upper() == expected_scene
            and index_match is not None
            and index_match.group(1).upper() in INDEX_NAMES
        ):
            matches.append((index_match.group(1).upper(), path))
    return matches


def open_raster(path):
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"Could not open raster: {path}")
    return dataset


def validate_alignment(reference, candidate, candidate_path):
    if (
        candidate.RasterCount != 1
        or candidate.RasterXSize != reference.RasterXSize
        or candidate.RasterYSize != reference.RasterYSize
    ):
        raise ValueError(
            f"Raster dimensions/bands do not match the Fmask grid: "
            f"{candidate_path}"
        )

    reference_transform = reference.GetGeoTransform()
    candidate_transform = candidate.GetGeoTransform()
    if any(
        abs(expected - actual) > 1e-9
        for expected, actual in zip(reference_transform, candidate_transform)
    ):
        raise ValueError(f"Geotransform does not match the Fmask grid: {candidate_path}")

    reference_srs = reference.GetSpatialRef()
    candidate_srs = candidate.GetSpatialRef()
    if (
        reference_srs is None
        or candidate_srs is None
        or not reference_srs.IsSame(candidate_srs)
    ):
        raise ValueError(f"CRS does not match the Fmask grid: {candidate_path}")


def raster_windows(width, height):
    for y_offset in range(0, height, BLOCK_SIZE):
        block_height = min(BLOCK_SIZE, height - y_offset)
        for x_offset in range(0, width, BLOCK_SIZE):
            block_width = min(BLOCK_SIZE, width - x_offset)
            yield x_offset, y_offset, block_width, block_height


def count_pixels(mask):
    return int(np.count_nonzero(mask))


def percentage(count, denominator):
    return 100.0 * count / denominator if denominator else 0.0


def pixel_area_square_metres(dataset):
    spatial_reference = dataset.GetSpatialRef()
    if spatial_reference is None or not spatial_reference.IsProjected():
        raise ValueError("Area reporting requires a projected HLS raster CRS.")
    linear_units_to_metres = spatial_reference.GetLinearUnits()
    if not np.isfinite(linear_units_to_metres) or linear_units_to_metres <= 0:
        raise ValueError("Raster CRS has invalid linear units.")
    transform = dataset.GetGeoTransform()
    area_in_crs_units = abs(
        transform[1] * transform[5] - transform[2] * transform[4]
    )
    return area_in_crs_units * linear_units_to_metres**2


def create_mask_dataset(path, reference, fmask_path, bit_description):
    driver = gdal.GetDriverByName("GTiff")
    if driver is None:
        raise RuntimeError("GDAL GTiff driver is unavailable.")
    mask = driver.Create(
        str(path),
        reference.RasterXSize,
        reference.RasterYSize,
        1,
        gdal.GDT_Byte,
        options=[
            "TILED=YES",
            f"BLOCKXSIZE={BLOCK_SIZE}",
            f"BLOCKYSIZE={BLOCK_SIZE}",
            "COMPRESS=DEFLATE",
        ],
    )
    if mask is None:
        raise RuntimeError(f"Could not create temporary quality mask: {path}")

    mask.SetProjection(reference.GetProjection())
    mask.SetGeoTransform(reference.GetGeoTransform())
    mask.SetMetadataItem("SOURCE_FMASK", fmask_path.name)
    mask.SetMetadataItem("QUALITY_POLICY", QUALITY_POLICY)
    mask.SetMetadataItem("Fmask bit description", bit_description)

    band = mask.GetRasterBand(1)
    band.SetDescription("HLS quality analysis class")
    band.SetNoDataValue(FILL)
    band.SetMetadataItem("CLASS_0", "Rejected by quality policy")
    band.SetMetadataItem("CLASS_1", "Clear land; usable for vegetation analysis")
    band.SetMetadataItem("CLASS_2", "Clear water; not included in vegetation mask")
    band.SetMetadataItem("CLASS_255", "Fmask fill or unavailable")

    color_table = gdal.ColorTable()
    color_table.SetColorEntry(REJECTED, (205, 55, 55, 255))
    color_table.SetColorEntry(CLEAR_LAND, (55, 160, 75, 255))
    color_table.SetColorEntry(CLEAR_WATER, (55, 125, 205, 255))
    color_table.SetColorEntry(FILL, (0, 0, 0, 0))
    band.SetRasterColorTable(color_table)
    band.SetRasterColorInterpretation(gdal.GCI_PaletteIndex)
    return mask


def write_cog(source_path, output_path):
    source = open_raster(source_path)
    driver = gdal.GetDriverByName("COG")
    if driver is None:
        raise RuntimeError("GDAL COG driver is unavailable.")
    options = [
        "COMPRESS=DEFLATE",
        "BLOCKSIZE=512",
        "OVERVIEWS=AUTO",
        "OVERVIEW_RESAMPLING=NEAREST",
    ]
    result = driver.CreateCopy(
        str(output_path), source, strict=True, options=options
    )
    if result is None:
        raise RuntimeError(
            f"Could not write quality-mask COG: {gdal.GetLastErrorMsg()}"
        )
    result = None
    source = None


def summarize_fmask(dataset, fmask_band, nodata, mask_band, width, height):
    total_pixels = width * height
    counts = {
        "total_pixels": total_pixels,
        "fill_pixels": 0,
        "valid_fmask_pixels": 0,
        "clear_observation_pixels": 0,
        "clear_land_pixels": 0,
        "clear_water_pixels": 0,
    }
    flag_counts = {name: 0 for name in FLAG_BITS}
    aerosol_counts = {name: 0 for name in AEROSOL_LEVELS}

    for x, y, block_width, block_height in raster_windows(width, height):
        values = fmask_band.ReadAsArray(x, y, block_width, block_height)
        if values is None:
            raise RuntimeError("Could not read an Fmask raster block.")
        (
            classes,
            valid,
            flags,
            aerosol,
            clear_observation,
            clear_land,
        ) = decode_fmask_block(values, nodata)
        if mask_band.WriteArray(classes, x, y) != gdal.CE_None:
            raise RuntimeError("Could not write a quality-mask raster block.")

        counts["valid_fmask_pixels"] += count_pixels(valid)
        counts["fill_pixels"] += count_pixels(~valid)
        counts["clear_observation_pixels"] += count_pixels(clear_observation)
        counts["clear_land_pixels"] += count_pixels(clear_land)
        counts["clear_water_pixels"] += count_pixels(classes == CLEAR_WATER)
        for name, flag_values in flags.items():
            flag_counts[name] += count_pixels(valid & flag_values)
        for level, name in enumerate(AEROSOL_LEVELS):
            aerosol_counts[name] += count_pixels(valid & (aerosol == level))

    valid_pixels = counts["valid_fmask_pixels"]
    summary = {
        "total_pixels": total_pixels,
        "fmask_nodata_value": int(nodata),
        "fill_pixels": counts["fill_pixels"],
        "fill_pct_of_total": percentage(counts["fill_pixels"], total_pixels),
        "valid_fmask_pixels": valid_pixels,
        "valid_fmask_pct_of_total": percentage(valid_pixels, total_pixels),
        "flag_percentage_denominator": "non-fill Fmask pixels; flags may overlap",
    }
    for name, count in flag_counts.items():
        summary[f"{name}_pixels"] = count
        summary[f"{name}_pct_of_valid_fmask"] = percentage(count, valid_pixels)
    for name, count in aerosol_counts.items():
        summary[f"aerosol_{name}_pixels"] = count
        summary[f"aerosol_{name}_pct_of_valid_fmask"] = percentage(
            count, valid_pixels
        )

    pixel_area_m2 = pixel_area_square_metres(dataset)
    summary.update(
        {
            "clear_observation_pixels": counts["clear_observation_pixels"],
            "clear_observation_pct_of_total": percentage(
                counts["clear_observation_pixels"], total_pixels
            ),
            "clear_land_pixels": counts["clear_land_pixels"],
            "clear_land_pct_of_total": percentage(
                counts["clear_land_pixels"], total_pixels
            ),
            "clear_land_area_km2": (
                counts["clear_land_pixels"] * pixel_area_m2 / 1_000_000
            ),
            "clear_water_pixels": counts["clear_water_pixels"],
            "clear_water_pct_of_total": percentage(
                counts["clear_water_pixels"], total_pixels
            ),
            "quality_policy": QUALITY_POLICY,
        }
    )
    return summary


def summarize_indices(index_files, mask_dataset, width, height, total_pixels):
    quality_band = mask_dataset.GetRasterBand(1)
    rows = []
    for index_name, path in index_files:
        dataset = open_raster(path)
        band = dataset.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        counts = {
            "source_valid_pixels": 0,
            "clear_observation_valid_pixels": 0,
            "clear_land_valid_pixels": 0,
            "valid_but_not_clear_land_pixels": 0,
        }

        for x, y, block_width, block_height in raster_windows(width, height):
            values = band.ReadAsArray(x, y, block_width, block_height)
            classes = quality_band.ReadAsArray(x, y, block_width, block_height)
            if values is None or classes is None:
                raise RuntimeError(f"Could not read a block for {path}")
            source_valid = (
                np.ones(values.shape, dtype=bool)
                if nodata is None
                else values != nodata
            )
            clear_observation = (classes == CLEAR_LAND) | (classes == CLEAR_WATER)
            clear_land = classes == CLEAR_LAND
            counts["source_valid_pixels"] += count_pixels(source_valid)
            counts["clear_observation_valid_pixels"] += count_pixels(
                source_valid & clear_observation
            )
            counts["clear_land_valid_pixels"] += count_pixels(
                source_valid & clear_land
            )
            counts["valid_but_not_clear_land_pixels"] += count_pixels(
                source_valid & ~clear_land
            )

        source_valid = counts["source_valid_pixels"]
        clear_observation = counts["clear_observation_valid_pixels"]
        clear_land = counts["clear_land_valid_pixels"]
        rows.append(
            {
                "index": index_name,
                "source_file": path.name,
                "total_pixels": total_pixels,
                "source_valid_pixels": source_valid,
                "source_valid_pct_of_total": percentage(
                    source_valid, total_pixels
                ),
                "clear_observation_valid_pixels": clear_observation,
                "clear_observation_pct_of_total": percentage(
                    clear_observation, total_pixels
                ),
                "clear_land_valid_pixels": clear_land,
                "clear_land_pct_of_total": percentage(
                    clear_land, total_pixels
                ),
                "clear_land_pct_of_source_valid": percentage(
                    clear_land, source_valid
                ),
                "valid_but_not_clear_land_pixels": counts[
                    "valid_but_not_clear_land_pixels"
                ],
            }
        )
        dataset = None
    return rows


def write_csv(path, row):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_rows_csv(path, rows):
    if not rows:
        raise ValueError("No vegetation-index rasters were found.")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze(fmask_path, vi_directory, output_directory):
    scene = scene_key(fmask_path)
    index_files = find_index_files(vi_directory, scene)
    if not index_files:
        raise FileNotFoundError(
            f"No supported HLS vegetation-index TIFFs for {scene} in "
            f"{vi_directory}"
        )

    fmask_dataset = open_raster(fmask_path)
    if fmask_dataset.RasterCount != 1:
        raise ValueError("Fmask input must contain exactly one raster band.")
    if fmask_dataset.GetSpatialRef() is None:
        raise ValueError("Fmask input has no CRS.")
    fmask_band = fmask_dataset.GetRasterBand(1)
    if fmask_band.DataType != gdal.GDT_Byte:
        raise ValueError("HLS Fmask must be an 8-bit raster.")
    nodata = fmask_band.GetNoDataValue()
    if nodata is None or not 0 <= int(nodata) <= 255:
        raise ValueError("Fmask must define a valid 8-bit NoData value.")
    nodata = int(nodata)
    bit_description = validate_fmask_definition(fmask_dataset)

    for _, index_path in index_files:
        index_dataset = open_raster(index_path)
        validate_alignment(fmask_dataset, index_dataset, index_path)
        if index_dataset.GetRasterBand(1).GetNoDataValue() is None:
            raise ValueError(f"Vegetation index has no NoData value: {index_path}")
        index_dataset = None

    outputs = (
        output_directory / "quality_mask_cog.tif",
        output_directory / "quality_summary.csv",
        output_directory / "index_quality.csv",
    )
    for path in outputs:
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing quality-analysis output: {path}"
            )
    output_directory.mkdir(parents=True, exist_ok=True)

    width = fmask_dataset.RasterXSize
    height = fmask_dataset.RasterYSize
    total_pixels = width * height
    mask_output = outputs[0]
    with tempfile.TemporaryDirectory(
        prefix="fmask_quality_", dir=str(output_directory)
    ) as temporary:
        temporary_mask_path = Path(temporary) / "quality_mask.tif"
        mask_dataset = create_mask_dataset(
            temporary_mask_path,
            fmask_dataset,
            fmask_path,
            bit_description,
        )
        summary = summarize_fmask(
            fmask_dataset,
            fmask_band,
            nodata,
            mask_dataset.GetRasterBand(1),
            width,
            height,
        )
        mask_dataset.FlushCache()
        mask_dataset = None

        write_cog(temporary_mask_path, mask_output)
        quality_mask = open_raster(mask_output)
        index_rows = summarize_indices(
            index_files, quality_mask, width, height, total_pixels
        )
        quality_mask = None

    fmask_dataset = None
    summary["scene"] = scene
    summary["fmask_file"] = fmask_path.name
    write_csv(outputs[1], summary)
    write_rows_csv(outputs[2], index_rows)
    print(f"Wrote quality mask: {mask_output}")
    print(f"Wrote Fmask summary: {outputs[1]}")
    print(f"Wrote per-index coverage: {outputs[2]}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze HLS Fmask quality and create an analysis mask."
    )
    parser.add_argument("fmask", type=Path, help="HLS Fmask GeoTIFF")
    parser.add_argument(
        "--vi-dir",
        type=Path,
        help="directory containing matching HLS vegetation-index TIFFs "
        "(default: Fmask directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory (default: Eval_output/HLS_Quality_<scene>)",
    )
    arguments = parser.parse_args()

    fmask_path = arguments.fmask.resolve()
    if not fmask_path.is_file():
        parser.error(f"Fmask file not found: {fmask_path}")
    vi_directory = (
        arguments.vi_dir.resolve()
        if arguments.vi_dir is not None
        else fmask_path.parent
    )
    if not vi_directory.is_dir():
        parser.error(f"Vegetation-index directory not found: {vi_directory}")

    try:
        scene = scene_key(fmask_path)
        output_directory = (
            arguments.output_dir.resolve()
            if arguments.output_dir is not None
            else Path("Eval_output").resolve() / f"HLS_Quality_{scene}"
        )
        gdal.UseExceptions()
        analyze(fmask_path, vi_directory, output_directory)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
