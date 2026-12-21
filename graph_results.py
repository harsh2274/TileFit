import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
    description="Plot image compression benchmark results."
)
parser.add_argument(
    "csv_file",
    nargs="*",
    default=["results.csv"],
    help="one or more benchmark CSVs (default: results.csv)",
)
args = parser.parse_args()
csv_paths = [Path(path) for path in args.csv_file]
image_columns = {
    "mode",
    "format",
    "encode_ms",
    "decode_ms",
    "raw_space_saved_pct",
    "source_space_saved_pct",
    "psnr_db",
}
geotiff_columns = {
    "codec",
    "format",
    "encode_ms",
    "verify_ms",
    "source_space_saved_pct",
    "metadata_match",
    "exact_pixels",
}
benchmark_frames = []
benchmark_types = set()
for csv_path in csv_paths:
    if not csv_path.is_file():
        parser.error(
            f"CSV file not found: {csv_path}. Run the benchmark first or pass "
            "the path to an existing benchmark CSV."
        )
    frame = pd.read_csv(csv_path)
    if geotiff_columns.issubset(frame.columns):
        benchmark_types.add("geotiff")
    elif image_columns.issubset(frame.columns):
        benchmark_types.add("image")
    else:
        missing_image_columns = image_columns.difference(frame.columns)
        missing_geotiff_columns = geotiff_columns.difference(frame.columns)
        parser.error(
            f"{csv_path} is not a supported benchmark CSV. Missing image "
            "columns: "
            + ", ".join(sorted(missing_image_columns))
            + "; missing GeoTIFF columns: "
            + ", ".join(sorted(missing_geotiff_columns))
        )
    benchmark_frames.append(frame)

if len(benchmark_types) != 1:
    parser.error("Do not mix RGB codec and geospatial TIFF benchmark CSVs.")

results = pd.concat(benchmark_frames, ignore_index=True)
if "geotiff" in benchmark_types:
    average_results = results.groupby("codec")[
        ["encode_ms", "verify_ms", "source_space_saved_pct"]
    ].mean()
    fig, (time_axis, space_axis) = plt.subplots(1, 2, figsize=(10, 4))
    average_results[["encode_ms", "verify_ms"]].plot(
        kind="bar", ax=time_axis, color=["tab:blue", "tab:orange"]
    )
    time_axis.set_xlabel("Lossless COG compression")
    time_axis.set_ylabel("Average time (ms)")
    time_axis.set_title("COG encode and exact validation")
    time_axis.tick_params(axis="x", rotation=0)

    average_results["source_space_saved_pct"].plot(
        kind="bar", ax=space_axis, color="tab:green"
    )
    space_axis.set_xlabel("Lossless COG compression")
    space_axis.set_ylabel("Space saved vs source (%)")
    space_axis.set_title("Source file size change")
    space_axis.tick_params(axis="x", rotation=0)
else:
    average_results = results.groupby("mode")[
        [
            "encode_ms",
            "decode_ms",
            "raw_space_saved_pct",
            "source_space_saved_pct",
        ]
    ].mean()
    jpeg_results = results[results["format"] == "jpeg"].copy()
    jpeg_results["psnr_db"] = pd.to_numeric(
        jpeg_results["psnr_db"], errors="coerce"
    )
    quality_results = jpeg_results.groupby("mode")["psnr_db"].mean()

    fig, (time_axis, space_axis, quality_axis) = plt.subplots(
        1, 3, figsize=(14, 4)
    )

    average_results[["encode_ms", "decode_ms"]].plot(
        kind="bar", ax=time_axis, color=["tab:blue", "tab:orange"]
    )
    time_axis.set_xlabel("Codec mode")
    time_axis.set_ylabel("Average time (ms)")
    time_axis.set_title("Image codec timing")
    time_axis.tick_params(axis="x", rotation=0)

    average_results[["raw_space_saved_pct", "source_space_saved_pct"]].plot(
        kind="bar", ax=space_axis, color=["tab:green", "tab:red"]
    )
    space_axis.set_xlabel("Codec mode")
    space_axis.set_ylabel("Space saved (%)")
    space_axis.set_title("Space saved: raw pixels vs source file")
    space_axis.tick_params(axis="x", rotation=0)

    quality_results.plot(kind="bar", ax=quality_axis, color="tab:purple")
    quality_axis.set_xlabel("JPEG implementation")
    quality_axis.set_ylabel("PSNR (dB)")
    quality_axis.set_title("JPEG quality at matched settings")
    quality_axis.tick_params(axis="x", rotation=0)

fig.tight_layout()
plt.show()
