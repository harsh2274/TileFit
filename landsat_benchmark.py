"""Compare lossless codecs on band-sequential UInt16 multispectral scenes.

File names must end in _<bands>_<height>_<width>_<type>_<order>_<sign>.raw, as in
the UAB Landsat 8 set (https://doi.org/10.34810/data1514); the bands field may
carry a prefix such as "b1-7.7".
"""

import argparse
import csv
import ctypes
import re
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from downlink_benchmark import delivery_ms

NAME = re.compile(r"[._](\d+)_(\d+)_(\d+)_2_1_0\.raw$")
HERE = Path(__file__).resolve().parent
SIZES = ("ccsds121", "ccsds123_ref", "tile", "band")


class AecStream(ctypes.Structure):
    _fields_ = [
        ("next_in", ctypes.c_void_p), ("avail_in", ctypes.c_size_t),
        ("total_in", ctypes.c_size_t), ("next_out", ctypes.c_void_p),
        ("avail_out", ctypes.c_size_t), ("total_out", ctypes.c_size_t),
        ("bits_per_sample", ctypes.c_uint), ("block_size", ctypes.c_uint),
        ("rsi", ctypes.c_uint), ("flags", ctypes.c_uint),
        ("state", ctypes.c_void_p),
    ]


def ccsds121_size(library, band, block_size=16):
    """Encode one band with libaec (CCSDS 121), check it, and return its size."""
    def run(function, source, target):
        stream = AecStream(source.ctypes.data, source.nbytes, 0,
                           target.ctypes.data, target.nbytes, 0,
                           16, block_size, 128, 8, None)  # 8 = AEC_DATA_PREPROCESS
        if function(ctypes.byref(stream)) != 0:
            raise RuntimeError("libaec failed")
        return stream.total_out

    encoded = np.empty(band.nbytes * 2, np.uint8)
    size = run(library.aec_buffer_encode, band, encoded)
    decoded = np.empty_like(band)
    run(library.aec_buffer_decode, encoded[:size], decoded)
    if not np.array_equal(decoded, band):
        raise RuntimeError("CCSDS 121 did not reproduce the input pixels.")
    return size


def cpu_sizes(library, reference, path, shape):
    pixels = np.fromfile(path, "<u2").reshape(shape)
    bands, height, width = shape
    size_121 = sum(ccsds121_size(library, band) for band in pixels)
    result = subprocess.run(
        [str(reference), str(path), str(width), str(height), str(bands), "6"],
        check=True, capture_output=True, text=True)
    return {"ccsds121": size_121, "ccsds123_ref": int(result.stdout)}


def run_codec(executable, *arguments):
    result = subprocess.run([str(executable), *map(str, arguments)],
                            check=True, capture_output=True, text=True)
    return {line.split(",")[0]: line.split(",")[1:]
            for line in result.stdout.splitlines()}


def gpu_results(executable, path, shape, temporary):
    """Encode with both of our codecs and check every decoded pixel."""
    bands, height, width = shape
    pixels = np.fromfile(path, "<u2")
    encoded, decoded = temporary / "scene.tbc", temporary / "scene.raw"
    output = run_codec(executable, "encode-bands", path, encoded, width, height, bands)
    run_codec(executable, "decode", encoded, decoded)
    if not np.array_equal(np.fromfile(decoded, "<u2"), pixels):
        raise RuntimeError(f"Band codec did not reproduce {path}")
    results = {"band": encoded.stat().st_size, "band_gpu_ms": float(output["gpu"][-1])}

    # The single-raster codec takes Int16, so stack the bands into one tall
    # raster and shift by 32768, which preserves order. Heights here are
    # multiples of the tile size, so no tile spans two bands.
    if height % 64:
        raise ValueError("Scene height must be a multiple of 64.")
    shifted = temporary / "shifted.raw"
    (pixels ^ 0x8000).tofile(shifted)
    output = run_codec(executable, "encode", shifted, encoded, width,
                       height * bands, "none")
    run_codec(executable, "decode", encoded, decoded)
    if not np.array_equal(np.fromfile(decoded, "<u2") ^ 0x8000, pixels):
        raise RuntimeError(f"Tile codec did not reproduce {path}")
    results.update(tile=encoded.stat().st_size, tile_gpu_ms=float(output["gpu"][-1]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="new CSV path")
    parser.add_argument("--libaec", default="C:/msys64/ucrt64/bin/libaec-0.dll")
    parser.add_argument("--link-mbps", type=float, default=384)
    parser.add_argument("--workers", type=int, default=5,
                        help="scenes to size at once on the CPU")
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error(f"refusing to overwrite {arguments.output}")
    executable = HERE / "gpu_lossless_encode.exe"
    reference = HERE / "ccsds123_reference.exe"
    for tool in (executable, reference):
        if not tool.is_file():
            parser.error(f"{tool.name} is not built; see README.md")
    shapes = {}
    for path in arguments.inputs:
        match = NAME.search(path.name)
        if match is None:
            parser.error(f"cannot read the dimensions from {path.name}")
        shapes[path] = tuple(map(int, match.groups()))
    library = ctypes.CDLL(arguments.libaec)

    # Sizes are computed in parallel; GPU timing then has the machine to itself.
    with ThreadPoolExecutor(arguments.workers) as pool:
        sizes = list(pool.map(
            lambda path: cpu_sizes(library, reference, path, shapes[path]),
            arguments.inputs))
    rows = []
    with tempfile.TemporaryDirectory(prefix="landsat_") as temporary:
        for path, size in zip(arguments.inputs, sizes):
            size.update(gpu_results(executable, path, shapes[path], Path(temporary)))
            samples = int(np.prod(shapes[path]))
            row = {"scene": path.name.split("_01_T")[0], "raw_bytes": samples * 2}
            for codec in SIZES:
                row[f"{codec}_bytes"] = size[codec]
                row[f"{codec}_bits_per_sample"] = round(size[codec] * 8 / samples, 4)
            for codec in ("tile", "band"):
                row[f"{codec}_gpu_ms"] = round(size[f"{codec}_gpu_ms"], 2)
                row[f"{codec}_streaming_ms"] = round(delivery_ms(
                    size[f"{codec}_gpu_ms"], size[codec], arguments.link_mbps)[0], 1)
            rows.append(row)
            print(f"{row['scene']}  " + "  ".join(
                f"{codec} {row[f'{codec}_bits_per_sample']:.3f}" for codec in SIZES),
                flush=True)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw = sum(row["raw_bytes"] for row in rows)
    print(f"\n{'codec':14}{'bits/sample':>12}{'ratio':>8}{'MB/scene':>10}")
    for codec in SIZES:
        total = sum(row[f"{codec}_bytes"] for row in rows)
        print(f"{codec:14}{16 * total / raw:12.3f}{raw / total:8.3f}"
              f"{total / len(rows) / 1e6:10.1f}")
    wins = sum(row["band_bytes"] < row["ccsds123_ref_bytes"] for row in rows)
    print(f"\nband smaller than ccsds123_ref on {wins} of {len(rows)} scenes")
    for codec in ("tile", "band"):
        times = [row[f"{codec}_gpu_ms"] for row in rows]
        print(f"{codec} GPU encode: median {statistics.median(times):.0f} ms per scene")


if __name__ == "__main__":
    main()
