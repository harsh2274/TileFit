"""Compare lossless encoders by how fast a satellite could deliver each raster.

Delivery combines encoding speed and compressed size:
  streaming   max(encode, transmit)  sustained time per raster when the encoder
                                     and the radio work at the same time
  sequential  encode + transmit      latency of one raster on its own
"""

import argparse
import csv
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

BLOCK = 256
DENSE_BLOCKS = 16  # Most-valid blocks used for the dense mosaic.
DENSE_REPEAT = 14  # The mosaic is DENSE_REPEAT x DENSE_REPEAT blocks.
GDAL_CODECS = {
    "gdal_lzw": ["COMPRESS=LZW"],
    "gdal_zstd1": ["COMPRESS=ZSTD", "ZSTD_LEVEL=1"],
    "gdal_zstd9": ["COMPRESS=ZSTD", "ZSTD_LEVEL=9"],
}


def transmit_ms(size_bytes, link_mbps):
    return size_bytes * 8 / (link_mbps * 1000.0)


def delivery_ms(encode, size_bytes, link_mbps):
    """Return (streaming, sequential) delivery times in milliseconds."""
    transmit = transmit_ms(size_bytes, link_mbps)
    return max(encode, transmit), encode + transmit


def dense_mosaic(pixels, nodata):
    """Tile the most-valid blocks into a raster with little fill.

    Every codec here compresses blocks of at most BLOCK pixels independently,
    so repeating whole blocks does not make any of them look better.
    """
    rows, columns = pixels.shape[0] // BLOCK, pixels.shape[1] // BLOCK
    blocks = (
        pixels[: rows * BLOCK, : columns * BLOCK]
        .reshape(rows, BLOCK, columns, BLOCK)
        .swapaxes(1, 2)
        .reshape(-1, BLOCK, BLOCK)
    )
    valid = np.count_nonzero(blocks != nodata, axis=(1, 2))
    best = blocks[np.argsort(-valid, kind="stable")[:DENSE_BLOCKS]]
    grid = np.resize(np.arange(len(best)), (DENSE_REPEAT, DENSE_REPEAT))
    side = DENSE_REPEAT * BLOCK
    return best[grid].swapaxes(1, 2).reshape(side, side)


def run_gdal(pixels, nodata, codec_options, runs):
    height, width = pixels.shape
    source = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Int16)
    source.GetRasterBand(1).SetNoDataValue(nodata)
    source.GetRasterBand(1).WriteArray(pixels)
    options = codec_options + [
        "PREDICTOR=2",
        "TILED=YES",
        f"BLOCKXSIZE={BLOCK}",
        f"BLOCKYSIZE={BLOCK}",
        "NUM_THREADS=ALL_CPUS",
    ]
    driver = gdal.GetDriverByName("GTiff")
    path = "/vsimem/downlink_benchmark.tif"
    times = []
    for run in range(runs + 1):
        start = time.perf_counter()
        output = driver.CreateCopy(path, source, options=options)
        output = None  # Closing flushes the remaining blocks.
        if run:  # The first run is a warm-up.
            times.append((time.perf_counter() - start) * 1000.0)
    size = gdal.VSIStatL(path).size
    decoded = gdal.Open(path).ReadAsArray()
    gdal.Unlink(path)
    if not np.array_equal(decoded, pixels):
        raise RuntimeError("GDAL baseline did not reproduce the input pixels.")
    return statistics.median(times), size


def run_tile_codec(executable, pixels, nodata, tile, runs):
    height, width = pixels.shape
    with tempfile.TemporaryDirectory(prefix="downlink_") as temporary:
        raw, encoded, decoded = (
            Path(temporary) / name for name in ("in.raw", "out.tsc", "back.raw")
        )
        pixels.astype("<i2").tofile(raw)
        # bench also fails if the GPU and CPU files are not byte-identical.
        bench = subprocess.run(
            [str(executable), "bench", str(raw), str(encoded), str(width),
             str(height), str(nodata), str(tile), str(runs)],
            check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [str(executable), "decode", str(encoded), str(decoded)],
            check=True, capture_output=True, text=True,
        )
        if not np.array_equal(np.fromfile(decoded, "<i2"), pixels.ravel()):
            raise RuntimeError("Tile codec did not reproduce the input pixels.")
        size = encoded.stat().st_size

    gpu, cpu, device, threads = [], {}, "", 1
    for line in bench.stdout.splitlines():
        fields = line.split(",")
        if fields[0] == "device":
            device = fields[1]
        elif fields[0] == "cpu_threads":
            threads = int(fields[1])
        elif fields[0] == "gpu":
            gpu.append(float(fields[-1]))
        elif fields[0] == "cpu":
            cpu.setdefault(int(fields[1]), []).append(float(fields[2]))
    return {
        "tile_gpu": (statistics.median(gpu), size),
        "tile_cpu": (statistics.median(cpu[threads]), size),
    }, device


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", type=Path, nargs="+", help="Int16 GeoTIFFs")
    parser.add_argument("--output", type=Path, required=True, help="new CSV path")
    parser.add_argument("--link-mbps", type=float, nargs="+",
                        default=[100, 384, 800, 1600])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument(
        "--gpu-exe", type=Path,
        default=Path(__file__).resolve().with_name("gpu_lossless_encode.exe"),
    )
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error(f"refusing to overwrite {arguments.output}")
    if not arguments.gpu_exe.is_file():
        parser.error(f"{arguments.gpu_exe} not found; run build_gpu_encoder.bat")
    if arguments.runs < 1 or min(arguments.link_mbps) <= 0:
        parser.error("runs and link rates must be positive")

    gdal.UseExceptions()
    rows = []
    for path in arguments.inputs:
        dataset = gdal.Open(str(path))
        band = dataset.GetRasterBand(1)
        if (dataset.RasterCount != 1 or band.DataType != gdal.GDT_Int16
                or band.GetNoDataValue() is None):
            parser.error(f"{path} is not a single-band Int16 raster with NoData")
        nodata = int(band.GetNoDataValue())
        scene = band.ReadAsArray()
        for content, pixels in (("scene", scene),
                                ("dense", dense_mosaic(scene, nodata))):
            results = {"uncompressed": (0.0, pixels.nbytes)}
            for name, options in GDAL_CODECS.items():
                results[name] = run_gdal(pixels, nodata, options, arguments.runs)
            tile_results, device = run_tile_codec(
                arguments.gpu_exe, pixels, nodata, arguments.tile, arguments.runs)
            results.update(tile_results)
            for codec, (encode, size) in results.items():
                row = {
                    "input_file": path.name,
                    "content": content,
                    "valid_pct": round(100.0 * np.mean(pixels != nodata), 2),
                    "gpu_device": device if codec == "tile_gpu" else "",
                    "codec": codec,
                    "raw_bytes": pixels.nbytes,
                    "encoded_bytes": size,
                    "compression_ratio": round(pixels.nbytes / size, 3),
                    "encode_ms": round(encode, 3),
                }
                for rate in arguments.link_mbps:
                    streaming, sequential = delivery_ms(encode, size, rate)
                    row[f"streaming_ms_{rate:g}mbps"] = round(streaming, 3)
                    row[f"sequential_ms_{rate:g}mbps"] = round(sequential, 3)
                rows.append(row)
        print(f"Verified {path.name}", flush=True)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for content in ("scene", "dense"):
        print(f"\nMean per raster, {content}; streaming / sequential ms")
        print(f"{'codec':13}{'MB':>7}{'ratio':>7}{'encode':>9}" + "".join(
            f"{f'{rate:g} Mbps':>17}" for rate in arguments.link_mbps))
        for codec in dict.fromkeys(row["codec"] for row in rows):
            chosen = [r for r in rows
                      if r["codec"] == codec and r["content"] == content]

            def mean(key):
                return statistics.mean(row[key] for row in chosen)

            ratio = mean("raw_bytes") / mean("encoded_bytes")
            print(f"{codec:13}{mean('encoded_bytes') / 1e6:7.2f}{ratio:7.2f}"
                  f"{mean('encode_ms'):9.1f}" + "".join(
                      f"{mean(f'streaming_ms_{rate:g}mbps'):9.1f} /"
                      f"{mean(f'sequential_ms_{rate:g}mbps'):6.1f}"
                      for rate in arguments.link_mbps))
    print(f"\nWrote {arguments.output}")


if __name__ == "__main__":
    main()
