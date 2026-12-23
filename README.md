# GPU lossless compression for satellite downlink

Compresses 16-bit satellite rasters losslessly on the GPU so that they reach
the ground sooner. Earlier work (WebP/JPEG benchmarks, Fmask masking, the map
viewer and the HLS sample data) is on the `development-v2` branch.

| File | Purpose |
|---|---|
| `tile_codec.h` | Single-raster Int16 codec with missing-pixel support |
| `band_codec.h` | Multi-band UInt16 codec with prediction between bands |
| `*_codec_host.h` | File layouts and CPU encoding/decoding |
| `gpu_lossless_encode.cu` | GPU encoder and decoder program |
| `downlink_benchmark.py` | Delivery-time comparison with GDAL codecs |
| `landsat_benchmark.py` | Comparison with CCSDS 121 and 123 on Landsat scenes |
| `ccsds123_reference.cpp` | Size that CCSDS 123 would produce, for comparison |
| `tests/` | Codec and benchmark tests |

## Requirements

- NVIDIA GPU, CUDA Toolkit, and Visual Studio 2022 Build Tools with C++
- MSYS2 UCRT64 with GCC, GDAL, Python, NumPy, and the GDAL Python bindings:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-gdal mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-python-gdal mingw-w64-ucrt-x86_64-python-numpy
```

Before running Python from **PowerShell**, set up the environment:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;C:\msys64\usr\bin;$env:PATH"
$env:GDAL_DATA = "C:\msys64\ucrt64\share\gdal"
```

To get the HLS sample data without switching branches (git ignores it here):

```bash
git restore --source development-v2 -- "Sattelite Data"
```

## GPU lossless encoding for faster downlink

`gpu_lossless_encode.cu` compresses Int16 rasters losslessly on the GPU, and
decodes them on the CPU as a ground station would. The raster is split into
independent tiles (64x64 by default). Each tile codes its missing-pixel map,
predicts every valid pixel from its neighbours, and Rice codes the differences.
`tile_codec.h` holds the format and is compiled for both CPU and GPU, whose
output must be byte-identical. It is a custom format, not CCSDS-compliant.

Each tile has a checksum. A damaged payload loses only its own tile, which is
filled with NoData and reported (exit code 3). The header and tile index are a
single point of failure and need link-layer error correction. The file stores
pixels, dimensions and NoData, but not the CRS or other GeoTIFF metadata.

Build from any Windows terminal, then run the benchmark from **PowerShell** with
the environment above:

```powershell
.\build_gpu_encoder.bat
C:\msys64\ucrt64\bin\python.exe downlink_benchmark.py (Get-ChildItem "Sattelite Data\HLS-VI*.tif").FullName --output Eval_output\HLS_Downlink_Run1\downlink_benchmark.csv
```

The benchmark compares the codec with multithreaded GDAL LZW and ZSTD GeoTIFFs
and verifies every output. For each link rate it reports `streaming` time (the
slower of encoding and transmission) and `sequential` time (their sum). GPU times
include transfers from and to pinned host memory, but not process startup or
file I/O. `scene` rows are the real raster, which is mostly fill; `dense` rows
repeat its most-valid blocks to approximate a scene with little fill.

## Multi-band encoding

`band_codec.h` compresses co-registered UInt16 bands. For every 64x64 tile of
every band, the encoder fits up to 12 linear prediction weights by least squares
and stores them. The inputs are neighbours in the same band, the previous band
(including pixels to the right and below) and the band before that. All tiles of
all bands encode in parallel, and decoding a tile never needs another tile.
Damage to one band of a tile also loses the later bands of that tile. Fill is not
treated specially, except that all-zero tiles take no payload.

Test data: [Landsat 8 OLI scenes](https://doi.org/10.34810/data1514) (CC0), 21
Level-1 scenes of 7 bands, extracted to `Landsat_Data/`. Mean over all scenes:

| Codec | Bits/sample | Ratio |
|---|---|---|
| CCSDS 121 (libaec, block size 16) | 9.38 | 1.71 |
| `tile_codec.h`, each band alone | 8.72 | 1.83 |
| CCSDS 123 (`ccsds123_reference.cpp`, 6 previous bands) | 7.58 | 2.11 |
| **`band_codec.h`** | **7.48** | **2.14** |

The CCSDS 123 (Issue 1) figure comes from our own size calculation. It was checked
against [Emporda](https://github.com/gici-uab/emporda), an independent
implementation: with equal settings, sizes match exactly apart from the 19-byte
header on crops of six scenes. Seven alternative settings tried with Emporda were
at most 0.02% smaller. The hybrid coder added in Issue 2 was not tested. These
scenes are calibrated and
terrain-corrected, so results on raw sensor data may differ.

From **MSYS2 UCRT64**, with `libaec` installed:

```bash
g++ -O3 -std=c++17 ccsds123_reference.cpp -o ccsds123_reference.exe
python landsat_benchmark.py Landsat_Data/*/*.raw --output Eval_output/Landsat_Run1/landsat_benchmark.csv
```

## Tests

From **MSYS2 UCRT64**:

```bash
g++ -O2 -std=c++17 tests/test_tile_codec.cpp -o test_tile_codec.exe && ./test_tile_codec.exe
g++ -O2 -std=c++17 tests/test_band_codec.cpp -o test_band_codec.exe && ./test_band_codec.exe
python -m unittest discover -s tests
```
