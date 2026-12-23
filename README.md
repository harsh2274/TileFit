# GPU lossless compression for satellite downlink

Compresses 16-bit satellite rasters losslessly on the GPU so that they reach
the ground sooner. Earlier work (WebP/JPEG benchmarks, Fmask masking, the map
viewer and the HLS sample data) is on the `development-v2` branch.

| File | Purpose |
|---|---|
| `tile_codec.h` | Compression method, shared by CPU and GPU |
| `tile_codec_host.h` | File layout and CPU encoding/decoding |
| `gpu_lossless_encode.cu` | GPU encoder and decoder program |
| `downlink_benchmark.py` | Delivery-time comparison with GDAL codecs |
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

Codec tests, from **MSYS2 UCRT64**:

```bash
g++ -O2 -std=c++17 tests/test_tile_codec.cpp -o test_tile_codec.exe && ./test_tile_codec.exe
python -m unittest discover -s tests
```
