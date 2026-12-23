# Satellite image compression benchmark

This benchmark measures lossless WebP on the CPU and compares CPU JPEG with
NVIDIA nvJPEG on the GPU using the same nominal JPEG quality (95) and 4:4:4
chroma sampling. It reports both JPEG results separately from lossless WebP,
including PSNR and exact-match status so lossy image differences are visible
alongside size and timing. CPU JPEG uses OpenCV's JPEG encoder; GPU JPEG uses
nvJPEG, so codec implementation and hardware differ even though the format
settings are matched.

The benchmarks support 8-bit, three-channel images. WebP output is suitable
for RGB previews or delivery tiles, but neither JPEG nor WebP should replace
georeferenced or multispectral source data when bands, metadata, or
radiometric precision must be retained. Keep original satellite data for
analysis.

## Requirements

- MSYS2 UCRT64 with GCC, OpenCV, libwebp, GDAL, Python, and `pkg-config`
- NVIDIA CUDA Toolkit with nvJPEG
- NVIDIA GPU and a compatible driver
- Visual Studio 2022 Build Tools with the Desktop development with C++ workload
- Python packages for GDAL, NumPy, pandas, and matplotlib

Install the MSYS2 packages once from an **MSYS2 UCRT64** terminal:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-opencv mingw-w64-ucrt-x86_64-libwebp mingw-w64-ucrt-x86_64-pkgconf mingw-w64-ucrt-x86_64-gdal mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-python-gdal mingw-w64-ucrt-x86_64-python-numpy mingw-w64-ucrt-x86_64-python-pandas mingw-w64-ucrt-x86_64-python-matplotlib
```

Use **MSYS2 UCRT64** for CPU, GDAL, Python, and plotting commands. Use
**x64 Native Tools Command Prompt for VS 2022** for CUDA builds and for
launching the combined CPU/GPU script. A regular PowerShell or UCRT64 terminal
does not load the Visual Studio compiler environment required by `nvcc` to
find `cl.exe`.

Run the GeoTIFF benchmark before the map viewer. Run Fmask quality analysis
before the scientific GPU benchmark, which consumes its quality-mask COG.

## Build and run the RGB benchmarks

From the repository directory, open **x64 Native Tools Command Prompt for VS
2022** (not PowerShell), then launch the Bash driver:

```bat
cd /d E:\Parallel-WebP-main
C:\msys64\usr\bin\bash.exe -c "export PATH=/usr/bin:/ucrt64/bin:$PATH; ./driver_code.sh Kodak_dataset Eval_output/RGB_Benchmark_Run1"
```

The driver builds `cpu_eval.exe` from `cpu_eval.cpp` and `gpu_eval.exe` from
`gpu_eval.cu`, then writes one CPU and one GPU CSV per PNG. The CPU benchmark
includes single-threaded and threaded lossless WebP plus CPU JPEG; the GPU
benchmark measures nvJPEG. Both JPEG implementations use quality 95 and 4:4:4
sampling. Use a new output directory for each run to preserve earlier results.

For a single image, build and run the CPU benchmark in **MSYS2 UCRT64**:

```bash
cd /e/Parallel-WebP-main
if pkg-config --exists opencv4; then opencv_pkg=opencv4; elif pkg-config --exists opencv5; then opencv_pkg=opencv5; else echo "OpenCV pkg-config package not found" >&2; exit 1; fi
g++ -O2 cpu_eval.cpp -o cpu_eval.exe $(pkg-config --cflags --libs "$opencv_pkg" libwebp) && ./cpu_eval.exe "Kodak_dataset/1.png" "cpu_results.csv"
```

For a single GPU image, build and run in **x64 Native Tools Command Prompt for
VS 2022**. Keep the compile command on one line:

```bat
cd /d E:\Parallel-WebP-main
nvcc -O2 --std=c++17 -o gpu_eval.exe gpu_eval.cu -lnvjpeg -lwindowscodecs -lole32 -luuid && gpu_eval.exe "Kodak_dataset\1.png" "gpu_results.csv"
```

To compare results for one image, run from **MSYS2 UCRT64** (pandas and
matplotlib are required):

```bash
python graph_results.py "Eval_output/RGB_Benchmark_Run1/1_cpu_results.csv" "Eval_output/RGB_Benchmark_Run1/1_gpu_results.csv"
```

To plot any supported benchmark CSV, pass its path to `graph_results.py`:

```sh
python graph_results.py "Eval_output/RGB_Benchmark_Run1/1_gpu_results.csv"
```

## Geospatial-safe HLS GeoTIFF benchmark

HLS vegetation-index TIFFs are single-band, signed 16-bit rasters with
georeferencing, scale, and NoData metadata. Do not pass them through the RGB
WebP/JPEG benchmarks: those benchmarks convert data to 8-bit color and are
intended for previews.

The GDAL-based `geotiff_eval` benchmark creates lossless COGs using DEFLATE,
ZSTD, and LZW. If the source has no overviews, it generates internal overviews
using average resampling for continuous vegetation indices and nearest-neighbor
for categorical Fmask data. The benchmark checks that full-resolution pixel
samples, CRS, geotransform, band type, scale, offset, NoData, metadata, and any
existing overviews are preserved. It also records output overview counts and
resampling in `geotiff_benchmark.csv`. Because newly generated overviews add
data, outputs can be larger than an overview-free input; use the same overview
policy when making storage comparisons.

From **MSYS2 UCRT64**, build and run the benchmark. Use a fresh output
directory because the program refuses to overwrite an existing
`geotiff_benchmark.csv`.

```sh
cd /e/Parallel-WebP-main
pacman -S --needed mingw-w64-ucrt-x86_64-gdal
export GDAL_DATA=/ucrt64/share/gdal
g++ -O2 -std=c++17 geotiff_eval.cpp -o geotiff_eval.exe $(pkg-config --cflags --libs gdal) && ./geotiff_eval.exe "Eval_output/HLS_COG_Benchmark_Run1" "Sattelite Data"/*.tif && python graph_results.py "Eval_output/HLS_COG_Benchmark_Run1/geotiff_benchmark.csv"
```

This is a CPU lossless-TIFF codec comparison; the nvJPEG benchmark above is
for 8-bit RGB previews and does not support these 16-bit scientific rasters.

### Local vegetation-index map viewer

The viewer generates XYZ PNG tiles from the ZSTD COGs for the continuous HLS
indices. It deliberately excludes Fmask because its categorical bit fields
need decoding before they can be mapped correctly. The viewer is for visual
exploration; the COGs remain the scientific data products.

With GDAL and its Python bindings installed in MSYS2 UCRT64, run these
commands from **PowerShell**. This uses the new COGs from the preceding
benchmark and creates a new viewer directory:

```powershell
Set-Location E:\Parallel-WebP-main
$env:PATH = "C:\msys64\ucrt64\bin;C:\msys64\usr\bin;$env:PATH"
$env:GDAL_DATA = "C:\msys64\ucrt64\share\gdal"
C:\msys64\ucrt64\bin\python.exe create_map_viewer.py Eval_output\HLS_COG_Benchmark_Run1
Set-Location Eval_output\HLS_COG_Benchmark_Run1\map_viewer
C:\msys64\ucrt64\bin\python.exe -m http.server 8000
```

Open `http://localhost:8000` in a browser. Leaflet and the OpenStreetMap
basemap are loaded online; the generated raster tiles are local. The viewer
refuses to overwrite an existing output directory.

### HLS Fmask quality analysis

`fmask_quality.py` decodes the Fmask bit assignments recorded in the input
TIFF metadata and refuses to proceed if the layout is missing or unsupported.
It checks that matching vegetation-index TIFFs have the same dimensions,
geotransform, and CRS before comparing them.

The conservative clear-observation policy excludes cirrus, cloud, cloud
adjacency, cloud shadow, snow/ice, and high aerosol. Clear-land pixels also
exclude water; clear-water pixels are reported separately. The HLS guidance
notes that cloud-adjacent pixels are dilated around cloud/shadow areas and that
high-aerosol observations are not recommended for use. Per-flag percentages use
non-fill Fmask pixels as their denominator; flags can overlap, so their
percentages are not additive.

Run it from **PowerShell** using the MSYS2 UCRT64 Python environment. GDAL
Python bindings and NumPy are required. The output directory must be new:

```powershell
Set-Location E:\Parallel-WebP-main
$env:PATH = "C:\msys64\ucrt64\bin;C:\msys64\usr\bin;$env:PATH"
$env:GDAL_DATA = "C:\msys64\ucrt64\share\gdal"
C:\msys64\ucrt64\bin\python.exe fmask_quality.py "Sattelite Data\HLS.L30.T55GEN.2026353T234643.v2.0.Fmask.tif" --vi-dir "Sattelite Data" --output-dir "Eval_output\HLS_Fmask_Quality_Run1"
```

The outputs are `quality_summary.csv` (scene-wide QA flags and aerosol
levels), `index_quality.csv` (per-index valid coverage before and after the
quality mask), and `quality_mask_cog.tif`. Mask codes are 0 for excluded
observations, 1 for clear land, 2 for clear water, and 255 for Fmask fill
(NoData). The mask is a georeferenced COG with nearest-neighbor overviews and a
palette for GIS inspection. Choose a new output directory for each run.

The bit descriptions are checked against the input product metadata and follow
the [NASA HLS algorithms quality-assessment guidance](https://hls.gsfc.nasa.gov/algorithms/).
From the repository root in **MSYS2 UCRT64**, run the focused decoder tests:

```bash
python -m unittest discover -s tests -p test_fmask_quality.py
```

### GPU benchmark for scientific COG processing

`gpu_quality_mask.cu` applies the same clear-land operation as the NumPy CPU
baseline: preserve an Int16 vegetation-index value only where the quality-mask
class is 1; write the source NoData value everywhere else.
`scientific_gpu_benchmark.py` compares the CPU and CUDA results, checks exact
pixel equality, and writes ZSTD COGs with the original CRS, geotransform,
NoData, scale, and offset.

The CUDA timing includes host-to-device transfer, kernel execution, and
device-to-host transfer. The separately reported executable wall time also
includes process startup, raw-array staging, warm-up, and file I/O. GDAL still
performs COG compression on the CPU; this benchmark measures GPU acceleration
of the scientific masking step, not GPU COG compression. Compare the stage
timings and wall time separately, since transfer/startup overhead can outweigh
a faster kernel.

Build `gpu_quality_mask.exe` from **x64 Native Tools Command Prompt for VS
2022** with the CUDA Toolkit available on `PATH`. Replace `sm_86` with the
compute capability for your GPU:

```bat
nvcc -O2 --std=c++17 -arch=sm_86 gpu_quality_mask.cu -o gpu_quality_mask.exe
```

Then run the benchmark from **PowerShell** using the MSYS2 GDAL Python
environment. The quality-mask COG must have been produced by the Fmask step;
choose a new output directory:

```powershell
Set-Location E:\Parallel-WebP-main
$env:PATH = "C:\msys64\ucrt64\bin;C:\msys64\usr\bin;$env:PATH"
$env:GDAL_DATA = "C:\msys64\ucrt64\share\gdal"
C:\msys64\ucrt64\bin\python.exe scientific_gpu_benchmark.py "Eval_output\HLS_Fmask_Quality_Run1\quality_mask_cog.tif" --vi-dir "Sattelite Data" --output-dir "Eval_output\HLS_GPU_Mask_Benchmark_Run1"
```

The output directory contains `scientific_gpu_benchmark.csv` and one
`*_clearland_zstd_cog.tif` per vegetation index. Use a new output directory
for each run. Plot the timing CSV with
`python graph_results.py "Eval_output/HLS_GPU_Mask_Benchmark_Run1/scientific_gpu_benchmark.csv"`.
Validate the COGs with
`gdal driver cog validate <output_file.tif>`. The quality mask excludes water
from these clear-land outputs; use clear-observation rather than clear-land
pixels for analyses where water should be retained.

### GPU lossless encoding for faster downlink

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
the MSYS2 environment described above:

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
