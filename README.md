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

- MSYS2 UCRT64 with OpenCV, libwebp, and `pkg-config`
- NVIDIA CUDA Toolkit with nvJPEG
- NVIDIA GPU and a compatible driver
- Visual Studio 2022 Build Tools C++ workload

The CUDA build uses the Visual Studio x64 compiler. From the repository
directory, open an x64 Native Tools Command Prompt and run:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
C:\msys64\usr\bin\bash.exe -c "export PATH=/usr/bin:/ucrt64/bin:$PATH; ./driver_code.sh Kodak_dataset Eval_output"
```

## Build and run

```sh
./driver_code.sh "Kodak_dataset" "Eval_output"
```

The script builds the CPU and GPU benchmark executables, then writes one CPU
and one GPU CSV per input PNG. CPU results include single-threaded and threaded lossless WebP plus CPU JPEG;
GPU results include nvJPEG. The JPEG implementations use quality 95 and 4:4:4
sampling; PSNR is plotted as well because the same nominal quality setting
does not guarantee identical decoded image quality. To compare the CPU and
GPU JPEG runs for one image:

```sh
python graph_results.py "Eval_output/1_cpu_results.csv" "Eval_output/1_gpu_results.csv"
```

To run either benchmark individually:

```sh
g++ -O2 final_eval.cpp -o final_eval.exe \
  $(pkg-config --cflags --libs opencv4 libwebp)
./final_eval.exe "Kodak_dataset/1.png" "cpu_results.csv"

nvcc -O2 --std=c++17 -o gpu_eval.exe gpu_eval.cu \
  -lnvjpeg -lwindowscodecs -lole32 -luuid
./gpu_eval.exe "Kodak_dataset/1.png" "gpu_results.csv"
```

If your OpenCV pkg-config package is named `opencv5`, use that name in the
CPU build command instead of `opencv4`.

To plot a benchmark CSV, run `python graph_results.py <csv_file>` (requires
pandas and matplotlib). For example:

```sh
python graph_results.py "Eval_output/1_gpu_results.csv"
```
