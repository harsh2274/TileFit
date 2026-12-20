<<<<<<< HEAD
# Satellite image WebP benchmark

This benchmark compares whole-image lossless WebP encoding with WebP's CPU
encoder threading disabled and enabled. OpenCV loads images as BGR, and the
WebP BGR import/decode APIs are used so the measured round trip preserves the
input pixel values. Each mode gets a warm-up and five measured runs.

## Build and run

From an MSYS2 UCRT64 terminal with OpenCV and libwebp installed:

```sh
g++ -O2 final_eval.cpp -o final_eval.exe $(pkg-config --cflags --libs opencv5 libwebp)
./final_eval.exe "Kodak_dataset/1.png" "results.csv"
```

If your OpenCV pkg-config package is named `opencv4`, use that name instead of
`opencv5`.

The CSV reports encode/decode time and throughput, WebP size, compression ratio,
percentage saved versus both the decoded uncompressed pixels and the actual
input file, and whether the lossless decode exactly matches the source.
`raw_pixel_bytes` is the in-memory pixel size; `source_file_bytes` is the
original image file size. Compare `source_space_saved_pct` to evaluate storage
savings over the format currently in use.

To plot the CSV produced above, run `python graph_results.py results.csv`
(requires pandas and matplotlib). You can pass another CSV path, for example
`python graph_results.py "Eval_output\image_results.csv"`. Without an argument,
the script looks for `results.csv` in the current directory. Older CSVs with
the previous `Run,Threads,Time (ms),Speedup` columns must be regenerated with
the updated benchmark before plotting.

`threaded` enables WebP's CPU encoder threading; it does not use a GPU. This
benchmark is limited to 8-bit, three-channel images. WebP output is suitable
for RGB previews or delivery tiles, but should not replace georeferenced or
multispectral source data when bands, metadata, or radiometric precision must
be retained. Keep original satellite data for analysis.
=======
```g++ eval_parallel_webp_6.cpp -o eval_parallel_webp_6 `pkg-config --cflags --libs opencv5` -lwebp```
>>>>>>> 2115b59d103f42315d3c7a8d09b6e65b88d03b68
