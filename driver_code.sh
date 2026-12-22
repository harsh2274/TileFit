#!/bin/bash

set -e

# Check if the correct number of arguments are provided
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <input_dataset_directory> <output_results_directory>" >&2
    exit 1
fi

# Compile the C++ code with optimizations for representative benchmark results
opencv_pkg=opencv4
if ! pkg-config --exists "$opencv_pkg"; then
    opencv_pkg=opencv5
fi
if ! pkg-config --exists "$opencv_pkg"; then
    echo "OpenCV pkg-config package (opencv4 or opencv5) is required." >&2
    exit 1
fi
g++ -O2 -o cpu_eval.exe cpu_eval.cpp $(pkg-config --cflags --libs "$opencv_pkg" libwebp)
nvcc -O2 --std=c++17 -o gpu_eval.exe gpu_eval.cu -lnvjpeg -lwindowscodecs -lole32 -luuid

# Create the output directory if it doesn't exist
mkdir -p "$2"

# Iterate over all images in the input dataset directory
for image_file in "$1"/*.png; do
    echo "Processing $image_file"
    image_name=$(basename "$image_file" .png) # Extract the image name without the extension
    cpu_output_csv="$2/${image_name}_cpu_results.csv"
    gpu_output_csv="$2/${image_name}_gpu_results.csv"
    ./cpu_eval.exe "$image_file" "$cpu_output_csv"
    ./gpu_eval.exe "$image_file" "$gpu_output_csv"
done
