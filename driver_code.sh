#!/bin/bash

# Check if the correct number of arguments are provided
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <input_dataset_directory> <output_results_directory>"
    exit 1
fi

# Compile the C++ code
g++ -o final_eval final_eval.cpp `pkg-config --cflags --libs opencv4` -lwebp

# Create the output directory if it doesn't exist
mkdir -p "$2"

# Iterate over all images in the input dataset directory
for image_file in "$1"/*.png; do
    echo "Processing $image_file"
    image_name=$(basename "$image_file" .png) # Extract the image name without the extension
    output_csv="$2/${image_name}_results.csv" # Create the output CSV filename based on the image name
    ./final_eval "$image_file" "$output_csv" # Run the C++ code with the input image and output CSV filename
done
