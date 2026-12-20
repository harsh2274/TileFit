#include <iostream>

#include <chrono>

#include <opencv2/core.hpp>

#include <opencv2/imgcodecs.hpp>

#include <opencv2/highgui.hpp>

#include <opencv2/core/ocl.hpp>

#include <webp/encode.h>

#include <webp/decode.h>

#include <fstream>

using namespace std;
using namespace cv;

class ParallelWebPEncoder: public cv::ParallelLoopBody {
    public: ParallelWebPEncoder(const cv::Mat & input, std::vector < std::vector < uchar >> & output, int quality): input_(input),
    output_(output),
    quality_(quality) {}

    void operator()(const cv::Range & range) const override {
        for (int i = range.start; i < range.end; ++i) {
            uint8_t * output_data;
            size_t output_size = WebPEncodeLosslessRGB(input_.data + i * input_.step, input_.cols, 1, input_.step, & output_data);
            if (output_size > 0) {
                output_[i].assign(output_data, output_data + output_size);
                WebPFree(output_data);
            }
        }
    }

    private: const cv::Mat & input_;
    std::vector < std::vector < uchar >> & output_;
    int quality_;
};

class ParallelWebPDecoder: public ParallelLoopBody {
    public: ParallelWebPDecoder(const std::vector < std::vector < uchar >> & input, std::vector < cv::Mat > & output): input_(input),
    output_(output) {}

    void operator()(const Range & range) const override {
        for (int i = range.start; i < range.end; ++i) {
            int width, height;
            if (WebPGetInfo(input_[i].data(), input_[i].size(), & width, & height)) {
                output_[i] = Mat(height, width, CV_8UC3);
                WebPDecodeRGBInto(input_[i].data(), input_[i].size(), output_[i].data, output_[i].total() * output_[i].elemSize(), output_[i].step);
            }
        }
    }

    private: const std::vector < std::vector < uchar >> & input_;
    std::vector < cv::Mat > & output_;
};

double calculateSpeedup(double base_time, double parallel_time) {
    return base_time / parallel_time;
}

void evaluatePerformance(const Mat & image, int threads,
    const string & test_type, double & duration) {
    setNumThreads(threads);
    std::vector < std::vector < uchar >> encoded_image(image.rows);
    std::vector < cv::Mat > decoded_image(image.rows);

    auto start_time = chrono::high_resolution_clock::now();
    if (test_type == "parallel") {
        parallel_for_(cv::Range(0, image.rows), ParallelWebPEncoder(image, encoded_image, 100));
        parallel_for_(cv::Range(0, image.rows), ParallelWebPDecoder(encoded_image, decoded_image));
    } else {
        for (int i = 0; i < image.rows; ++i) {
            uint8_t * output_data;
            size_t output_size = WebPEncodeLosslessRGB(image.data + i * image.step, image.cols, 1, image.step, & output_data);
            if (output_size > 0) {
                encoded_image[i].assign(output_data, output_data + output_size);
                WebPFree(output_data);
            }
            int width, height;
            if (WebPGetInfo(encoded_image[i].data(), encoded_image[i].size(), & width, & height)) {
                decoded_image[i] = Mat(height, width, CV_8UC3);
                WebPDecodeRGBInto(encoded_image[i].data(), encoded_image[i].size(), decoded_image[i].data, decoded_image[i].total() * decoded_image[i].elemSize(), decoded_image[i].step);
            }
        }
    }
    auto end_time = chrono::high_resolution_clock::now();
    duration = chrono::duration_cast < chrono::milliseconds > (end_time - start_time).count();
}

int main(int argc, char * argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_image> <output_csv>" << std::endl;
        return 1;
    }
    // Load an image from file
    Mat image = imread(argv[1], IMREAD_COLOR);
    if (image.empty()) {
        cerr << "Could not read the image!" << endl;
        return 1;
    }

    int max_threads = getNumberOfCPUs();
    vector < int > thread_counts = {
        1,
        2,
        4,
        8,
        max_threads
    };

    ofstream output_file(argv[2]); // Use the output CSV filename provided as an argument
    output_file << "Run,Threads,Time (ms),Speedup" << endl;

    int runs = 5; // Change the number of runs if needed

    for (int run = 1; run <= runs; ++run) {
        cout << "Starting run " << run << endl;
        double base_time = 0.0;
        for (int threads: thread_counts) {
            double duration;
            // Evaluate the performance of the non-parallelized WebP compression and decompression
            if (threads == 1) {
                evaluatePerformance(image, threads, "non_parallel", base_time);
                output_file << run << "," << threads << "," << base_time << "," << "1.0" << endl;
            } else {
                evaluatePerformance(image, threads, "parallel", duration);
                double speedup = calculateSpeedup(base_time, duration);
                output_file << run << "," << threads << "," << duration << "," << speedup << endl;
            }
            cout << "\tCompleted with thread count: " << threads << endl;
        }
        cout << endl;
    }

    output_file.close();

    return 0;
}