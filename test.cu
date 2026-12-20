#include <cstdio>
#include <cuda_runtime.h>

__global__ void testKernel() {
    printf("Hello from GPU thread %d\n", threadIdx.x);
}

int main() {
    testKernel<<<1, 8>>>();

    cudaError_t error = cudaDeviceSynchronize();

    if (error != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    return 0;
}