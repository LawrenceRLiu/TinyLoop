#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                    \
    do {                                                    \
        cudaError_t err = (call);                           \
        if (err != cudaSuccess) {                           \
            fprintf(stderr, "%s:%d: %s\n",                  \
                    __FILE__, __LINE__,                     \
                    cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                             \
        }                                                   \
    } while (0)

__global__ void vector_add(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    constexpr int N = 1 << 20;
    constexpr size_t bytes = N * sizeof(float);

    std::vector<float> a(N, 1.0f);
    std::vector<float> b(N, 2.0f);
    std::vector<float> c(N);

    float *d_a, *d_b, *d_c;

    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(
        d_a, a.data(), bytes, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_b, b.data(), bytes, cudaMemcpyHostToDevice
    ));

    constexpr int threads = 256;
    constexpr int blocks = (N + threads - 1) / threads;

    vector_add<<<blocks, threads>>>(d_a, d_b, d_c, N);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        c.data(), d_c, bytes, cudaMemcpyDeviceToHost
    ));

    for (int i = 0; i < N; ++i) {
        if (c[i] != 3.0f) {
            fprintf(stderr, "Mismatch at index %d\n", i);
            return EXIT_FAILURE;
        }
    }

    printf("PASS: All %d elements correct.\n", N);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return 0;
}
