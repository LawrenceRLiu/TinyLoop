#include <cuda_runtime.h>

// Match the pinned ggml CUDA FP32 reduction tree for the Mini checkpoint.
// One thread handles four adjacent channels, then XOR shuffles reduce each warp.
static __device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

static __global__ void rms_rows(const float * x, const float * weight, float * out, int width, float eps) {
    const auto offset = static_cast<size_t>(blockIdx.x) * width;
    const int lane = threadIdx.x % 32;
    const int i = threadIdx.x * 4;
    float sum = 0;
    float4 v{};
    if (i < width) {
        v = reinterpret_cast<const float4 *>(x + offset)[threadIdx.x];
        sum = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    sum = warp_sum(sum);
    if (blockDim.x > 32) {
        __shared__ float partial[32];
        if (!lane) partial[threadIdx.x / 32] = sum;
        __syncthreads();
        sum = warp_sum(lane < blockDim.x / 32 ? partial[lane] : 0.0f);
    }
    const float scale = rsqrtf(sum / width + eps);
    if (i < width) {
        float4 result = make_float4(v.x*scale, v.y*scale, v.z*scale, v.w*scale);
        if (weight) {
            const float4 w = reinterpret_cast<const float4 *>(weight)[threadIdx.x];
            result.x *= w.x; result.y *= w.y; result.z *= w.z; result.w *= w.w;
        }
        reinterpret_cast<float4 *>(out + offset)[threadIdx.x] = result;
    }
}

cudaError_t launch_rms(const float * x, const float * weight, float * out, int rows, int width, float eps,
                       cudaStream_t stream) {
    int groups = width / 4;
    int threads = groups <= 32 ? 32 : groups <= 128 ? 128 : groups <= 256 ? 256 : groups <= 512 ? 512 : 1024;
    rms_rows<<<rows, threads, 0, stream>>>(x, weight, out, width, eps);
    return cudaGetLastError();
}
