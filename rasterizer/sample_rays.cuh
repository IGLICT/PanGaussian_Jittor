#pragma once
#include <cuda_runtime.h>
#include "cuda_rasterizer/config.h"
#include <cstdint>

// One warp tests consecutive depth-sorted candidates for each sampled pixel.
// Alpha compositing visits the surviving lanes in the original order, including
// the same early-stop comparison and FP32 operations as the image renderer.
template<bool Write>
__global__ void ray_weights(
    int count, int width, int height, const int* pixels, const int2* ranges,
    const int* point_list, const int* global_ids, const float2* xy,
    const float4* conic, int* counts, const int64_t* offsets, int* ids, float* weights, int* rows)
{
    constexpr int warp = 32;
    constexpr unsigned active = 0xffffffffu;
    const int lane = threadIdx.x % warp;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (i >= count) return;

    const int pixel = pixels[i];
    int used = 0;
    if (pixel >= 0 && pixel < int64_t(width) * height) {
        const int x = pixel % width, y = pixel / width;
        const int tile = (y / BLOCK_Y) * ((width + BLOCK_X - 1) / BLOCK_X) + x / BLOCK_X;
        const int2 range = ranges[tile];
        float T = 1.f;
        for (int base = range.x; base < range.y; base += warp) {
            int s = 0;
            float alpha = 0.f;
            if (base + lane < range.y) {
                s = point_list[base + lane];
                const float2 p = xy[s];
                const float4 c = conic[s];
                const float dx = p.x - x, dy = p.y - y;
                const float power = -0.5f * (c.x * dx * dx + c.z * dy * dy) - c.y * dx * dy;
                if (power <= 0.f) alpha = min(0.99f, c.w * exp(power));
            }
            unsigned hits = __ballot_sync(active, alpha >= 1.f / 255.f);
            while (hits) {
                const int source = __ffs(hits) - 1;
                const float a = __shfl_sync(active, alpha, source);
                const float next = T * (1.f - a);
                if (next < 0.0001f) {
                    if (!Write && lane == 0) counts[i] = used;
                    return;
                }
                if (Write && lane == source) {
                    const int64_t pos = offsets[i] + used;
                    ids[pos] = global_ids[s];
                    weights[pos] = a * T;
                    rows[pos] = i;
                }
                ++used;
                T = next;
                hits &= hits - 1;
            }
        }
    }
    if (!Write && lane == 0) counts[i] = used;
}

