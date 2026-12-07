"""Seeded cuRAND draws for the semantic field and its uniform point samples."""

import math

import jittor as jt
import numpy as np


_CUDA = """
#include <curand_kernel.h>

template <typename T>
__global__ void draw_field_random(T* out, long long n, const unsigned int* args) {
    const long long lane = threadIdx.x + (long long)blockIdx.x * blockDim.x;
    const long long lanes = (long long)gridDim.x * blockDim.x;
    const unsigned int high = args[4];
    const int count = high >= (1u << 28) ? 2 : 4;
    curandStatePhilox4_32_10_t state;
    const unsigned long long seed = ((unsigned long long)args[1] << 32) | args[0];
    const unsigned long long offset = ((unsigned long long)args[3] << 32) | args[2];
    curand_init(seed, lane, offset, &state);
    for (long long start = lane; start < n; start += lanes * count) {
        if (!high) {
            float4 v = curand_normal4(&state);
            float values[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4 && start + k * lanes < n; ++k)
                out[start + k * lanes] = values[k];
        } else {
            uint4 v = curand4(&state);
            unsigned int values[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < count && start + k * lanes < n; ++k) {
                unsigned long long value = count == 4 ? values[k] :
                    ((unsigned long long)values[2*k] << 32) | values[2*k+1];
                out[start + k * lanes] = value % high;
            }
        }
    }
}
"""


class FieldRandomStream:
    """A fresh stream per hierarchy level, shared by normals and integer draws."""

    def __init__(self, seed):
        self.seed = int(seed)
        self.offset = 0
        self.max_blocks = int(
            jt.code(
                [1],
                "int32",
                [],
                cuda_src="""
                int device;
                cudaDeviceProp props;
                cudaGetDevice(&device);
                cudaGetDeviceProperties(&props, device);
                int blocks = props.multiProcessorCount * (props.maxThreadsPerMultiProcessor / 256);
                cudaMemcpy(out0_p, &blocks, sizeof(blocks), cudaMemcpyHostToDevice);
            """,
            ).item()
        )

    def _draw(self, shape, dtype, high):
        n = math.prod(shape)
        if n == 0:
            return jt.empty(shape, dtype)
        blocks = min((n + 255) // 256, self.max_blocks)
        width = 2 if high >= 1 << 28 else 4
        per_round = blocks * 256 * width
        words = [
            self.seed & 0xFFFFFFFF,
            self.seed >> 32,
            self.offset & 0xFFFFFFFF,
            self.offset >> 32,
            high,
        ]
        args = jt.array(np.asarray(words, dtype=np.uint32).view(np.int32))
        self.offset += 4 * ((n + per_round - 1) // per_round)
        return jt.code(
            shape,
            dtype,
            [args],
            cuda_header=_CUDA,
            cuda_src='draw_field_random<<<(int)data["blocks"], 256>>>(out0_p, out0->num, (const unsigned int*)in0_p);',
            data={"blocks": blocks},
        ).stop_grad()

    def normal(self, shape):
        return self._draw(shape, "float32", 0)

    def indices(self, high, count):
        return self._draw((count,), "int32", high)
