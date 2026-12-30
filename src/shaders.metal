#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Every kernel uses threadgroups of one SIMD group of 32 threads. `p` holds the
// parameters in the order of the `dispatch` calls in gpu.rs, floats as their bits.
constant uint THREADS = 32;

// 256 weights: w = d * scale * q - dmin * min, with a 6-bit scale and min for
// every 32 weights.
struct Q4K {
    half d, dmin;
    uchar s[12];
    uint q[32];

    // Scale and min of the `j`th group of 32, including d and dmin.
    float2 scales(uint j) const device {
        uint2 v = j < 4 ? uint2(s[j], s[j + 4]) & 63
                        : uint2((s[j + 4] & 15) | (s[j - 4] >> 6) << 4,
                                (s[j + 4] >> 4) | (s[j] >> 6) << 4);
        return float2(v) * float2(d, dmin);
    }
};

inline float4 nibbles(uint q) { return float4(as_type<uchar4>(q & 0x0F0F0F0F)); }

// y[b] = W * x[b] for VECS vectors at once, 2 rows of W per threadgroup. Reading
// W takes most of the time, so 2 vectors cost only 6% more than 1. (4 would cost
// 90% more.) Each step keeps few values, because running out of registers is slow.
template <uint VECS>
kernel void matvec(device const Q4K *w [[buffer(0)]],
                   device const float4 *x [[buffer(1)]],
                   device float *y [[buffer(2)]],
                   constant uint *p [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint thread_id [[thread_index_in_simdgroup]]) {
    const uint n_rows = p[0], width = p[1], first = group.x * 2;
    x += group.y * VECS * width * 64;
    y += group.y * VECS * n_rows + first;
    float acc[2][VECS] = {};
    // Each thread takes every 32nd group of 64 weights.
    for (uint g = thread_id; g < width * 4; g += THREADS) {
        device const Q4K *blocks = w + first * width + g / 4;
        float2 dots[2][VECS] = {}, sums[VECS] = {};
        for (uint k = 0; k < 8; k++) {
            float4 lo[VECS], hi[VECS];
            for (uint v = 0; v < VECS; v++) {
                lo[v] = x[v * width * 64 + g * 16 + k];
                hi[v] = x[v * width * 64 + g * 16 + k + 8];
                sums[v] += float2(dot(lo[v], 1), dot(hi[v], 1));
            }
            for (uint r = 0; r < 2; r++) {
                const uint q = blocks[r * width].q[g % 4 * 8 + k];
                const float4 a = nibbles(q), b = nibbles(q >> 4);
                for (uint v = 0; v < VECS; v++) dots[r][v] += float2(dot(a, lo[v]), dot(b, hi[v]));
            }
        }
        for (uint r = 0; r < 2; r++) {
            const float2 a = blocks[r * width].scales(g % 4 * 2);
            const float2 b = blocks[r * width].scales(g % 4 * 2 + 1);
            for (uint v = 0; v < VECS; v++) {
                acc[r][v] += dot(float2(a.x, b.x), dots[r][v]) - dot(float2(a.y, b.y), sums[v]);
            }
        }
    }
    for (uint r = 0; r < 2; r++) {
        for (uint v = 0; v < VECS; v++) {
            const float sum = simd_sum(acc[r][v]);
            if (thread_id == 0) y[v * n_rows + r] = sum;
        }
    }
}

template <uint VECS>
kernel void matvec_bf16(device const ushort *w [[buffer(0)]],
                        device const float4 *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant uint *p [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint thread_id [[thread_index_in_simdgroup]]) {
    const uint rows = p[0], width = p[1], first = group.x * 2;
    x += group.y * VECS * width * 64;
    y += group.y * VECS * rows + first;
    float acc[2][VECS] = {};
    for (uint i = thread_id; i < width * 256; i += THREADS) {
        for (uint r = 0; r < 2; ++r) {
            const uint bits = uint(w[(first + r) * width * 256 + i]) << 16;
            const float value = as_type<float>(bits);
            for (uint v = 0; v < VECS; ++v) {
                const float4 xv = x[v * width * 64 + i / 4];
                acc[r][v] += value * xv[i & 3];
            }
        }
    }
    float sums[2][VECS];
    for (uint r = 0; r < 2; ++r)
        for (uint v = 0; v < VECS; ++v)
            sums[r][v] = simd_sum(acc[r][v]);
    if (thread_id == 0)
        for (uint r = 0; r < 2; ++r)
            for (uint v = 0; v < VECS; ++v)
                y[v * rows + r] = sums[r][v];
}

typedef decltype(matvec_bf16<1>) matvec_bf16_t;
template [[host_name("matvec_bf16_1")]] kernel matvec_bf16_t matvec_bf16<1>;
template [[host_name("matvec_bf16_2")]] kernel matvec_bf16_t matvec_bf16<2>;

typedef decltype(matvec<1>) matvec_t;
template [[host_name("matvec1")]] kernel matvec_t matvec<1>;
template [[host_name("matvec2")]] kernel matvec_t matvec<2>;

// The same for many vectors: tiles of 32 rows by 32 vectors, multiplied by the
// GPU's matrix units. `x` must be padded to a multiple of 32 vectors.
kernel void matmat(device const Q4K *w [[buffer(0)]],
                   device float *x [[buffer(1)]],
                   device float *y [[buffer(2)]],
                   constant uint *p [[buffer(3)]],
                   threadgroup half *tile [[threadgroup(0)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint thread_id [[thread_index_in_simdgroup]]) {
    const uint n_rows = p[0], width = p[1], n_vecs = p[2];
    const uint first_row = group.x * 32, first_vec = group.y * 32;
    constexpr auto desc = matmul2d_descriptor(32, 32, 256, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, extents<int, 256, 32>, tensor_inline> weights(tile, extents<int, 256, 32>());
    tensor<device float, dextents<int, 2>, tensor_inline> input(
        x + first_vec * width * 256, dextents<int, 2>(width * 256, 32));
    auto acc = op.get_destination_cooperative_tensor<
        decltype(input.slice<256, 32>(0, 0)), decltype(weights), float>();
    for (ushort i = 0; i < acc.get_capacity(); i++) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }

    device const Q4K *row = w + (first_row + thread_id) * width;
    threadgroup half4 *out = (threadgroup half4 *)(tile + thread_id * 256);
    for (uint b = 0; b < width; b++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 8; j++) {
            const float2 s = row[b].scales(j);
            for (uint k = 0; k < 8; k++) {
                const uint q = row[b].q[j / 2 * 8 + k] >> (j % 2 * 4);
                out[j * 8 + k] = half4(nibbles(q) * s.x - s.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto block = input.slice<256, 32>(b * 256, 0);
        op.run(block, weights, acc);
    }
    for (ushort i = 0; i < acc.get_capacity(); i++) {
        if (!acc.is_valid_element(i)) continue;
        const auto at = acc.get_multidimensional_index(i); // row, vector
        if (first_vec + at[1] < n_vecs) {
            y[(first_vec + at[1]) * n_rows + first_row + at[0]] = acc[i];
        }
    }
}

// RMSNorm of vector `v`: y = x / rms(x) * w, or y += ... if p[2] is set.
kernel void norm(device const float4 *x [[buffer(0)]],
                 device const float4 *w [[buffer(1)]],
                 device float4 *y [[buffer(2)]],
                 constant uint *p [[buffer(3)]],
                 uint2 group [[threadgroup_position_in_grid]],
                 uint thread_id [[thread_index_in_simdgroup]]) {
    const uint n = p[0] / 4, start = group.x * n;
    float sum = 0;
    for (uint i = thread_id; i < n; i += THREADS) sum += dot(x[start + i], x[start + i]);
    const float scale = 1 / sqrt(simd_sum(sum) / p[0] + as_type<float>(p[1]));
    for (uint i = thread_id; i < n; i += THREADS) {
        const float4 v = x[start + i] * scale * w[i];
        y[start + i] = p[2] ? y[start + i] + v : v;
    }
}

// Rotary position embedding on consecutive pairs; one head per threadgroup.
kernel void rope(device float2 *x [[buffer(0)]],
                 constant uint *p [[buffer(1)]],
                 uint2 group [[threadgroup_position_in_grid]],
                 uint thread_id [[thread_index_in_simdgroup]]) {
    const uint heads = p[0], pairs = p[1] / 2, pos = p[2] + group.y;
    x += (group.y * heads + group.x) * pairs;
    for (uint i = thread_id; i < pairs; i += THREADS) {
        const float angle = pos * pow(as_type<float>(p[3]), -float(i) / pairs);
        const float s = sin(angle), c = cos(angle);
        x[i] = float2(x[i].x * c - x[i].y * s, x[i].x * s + x[i].y * c);
    }
}

kernel void rope_neox(device float2 *x [[buffer(0)]],
                      constant uint *p [[buffer(1)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_index_in_simdgroup]]) {
    const uint heads = p[0], half = p[1] / 2, pos = p[2] + group.y;
    x += (group.y * heads + group.x) * half;
    for (uint i = thread_id; i < half; i += THREADS) {
        const float angle = pos * pow(as_type<float>(p[3]), -float(i) / half);
        const float s = sin(angle), c = cos(angle);
        const float2 a = x[i];
        const float2 b = x[i + half];
        x[i] = float2(a.x * c - b.x * s, a.y * c - b.y * s);
        x[i + half] = float2(a.x * s + b.x * c, a.y * s + b.y * c);
    }
}

kernel void qk_norm(device float4 *x [[buffer(0)]],
                    constant uint *p [[buffer(1)]],
                    uint vector [[threadgroup_position_in_grid]],
                    uint thread_id [[thread_index_in_simdgroup]]) {
    const uint n4 = p[0] / 4;
    const float eps = as_type<float>(p[1]);
    const float multiplier = as_type<float>(p[2]);
    const uint start = vector * n4;
    float sum = 0.0f;
    for (uint i = thread_id; i < n4; i += THREADS) sum += dot(x[start + i], x[start + i]);
    const float scale = multiplier * rsqrt(simd_sum(sum) / float(p[0]) + eps);
    for (uint i = thread_id; i < n4; i += THREADS) x[start + i] *= scale;
}

// One head of 128 values per threadgroup, so 4 per thread: attention * sigmoid(gate)
kernel void attention(device const float4 *q [[buffer(0)]],
                      device const float4 *gate [[buffer(1)]],
                      device const float4 *keys [[buffer(2)]],
                      device const float4 *values [[buffer(3)]],
                      device float4 *out [[buffer(4)]],
                      constant uint *p [[buffer(5)]],
                      threadgroup float *scores [[threadgroup(0)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_index_in_simdgroup]]) {
    const uint heads = p[0], kv_heads = p[1], length = p[2] + group.y + 1;
    const uint i = (group.y * heads + group.x) * 32 + thread_id;
    const uint kv = group.x / (heads / kv_heads) * 32 + thread_id, stride = kv_heads * 32;
    float top = -INFINITY;
    for (uint t = 0; t < length; t++) {
        const float score = simd_sum(dot(q[i], keys[t * stride + kv])) / sqrt(128.0f);
        top = max(top, score);
        if (t % THREADS == thread_id) scores[t] = score;
    }
    float sum = 0;
    for (uint t = thread_id; t < length; t += THREADS) sum += scores[t] = exp(scores[t] - top);
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0;
    for (uint t = 0; t < length; t++) acc += scores[t] * values[t * stride + kv];
    out[i] = acc / sum / (1 + exp(-gate[i]));
}

inline float4 bf16_float4(ushort4 bits) {
    return float4(as_type<float>(uint(bits.x) << 16), as_type<float>(uint(bits.y) << 16),
                  as_type<float>(uint(bits.z) << 16), as_type<float>(uint(bits.w) << 16));
}

kernel void store_bf16_kv(device const float4 *src [[buffer(0)]],
                          device ushort4 *dst [[buffer(1)]],
                          constant uint *p [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
    const uint n = p[0] / 4;
    if (tid >= n) return;
    const float4 x = src[tid];
    const uint4 b = as_type<uint4>(x);
    dst[tid] = ushort4((b.x + 0x7fff + ((b.x >> 16) & 1)) >> 16,
                       (b.y + 0x7fff + ((b.y >> 16) & 1)) >> 16,
                       (b.z + 0x7fff + ((b.z >> 16) & 1)) >> 16,
                       (b.w + 0x7fff + ((b.w >> 16) & 1)) >> 16);
}

kernel void attention_bf16(device const float4 *q [[buffer(0)]],
                           device const float4 *gate [[buffer(1)]],
                           device const ushort4 *keys [[buffer(2)]],
                           device const ushort4 *values [[buffer(3)]],
                           device float4 *out [[buffer(4)]],
                           constant uint *p [[buffer(5)]],
                           threadgroup float *scores [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint thread_id [[thread_index_in_simdgroup]]) {
    const uint heads = p[0], kv_heads = p[1], length = p[2] + group.y + 1;
    const uint i = (group.y * heads + group.x) * 32 + thread_id;
    const uint kv = group.x / (heads / kv_heads) * 32 + thread_id, stride = kv_heads * 32;
    float top = -INFINITY;
    for (uint t = 0; t < length; t++) {
        const float score = simd_sum(dot(q[i], bf16_float4(keys[t * stride + kv]))) / sqrt(128.0f);
        top = max(top, score);
        if (t % THREADS == thread_id) scores[t] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_broadcast(max(top), 0);
    float sum = 0;
    for (uint t = thread_id; t < length; t += THREADS) sum += scores[t] = exp(scores[t] - top);
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0;
    for (uint t = 0; t < length; t++) acc += scores[t] * bf16_float4(values[t * stride + kv]);
    out[i] = acc / sum / (1 + exp(-gate[i]));
}

// gate = silu(gate) * up
kernel void swiglu(device float4 *gate [[buffer(0)]],
                   device const float4 *up [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    gate[i] = gate[i] / (1 + exp(-gate[i])) * up[i];
}
