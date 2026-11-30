#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

struct Model {
    const char *name;
    int channels, samples, filters, multiplier, outputs, temporal_kernel, depth_kernel, classes;
    const float *spatial, *temporal, *offset, *depth, *point, *point_offset, *head, *head_bias;
};

inline size_t scratch_floats(const Model &m) {
    return m.filters * m.multiplier * (m.samples / 4) + m.samples + std::max(m.temporal_kernel, m.depth_kernel);
}

inline float dot(const float *a, const float *b, int n) {
    float result = 0;
    for (int i = 0; i < n; ++i) result += a[i] * b[i];
    return result;
}

inline float elu(float x) { return x >= 0 ? x : expm1f(x); }

// Fixed montage. Spatial projection commutes with the linear temporal convolution.
// The exporter folds both BatchNorm layers of the first block into the kernel and offset.
inline void infer(const Model &m, const float *input, float *scratch, float *logits) {
    const int features = m.filters * m.multiplier;
    const int pooled = m.samples / 4;
    const int final_steps = pooled / 8;
    float *padded = scratch + features * pooled;
    for (int f = 0; f < features; ++f) {
        std::fill_n(padded, m.samples + m.temporal_kernel - 1, 0.0f);
        float *projection = padded + (m.temporal_kernel - 1) / 2;
        for (int c = 0; c < m.channels; ++c) {
            float weight = m.spatial[f * m.channels + c];
            const float *channel = input + c * m.samples;
            for (int t = 0; t < m.samples; ++t) projection[t] += weight * channel[t];
        }
        float *row = scratch + f * pooled;
        const float *kernel = m.temporal + f * m.temporal_kernel;
        for (int t = 0; t < pooled; ++t) {
            float sum = 0;
            for (int k = 0; k < 4; ++k) {
                sum += elu(dot(padded + 4 * t + k, kernel, m.temporal_kernel) + m.offset[f]);
            }
            row[t] = sum * 0.25f;
        }
        std::fill_n(padded, pooled + m.depth_kernel - 1, 0.0f);
        std::copy_n(row, pooled, padded + (m.depth_kernel - 1) / 2);
        for (int t = 0; t < pooled; ++t) row[t] = dot(padded + t, m.depth + f * m.depth_kernel, m.depth_kernel);
    }
    std::copy_n(m.head_bias, m.classes, logits);
    for (int o = 0; o < m.outputs; ++o) {
        std::fill_n(padded, pooled, m.point_offset[o]);
        for (int f = 0; f < features; ++f) {
            float weight = m.point[o * features + f];
            const float *row = scratch + f * pooled;
            for (int t = 0; t < pooled; ++t) padded[t] += weight * row[t];
        }
        for (int t = 0; t < final_steps; ++t) {
            float sum = 0;
            for (int k = 0; k < 8; ++k) sum += elu(padded[8 * t + k]);
            for (int c = 0; c < m.classes; ++c) {
                logits[c] += (sum * 0.125f) * m.head[(c * m.outputs + o) * final_steps + t];
            }
        }
    }
}
