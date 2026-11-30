#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

struct PrecisionModel {
    const char *name;
    int bits, channels, samples, filters, multiplier, outputs, temporal_kernel, depth_kernel, classes;
    const void *weight[5];
    const float *gain[5], *bias[3], *scale;
    const void *input;
    const float *expected, *fp32;
};

struct BFloat16 {
    using Acc = float;
    using Unit = uint16_t;
    static int units(int n) { return n; }
    static bool byte_aligned(int) { return true; }
    static float get(const Unit *p, int i) {
        uint32_t bits = uint32_t(p[i]) << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        return value;
    }
    static void put(Unit *p, int i, float value, float) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        p[i] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    }
};

template<int Bits> struct SignedQuant {
    using Acc = int32_t;
    using Unit = uint8_t;
    static int units(int n) { return Bits == 8 ? n : (n + 1) / 2; }
    static bool byte_aligned(int index) { return Bits == 8 || index % 2 == 0; }
    static int get(const Unit *p, int i) {
        if (Bits == 8) return static_cast<int8_t>(p[i]);
        int nibble = (p[i / 2] >> ((i & 1) * 4)) & 15;
        return (nibble ^ 8) - 8;
    }
    static void put(Unit *p, int i, float value, float scale) {
        constexpr int limit = (1 << (Bits - 1)) - 1;
        int q = static_cast<int>(roundf(value / scale));
        q = std::max(-limit, std::min(limit, q));
        if (Bits == 8) {
            p[i] = static_cast<Unit>(q);
        } else {
            int shift = (i & 1) * 4;
            p[i / 2] = (p[i / 2] & ~(15 << shift)) | ((q & 15) << shift);
        }
    }
};

template<class F> size_t storage(int elements) { return F::units(elements) * sizeof(typename F::Unit); }

template<class F> size_t scratch_bytes(const PrecisionModel &m) {
    int pooled = m.samples / 4;
    size_t rows = m.filters * m.multiplier * storage<F>(pooled);
    size_t padded = storage<F>(m.samples + std::max(m.temporal_kernel, m.depth_kernel));
    return (m.samples + m.classes) * sizeof(typename F::Acc) + rows + padded + storage<F>(pooled / 8);
}

template<class F>
inline typename F::Acc window_dot(const typename F::Unit *a, int offset, const typename F::Unit *w, int n) {
    typename F::Acc sum = 0;
    for (int j = 0; j < n; ++j) sum += F::get(a, offset + j) * F::get(w, j);
    return sum;
}

template<class F>
void infer_low(const PrecisionModel &m, const void *input, void *work, float *logits) {
    using Unit = typename F::Unit;
    using Acc = typename F::Acc;
    int features = m.filters * m.multiplier, pooled = m.samples / 4, steps = pooled / 8;
    Acc *acc = static_cast<Acc *>(work);
    Acc *head = acc + m.samples;
    Unit *rows = reinterpret_cast<Unit *>(head + m.classes);
    Unit *padded = rows + features * F::units(pooled);
    Unit *pooled_out = padded + F::units(m.samples + std::max(m.temporal_kernel, m.depth_kernel));
    auto weight = [&](int layer, int row, int width) {
        return static_cast<const Unit *>(m.weight[layer]) + row * F::units(width);
    };
    auto activate = [](float x) { return x >= 0 ? x : expm1f(x); };
    for (int f = 0; f < features; ++f) {
        std::fill_n(acc, m.samples, Acc(0));
        const Unit *spatial = weight(0, f, m.channels);
        for (int c = 0; c < m.channels; ++c) {
            Acc w = F::get(spatial, c);
            const Unit *channel = static_cast<const Unit *>(input) + c * F::units(m.samples);
            for (int t = 0; t < m.samples; ++t) acc[t] += w * F::get(channel, t);
        }
        memset(padded, 0, storage<F>(m.samples + m.temporal_kernel - 1));
        for (int t = 0; t < m.samples; ++t)
            F::put(padded, (m.temporal_kernel - 1) / 2 + t, acc[t] * m.gain[0][f], m.scale[1]);
        const Unit *kernel = weight(1, f, m.temporal_kernel);
        Unit *row = rows + f * F::units(pooled);
        for (int t = 0; t < pooled; ++t) {
            float sum = 0;
            for (int k = 0; k < 4; ++k) {
                Acc v = window_dot<F>(padded, 4 * t + k, kernel, m.temporal_kernel);
                sum += activate(v * m.gain[1][f] + m.bias[0][f]);
            }
            F::put(row, t, sum * 0.25f, m.scale[2]);
        }
        // The depthwise filter consumes this row before it is replaced.
        // Move the packed row into same-padding position; the current kernel has an even left pad.
        int left = (m.depth_kernel - 1) / 2;
        memset(padded, 0, storage<F>(pooled + m.depth_kernel - 1));
        if (F::byte_aligned(left)) {
            memcpy(padded + F::units(left), row, storage<F>(pooled));
        } else {
            // An odd nibble offset needs repacking.
            for (int t = 0; t < pooled; ++t) F::put(padded, left + t, F::get(row, t), 1.0f);
        }
        kernel = weight(2, f, m.depth_kernel);
        for (int t = 0; t < pooled; ++t) {
            Acc v = window_dot<F>(padded, t, kernel, m.depth_kernel);
            F::put(row, t, v * m.gain[2][f], m.scale[3]);
        }
    }
    std::fill_n(head, m.classes, Acc(0));
    for (int o = 0; o < m.outputs; ++o) {
        std::fill_n(acc, pooled, Acc(0));
        const Unit *point = weight(3, o, features);
        for (int f = 0; f < features; ++f) {
            Acc w = F::get(point, f);
            const Unit *row = rows + f * F::units(pooled);
            for (int t = 0; t < pooled; ++t) acc[t] += w * F::get(row, t);
        }
        for (int t = 0; t < steps; ++t) {
            float sum = 0;
            for (int k = 0; k < 8; ++k) sum += activate(acc[t * 8 + k] * m.gain[3][o] + m.bias[1][o]);
            F::put(pooled_out, t, sum * 0.125f, m.scale[4]);
        }
        for (int c = 0; c < m.classes; ++c) {
            const Unit *w = weight(4, c, steps * m.outputs);
            for (int t = 0; t < steps; ++t) head[c] += F::get(pooled_out, t) * F::get(w, o * steps + t);
        }
    }
    for (int c = 0; c < m.classes; ++c) logits[c] = head[c] * m.gain[4][c] + m.bias[2][c];
}
