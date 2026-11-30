#pragma once

#include "eegnet.h"

// Feature-major circular histories. At each insertion 'slot' is overwritten;
// slot+1 is then the oldest tap. Initial zeros supply the left padding.
inline float ring_dot(const float *row, const float *weights, int width, int slot, int taps) {
    const int first = std::min(taps, width - slot - 1);
    float sum = 0;
    for (int j = 0; j < first; ++j) sum += row[slot + 1 + j] * weights[j];
    for (int j = first; j < taps; ++j) sum += row[j - first] * weights[j];
    return sum;
}

class StreamingEEGNet {
public:
    const Model &m;
    const int features;
    float *projection, *pooled, *first_sum, *depth, *second_sum, *logits;
    int sample_index, pooled_index, projection_slot, pooled_slot, head_steps;

    static size_t floats(const Model &m) {
        return m.filters * m.multiplier * (m.temporal_kernel + m.depth_kernel + 2) + m.outputs + m.classes;
    }

    StreamingEEGNet(const Model &model, float *work) :
        m(model), features(m.filters * m.multiplier), projection(work), pooled(work + features * m.temporal_kernel),
        first_sum(pooled + features * m.depth_kernel), depth(first_sum + features),
        second_sum(depth + features), logits(second_sum + m.outputs) { reset(); }

    void reset() {
        std::fill_n(projection, floats(m), 0.0f);
        std::copy_n(m.head_bias, m.classes, logits);
        sample_index = pooled_index = projection_slot = pooled_slot = head_steps = 0;
    }

    void push(const float *frame) {
        temporal_step(frame);
    }

    int finish() {
        // SAME cross-correlation has floor((K-1)/2) zeros on the left and K/2 on the right.
        for (int i = 0; i < m.temporal_kernel / 2; ++i) temporal_step(nullptr);
        for (int i = 0; i < m.depth_kernel / 2; ++i) depth_step(false);
        return int(std::max_element(logits, logits + m.classes) - logits);
    }

private:
    void temporal_step(const float *frame) {
        const int output = sample_index - m.temporal_kernel / 2;
        const int taps = m.temporal_kernel - std::max(0, sample_index + 1 - m.samples);
        for (int f = 0; f < features; ++f) {
            float *row = projection + f * m.temporal_kernel;
            row[projection_slot] = frame ? dot(frame, m.spatial + f * m.channels, m.channels) : 0.0f;
            if (output >= 0) {
                float v = ring_dot(row, m.temporal + f * m.temporal_kernel, m.temporal_kernel, projection_slot, taps);
                first_sum[f] += elu(v + m.offset[f]);
            }
        }
        if (output >= 0 && output % 4 == 3) depth_step(true);
        if (++projection_slot == m.temporal_kernel) projection_slot = 0;
        ++sample_index;
    }

    void depth_step(bool has_input) {
        const int output = pooled_index - m.depth_kernel / 2;
        const int taps = m.depth_kernel - std::max(0, pooled_index + 1 - m.samples / 4);
        for (int f = 0; f < features; ++f) {
            float *row = pooled + f * m.depth_kernel;
            row[pooled_slot] = has_input ? first_sum[f] * 0.25f : 0.0f;
            first_sum[f] = 0;
            if (output >= 0)
                depth[f] = ring_dot(row, m.depth + f * m.depth_kernel, m.depth_kernel, pooled_slot, taps);
        }
        if (output >= 0) {
            for (int o = 0; o < m.outputs; ++o) {
                float v = dot(depth, m.point + o * features, features) + m.point_offset[o];
                second_sum[o] += elu(v);
            }
            if (output % 8 == 7) accumulate_head();
        }
        if (++pooled_slot == m.depth_kernel) pooled_slot = 0;
        ++pooled_index;
    }

    void accumulate_head() {
        const int steps = m.samples / 32;
        for (int o = 0; o < m.outputs; ++o) {
            for (int c = 0; c < m.classes; ++c)
                logits[c] += (second_sum[o] * 0.125f) * m.head[(c * m.outputs + o) * steps + head_steps];
            second_sum[o] = 0;
        }
        ++head_steps;
    }
};
