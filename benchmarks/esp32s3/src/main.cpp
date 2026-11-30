#include "eegnet.h"
#include "fixtures.h"
#include <cstdio>

#ifdef ARDUINO
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#endif

constexpr int trials = sizeof(keys) / sizeof(keys[0]);
constexpr int model_count = sizeof(models) / sizeof(models[0]);
constexpr float tolerance = 1e-4f;

static bool check(int index, int trial, const float *logits) {
    const Model &m = models[index];
    const float *ref = expected + (index * trials + trial) * m.classes;
    float error = 0;
    for (int c = 0; c < m.classes; ++c) {
        if (!std::isfinite(logits[c])) return false;
        error = std::max(error, fabsf(logits[c] - ref[c]));
    }
    bool match = std::max_element(logits, logits + m.classes) - logits == std::max_element(ref, ref + m.classes) - ref;
    printf("check,%s,%s,max_abs=%.8g,class_match=%d\n", m.name, keys[trial], error, int(match));
    return error <= tolerance && match;
}

#ifdef ARDUINO
static bool benchmark() {
    constexpr int repeats = 5;
    printf("hardware,cpu_mhz=%u,flash_bytes=%u,psram_bytes=%u\n",
           getCpuFrequencyMhz(), ESP.getFlashChipSize(), ESP.getPsramSize());
    printf("protocol,%d,%d,%d\n", model_count, trials, repeats);
    for (int i = 0; i < model_count; ++i) {
        const Model &m = models[i];
        size_t input_size = m.channels * m.samples * sizeof(float);
        size_t work_size = (scratch_floats(m) + m.classes) * sizeof(float);
        float *input = static_cast<float *>(heap_caps_malloc(input_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        float *work = static_cast<float *>(heap_caps_malloc(work_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        if (!input || !work) {
            printf("allocation_failed,%s\n", m.name);
            free(input);
            free(work);
            return false;
        }
        float *logits = work + scratch_floats(m);
        printf("buffers,%s,internal_bytes=%u,psram_bytes=%u\n", m.name, unsigned(work_size), unsigned(input_size));
        bool valid = true;
        for (int t = 0; t < trials; ++t) {
            memcpy(input, inputs + t * m.samples * m.channels, input_size);
            infer(m, input, work, logits);
            valid &= check(i, t, logits);
            for (int r = 0; r < repeats; ++r) {
                delay(1);
                int64_t start = esp_timer_get_time();
                infer(m, input, work, logits);
                int64_t elapsed = esp_timer_get_time() - start;
                printf("timing,%s,%s,%d,%lld,%.8g\n", m.name, keys[t], r, (long long)elapsed, logits[0]);
            }
        }
        free(work);
        free(input);
        if (!valid) return false;
    }
    return true;
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    printf("benchmark,%s\n", benchmark() ? "PASS" : "FAIL");
    fflush(stdout);
}

void loop() { delay(1000); }
#else
#include <vector>

int main() {
    bool valid = true;
    for (int i = 0; i < model_count; ++i) {
        const Model &m = models[i];
        std::vector<float> work(scratch_floats(m)), logits(m.classes);
        for (int t = 0; t < trials; ++t) {
            infer(m, inputs + t * m.samples * m.channels, work.data(), logits.data());
            valid &= check(i, t, logits.data());
        }
    }
    return valid ? 0 : 1;
}
#endif
