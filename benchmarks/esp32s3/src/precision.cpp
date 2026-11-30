#include "low_precision.h"
#include "precision.h"
#include <cstdio>
#include <cstdlib>

#ifdef ARDUINO
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#endif

constexpr int trials = sizeof(trial_keys) / sizeof(trial_keys[0]);
constexpr int count = sizeof(variants) / sizeof(variants[0]);
constexpr int repeats = 5;

// Print the low-precision reference error separately from the change introduced by quantization.
bool compare(const PrecisionModel &m, int t, const float *logits) {
    float impl_error = 0, fp32_error = 0;
    const float *expected = m.expected + t * m.classes;
    const float *fp32 = m.fp32 + t * m.classes;
    for (int c = 0; c < m.classes; ++c) {
        if (!std::isfinite(logits[c])) return false;
        impl_error = std::max(impl_error, fabsf(logits[c] - expected[c]));
        fp32_error = std::max(fp32_error, fabsf(logits[c] - fp32[c]));
    }
    auto prediction = [&](const float *x) { return std::max_element(x, x + m.classes) - x; };
    bool match = prediction(logits) == prediction(expected);
    printf("check,%s,%s,reference_max_abs=%.8g,reference_match=%d,fp32_max_abs=%.8g,fp32_match=%d\n",
           m.name, trial_keys[t], impl_error, int(match), fp32_error, int(prediction(logits) == prediction(fp32)));
    // BF16 uses FP32 reductions with backend-specific summation order before BF16 rounding.
    return match && impl_error <= (m.bits == 16 ? 0.01f : 0.0001f);
}

template<class F> bool run(const PrecisionModel &m) {
    size_t input_bytes = m.channels * storage<F>(m.samples);
    size_t work_bytes = scratch_bytes<F>(m) + m.classes * sizeof(float);
#ifdef ARDUINO
    void *input = heap_caps_malloc(input_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    void *work = heap_caps_malloc(work_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    void *input = malloc(input_bytes), *work = malloc(work_bytes);
#endif
    if (!input || !work) {
        printf("allocation_failed,%s\n", m.name);
        free(work);
        free(input);
        return false;
    }
    memset(work, 0, work_bytes);
    float *logits = static_cast<float *>(work);
    void *scratch = logits + m.classes;
    printf("buffers,%s,internal_bytes=%u,psram_bytes=%u\n", m.name, unsigned(work_bytes), unsigned(input_bytes));
    bool valid = true;
    for (int t = 0; t < trials; ++t) {
        memcpy(input, static_cast<const uint8_t *>(m.input) + t * input_bytes, input_bytes);
        infer_low<F>(m, input, scratch, logits);
        valid &= compare(m, t, logits);
#ifdef ARDUINO
        for (int r = 0; r < repeats; ++r) {
            delay(1);
            int64_t start = esp_timer_get_time();
            infer_low<F>(m, input, scratch, logits);
            int64_t elapsed = esp_timer_get_time() - start;
            printf("timing,%s,%s,%d,%lld,%.8g\n", m.name, trial_keys[t], r, (long long)elapsed, logits[0]);
        }
#endif
    }
    free(input);
    free(work);
    return valid;
}

bool sweep() {
    bool valid = true;
    printf("protocol,%d,%d,%d\n", count, trials, repeats);
    for (const PrecisionModel &m : variants) {
        switch (m.bits) {
            case 16: valid &= run<BFloat16>(m); break;
            case 8: valid &= run<SignedQuant<8>>(m); break;
            case 4: valid &= run<SignedQuant<4>>(m); break;
            default: return false;
        }
    }
    return valid;
}

#ifdef ARDUINO
void setup() {
    Serial.begin(115200);
    delay(1500);
    printf("hardware,cpu_mhz=%u,flash_bytes=%u,psram_bytes=%u\n",
           getCpuFrequencyMhz(), ESP.getFlashChipSize(), ESP.getPsramSize());
    printf("benchmark,%s\n", sweep() ? "PASS" : "FAIL");
    fflush(stdout);
}
void loop() { delay(1000); }
#else
int main() { return sweep() ? EXIT_SUCCESS : EXIT_FAILURE; }
#endif
