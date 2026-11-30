#include "streaming.h"
#include "fixtures.h"
#include <cstdio>
#include <vector>

#ifdef ARDUINO
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#endif

constexpr int trials = sizeof(keys) / sizeof(keys[0]);
constexpr int model_count = sizeof(models) / sizeof(models[0]);
constexpr int channels = 64;
constexpr float tolerance = 1e-4f;

static int label(const float *x, int n) { return int(std::max_element(x, x + n) - x); }

static float max_error(const float *a, const float *b, int n) {
    float v = 0;
    for (int c = 0; c < n; ++c) {
        if (!std::isfinite(a[c]) || !std::isfinite(b[c])) return INFINITY;
        v = std::max(v, fabsf(a[c] - b[c]));
    }
    return v;
}

static bool check_fixtures(int index, StreamingEEGNet &stream, float *batch_refs, float *edge_input) {
    const Model &m = stream.m;
    std::vector<float> batch_work(scratch_floats(m)), batch(m.classes);
    bool valid = true;
    for (int trial = 0; trial < trials + 2; ++trial) {
        const bool edge = trial >= trials;
        const float *src, *torch_ref;
        const char *key;
        if (edge) {
            std::fill_n(edge_input, m.channels * m.samples, 0.0f);
            edge_input[trial == trials ? 0 : m.samples - 1] = 8;
            src = edge_input;
            key = trial == trials ? "impulse_first" : "impulse_last";
            torch_ref = edge_expected + (index * 2 + trial - trials) * m.classes;
        } else {
            src = inputs + trial * m.channels * m.samples;
            key = keys[trial];
            torch_ref = expected + (index * trials + trial) * m.classes;
        }
        infer(m, src, batch_work.data(), batch.data());
        if (!edge) std::copy_n(batch.data(), m.classes, batch_refs + trial * m.classes);
        stream.reset();
        for (int t = 0; t < m.samples; ++t) {
            float frame[channels];
            for (int c = 0; c < channels; ++c) frame[c] = src[c * m.samples + t];
            stream.push(frame);
        }
        int pred = stream.finish();
        float eb = max_error(stream.logits, batch.data(), m.classes);
        float et = max_error(stream.logits, torch_ref, m.classes);
        bool match = pred == label(torch_ref, m.classes) && pred == label(batch.data(), m.classes);
        printf("check,%s,%s,%.9g,%.9g,%d,%d\n", m.name, key, eb, et, int(match), stream.head_steps);
        valid &= eb <= tolerance && et <= tolerance && match && stream.head_steps == m.samples / 32;
    }
    return valid;
}

#ifdef ARDUINO
// The producer on core 0 replays one prepared frame per absolute deadline.
// Queue entries contain the signal itself and its sequence number.
constexpr int period_us = 5000;
constexpr int repeats = 25;
struct Frame { int index; float data[channels]; };
constexpr int queue_depth = 8;

struct Replay {
    const float *signal;
    int samples;
    QueueHandle_t queue;
    int64_t first_due;
    int dropped, release_lag;
};

static void produce(void *arg) {
    Replay &r = *static_cast<Replay *>(arg);
    Frame frame;
    for (int t = 0; t < r.samples; ++t) {
        int64_t due = r.first_due + int64_t(t) * period_us;
        while (due - esp_timer_get_time() > 1500) vTaskDelay(1);
        while (esp_timer_get_time() < due) {}
        frame.index = t;
        std::copy_n(r.signal + t * channels, channels, frame.data);
        r.release_lag = std::max(r.release_lag, int(esp_timer_get_time() - due));
        if (xQueueSend(r.queue, &frame, 0) != pdTRUE) ++r.dropped;
    }
    frame.index = -1;
    xQueueSend(r.queue, &frame, portMAX_DELAY);
    vTaskDelete(nullptr);
}

static bool timed_window(StreamingEEGNet &stream, const float *signal, QueueHandle_t queue, int trial, int rep,
                         const float *batch, const float *torch_ref) {
    const Model &m = stream.m;
    stream.reset();
    fflush(stdout);
    Serial.flush();
    Replay r{signal, m.samples, queue, esp_timer_get_time() + period_us, 0, 0};
    if (xTaskCreatePinnedToCore(produce, "eeg-replay", 3072, &r, 3, nullptr, 0) != pdPASS) return false;
    int received = 0, gaps = 0, next = 0, start_lag = 0, overrun = 0, prediction = -1;
    int64_t latency = -1;
    Frame frame;
    for (;;) {
        xQueueReceive(queue, &frame, portMAX_DELAY);
        if (frame.index < 0) break;
        int64_t due = r.first_due + int64_t(frame.index) * period_us;
        start_lag = std::max(start_lag, int(esp_timer_get_time() - due));
        gaps += frame.index - next;
        next = frame.index + 1;
        ++received;
        stream.push(frame.data);
        if (frame.index == m.samples - 1) {
            prediction = stream.finish();
            asm volatile("" : : "r"(prediction) : "memory");
            latency = esp_timer_get_time() - due;
        } else {
            overrun = std::max(overrun, int(esp_timer_get_time() - due - period_us));
        }
    }
    gaps += m.samples - next;
    float eb = max_error(stream.logits, batch, m.classes);
    float et = max_error(stream.logits, torch_ref, m.classes);
    bool match = prediction == label(batch, m.classes) && prediction == label(torch_ref, m.classes);
    // rep=-1 denotes an untabulated warm-up. All serial output follows the final timestamp.
    printf("window,%s,%s,%d,%lld,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%d,%d",
           m.name, keys[trial], rep, (long long)latency, start_lag, overrun, r.release_lag,
           received, r.dropped, gaps, eb, et, prediction, int(match));
    for (int c = 0; c < m.classes; ++c) printf(",%.9g", stream.logits[c]);
    printf("\n");
    return received == m.samples && gaps == 0 && r.dropped == 0 && match && eb <= tolerance &&
           et <= tolerance && stream.head_steps == m.samples / 32 && latency >= 0;
}

static bool sweep() {
    printf("hardware,cpu_mhz=%u,flash_bytes=%u,psram_bytes=%u,consumer_core=%d\n",
           getCpuFrequencyMhz(), ESP.getFlashChipSize(), ESP.getPsramSize(), xPortGetCoreID());
    printf("protocol,%d,%d,%d\n", model_count, trials, repeats);
    printf("columns,model,key,rep,response_us,start_lag_us,next_deadline_overrun_us,release_lag_us,"
           "received,queue_drops,sequence_gaps,batch_max_abs,torch_max_abs,class,class_match,logit0,logit1,logit2,logit3\n");
    QueueHandle_t queue = xQueueCreate(queue_depth, sizeof(Frame));
    if (!queue) return false;
    for (int i = 0; i < model_count; ++i) {
        const Model &m = models[i];
        if (m.channels != channels || m.samples % 32) return false;
        size_t state_bytes = StreamingEEGNet::floats(m) * sizeof(float);
        size_t replay_bytes = m.channels * m.samples * sizeof(float);
        float *work = static_cast<float *>(heap_caps_malloc(state_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        float *signal = static_cast<float *>(heap_caps_malloc(replay_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (!work || !signal) { printf("allocation_failed,%s\n", m.name); return false; }
        StreamingEEGNet stream(m, work);
        std::vector<float> batch_refs(trials * m.classes);
        printf("buffers,%s,state_bytes=%u,object_bytes=%u,queue_payload_bytes=%u,frame_bytes=%u,replay_psram_bytes=%u\n",
               m.name, unsigned(state_bytes), unsigned(sizeof(stream)), unsigned(queue_depth * sizeof(Frame)),
               unsigned(sizeof(Frame)), unsigned(replay_bytes));
        bool valid = check_fixtures(i, stream, batch_refs.data(), signal);
        for (int rep = -1; valid && rep < repeats; ++rep) {
            for (int t = 0; valid && t < trials; ++t) {
                const float *src = inputs + t * m.channels * m.samples;
                for (int sample = 0; sample < m.samples; ++sample)
                    for (int c = 0; c < channels; ++c) signal[sample * channels + c] = src[c * m.samples + sample];
                valid = timed_window(stream, signal, queue, t, rep, batch_refs.data() + t * m.classes,
                                     expected + (i * trials + t) * m.classes);
            }
        }
        free(work);
        free(signal);
        if (!valid) return false;
    }
    vQueueDelete(queue);
    return true;
}
void setup() {
    Serial.begin(115200);
    delay(1500);
    printf("benchmark,%s\n", sweep() ? "PASS" : "FAIL");
    fflush(stdout);
}
void loop() { delay(1000); }
#else
int main() {
    for (int i = 0; i < model_count; ++i) {
        const Model &m = models[i];
        std::vector<float> work(StreamingEEGNet::floats(m)), batch(trials * m.classes), edge(m.channels * m.samples);
        StreamingEEGNet stream(m, work.data());
        if (!check_fixtures(i, stream, batch.data(), edge.data())) return 1;
    }
    return 0;
}
#endif
