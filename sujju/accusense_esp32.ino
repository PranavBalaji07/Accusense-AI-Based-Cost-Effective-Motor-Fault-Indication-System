#include <Arduino.h>
#include <math.h>
#include "accusense_model.h"

/* Number of X-axis vibration samples per inference window */
#define WINDOW_SIZE 1024

/* Fixed class labels matching the trained model output indices 0..4 */
const char* ACCUSENSE_CLASS_NAMES[NUM_CLASSES] = {
    "Healthy",
    "Imbalance",
    "Misalignment",
    "Early Bearing Fault",
    "Severe Bearing Fault"
};

float initial_temp_c = 30.0f;
bool temp_initialized = false;

/* =========================================================================
 * 1. HARDWARE SENSOR DRIVERS (Teammate to connect I2C/SPI/ADC reads here)
 * ========================================================================= */

/* Read a single X-axis acceleration sample in m/s^2 (e.g., from MPU6050 / ADXL345) */
float readAccelX_ms2() {
    // TODO: Replace with your accelerometer read in m/s^2
    // Example for MPU6050 (+/- 2g): return (raw_ax / 16384.0f) * 9.81f;
    return 0.0f;
}

/* Read current bearing housing temperature in Celsius (e.g., DS18B20 / NTC / MLX90614) */
float readTemp_C() {
    // TODO: Replace with your temperature sensor read in Celsius
    return 32.0f;
}

/* =========================================================================
 * 2. FEATURE EXTRACTION (Matches Python Digital Twin Math Exactly)
 * ========================================================================= */
void extractFeatures(const float* x, int n, float temp_now, float temp_start, float out[NUM_FEATURES]) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    float max_v = x[0];
    float min_v = x[0];
    float abs_max = fabsf(x[0]);

    for (int i = 0; i < n; i++) {
        float v = x[i];
        sum += v;
        sum_sq += v * v;
        if (v > max_v) max_v = v;
        if (v < min_v) min_v = v;
        if (fabsf(v) > abs_max) abs_max = fabsf(v);
    }

    float mean = sum / (float)n;
    float rms = sqrtf(sum_sq / (float)n);

    /* Raw Kurtosis (Gaussian ~ 3.0) */
    float m2 = 0.0f;
    float m4 = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        float d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= (float)n;
    m4 /= (float)n;

    out[0] = rms;                                              // vibration_rms_x
    out[1] = abs_max;                                          // vibration_peak_x
    out[2] = max_v - min_v;                                    // vibration_peak_to_peak_x
    out[3] = (rms > 1e-6f) ? (abs_max / rms) : 0.0f;           // crest_factor_x
    out[4] = (m2 > 1e-12f) ? (m4 / (m2 * m2)) : 0.0f;          // kurtosis_x
    out[5] = temp_now;                                         // final_temperature_c
    out[6] = temp_now - temp_start;                            // temperature_rise_c
}

/* =========================================================================
 * 3. ARDUINO SETUP & MAIN INFERENCE LOOP
 * ========================================================================= */
void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("AcuSense Edge AI Initialized on ESP32.");
    // TODO: Initialize Wire.begin() / accelerometer / temperature sensor here
}

void loop() {
    static float accel_buf[WINDOW_SIZE];
    float features[NUM_FEATURES];
    float probs[NUM_CLASSES];

    /* 1. Capture 1024 vibration samples at ~1 kHz */
    for (int i = 0; i < WINDOW_SIZE; i++) {
        accel_buf[i] = readAccelX_ms2();
        delayMicroseconds(1000); // 1 ms interval (~1000 Hz)
    }

    /* 2. Read temperature and lock baseline on first cycle */
    float t_now = readTemp_C();
    if (!temp_initialized) {
        initial_temp_c = t_now;
        temp_initialized = true;
    }

    /* 3. Compute features and run AI inference */
    extractFeatures(accel_buf, WINDOW_SIZE, t_now, initial_temp_c, features);
    AcuSense_Predict(features, probs);

    /* 4. Find highest-probability class */
    int best_idx = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (probs[i] > probs[best_idx]) {
            best_idx = i;
        }
    }

    /* 5. Print result to Serial Monitor */
    Serial.printf("Status: %s (%.1f%%) | RMS: %.3f m/s2 | Temp: %.1f C\n",
                  ACCUSENSE_CLASS_NAMES[best_idx],
                  probs[best_idx] * 100.0f,
                  features[0],
                  features[5]);

    delay(500);
}