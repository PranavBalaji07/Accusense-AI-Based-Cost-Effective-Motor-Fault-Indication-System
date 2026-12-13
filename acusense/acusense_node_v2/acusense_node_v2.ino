/*
 * ============================================================================
 *  AcuSense node v2  -  condition-monitoring node for a motor/bearing test rig
 * ============================================================================
 *  Board : ESP32-S3 DevKit (N16R8), Arduino-ESP32 core 3.x
 *  Libs  : Wire, OneWire, DallasTemperature  (nothing else)
 *
 *  STUDENT PROTOTYPE - NOT A SAFETY-RATED SYSTEM.
 *  The hardware e-stop is the only real protection. The thresholds in this
 *  file are PLACEHOLDERS that must be tuned on your own rig.
 *
 *  What it does
 *    - Core-1 FreeRTOS task samples an MPU6050 at 1 kHz over raw I2C.
 *    - Every 1024 samples (~1.02 s) the main loop computes:
 *        velocity RMS (mm/s, 10-180 Hz, Hann + FFT + Parseval),
 *        acceleration RMS / peak / crest factor / kurtosis (selected axis),
 *        DS18B20 temperature (async), RPM from Hall pulses.
 *    - Local safety state machine OK / WARN / CUT / FAULT can open the SSR.
 *    - One CSV line per window over USB serial (115200, LF).
 *
 *  Serial protocol
 *    Data  : ms,vib_mm_s,acc_rms_g,acc_peak_g,crest,kurtosis,temp_c,rpm,state,motor
 *            (header printed once at boot; invalid values are printed as "nan")
 *    Info  : every other line starts with '#'  (never mixed into data lines)
 *    Cmds  : o = motor on, x = motor off, b = learn baseline,
 *            r = reset latch, s = status
 * ============================================================================
 */

#include <Arduino.h>
#include <Wire.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>
#include <stdarg.h>
#include "esp_timer.h"   // esp_timer_get_time() is ISR-safe (core component, not a library)

// ============================================================================
//  USER CONFIGURATION
// ============================================================================

// Set to 1 to run the synthetic-sine self-test once at boot (result printed
// as '#' lines). The normal firmware keeps running afterwards.
#define ACUSENSE_SELFTEST 0

// Set to 1 to run the teammate's on-device 5-class neural network
// (accusense_model.h, trained on the Python digital twin) as an ADVISORY
// classifier. It prints '# ML ...' info lines only. It NEVER touches the SSR,
// the LEDs or the safety state machine. Set to 0 to compile it out.
#define ACUSENSE_TWIN_MODEL 1

// The model header must be included after the flag above is defined.
#if ACUSENSE_TWIN_MODEL
#include "accusense_model.h"   // keep this file in the same folder as the .ino
#endif

// ---- Pins (fixed by the hardware, do not change) ---------------------------
constexpr uint8_t PIN_I2C_SDA   = 8;
constexpr uint8_t PIN_I2C_SCL   = 9;
constexpr uint8_t PIN_ONEWIRE   = 4;
constexpr uint8_t PIN_HALL      = 5;
constexpr uint8_t PIN_SSR_CH1   = 10;
constexpr uint8_t PIN_LED_GREEN = 11;
constexpr uint8_t PIN_LED_YELLOW= 12;
constexpr uint8_t PIN_LED_RED   = 13;
constexpr uint8_t PIN_BUZZER    = 15;

// Active-buzzer polarity. HIGH = sounding is assumed (direct drive / NPN).
constexpr uint8_t BUZZER_ON_LEVEL  = HIGH;
constexpr bool    BUZZER_ENABLED   = true;

// ---- Accelerometer ---------------------------------------------------------
enum AccelAxis : uint8_t { AXIS_X = 0, AXIS_Y = 1, AXIS_Z = 2 };
// ONE axis only. Pick the axis that points radially at the bearing housing.
constexpr AccelAxis ACCEL_AXIS = AXIS_X;

constexpr uint8_t  MPU_I2C_ADDR       = 0x68;
constexpr uint32_t I2C_CLOCK_HZ       = 400000;
constexpr float    SAMPLE_RATE_HZ     = 1000.0f;   // sampler task period = 1 RTOS tick
constexpr float    ACCEL_LSB_PER_G    = 4096.0f;   // +-8 g full scale (AFS_SEL = 2)
constexpr float    G_TO_MS2           = 9.80665f;

// ---- Window / DSP ----------------------------------------------------------
constexpr uint16_t WINDOW_SAMPLES     = 1024;      // MUST be a power of two (radix-2 FFT)
constexpr float    VEL_BAND_LO_HZ     = 10.0f;     // ISO 10816 style band
constexpr float    VEL_BAND_HI_HZ     = 180.0f;    // below the 184 Hz accel low-pass corner set in mpuInit()
// A window with at least this many failed I2C reads is declared "sensor bad".
constexpr uint16_t MPU_ERR_PER_WINDOW_LIMIT = 50;

// ---- Hall / RPM ------------------------------------------------------------
constexpr uint8_t  PULSES_PER_REV     = 1;         // one magnet = 1 pulse per revolution
// Pulses closer together than this are treated as contact bounce / noise.
// 2 ms allows up to 30 000 RPM with 1 pulse/rev.
constexpr uint32_t HALL_DEBOUNCE_US   = 2000;

// ---- Safety thresholds (PLACEHOLDERS - tune on your rig!) ------------------
constexpr float TEMP_WARN_C      = 55.0f;
constexpr float TEMP_CUT_C       = 65.0f;
constexpr float VIB_WARN_MM_S    = 2.8f;
constexpr float VIB_CUT_MM_S     = 7.1f;

// Baseline learning ('b'): thresholds become baseline x factor.
constexpr uint8_t BASELINE_WINDOWS     = 10;
constexpr float   BASELINE_WARN_FACTOR = 2.0f;
constexpr float   BASELINE_CUT_FACTOR  = 3.5f;
// A near-zero baseline would make the thresholds trip on sensor noise, so the
// learned baseline is never allowed below this floor.
constexpr float   BASELINE_MIN_MM_S    = 0.5f;

// Debounce: consecutive windows needed to latch.
constexpr uint8_t CUT_CONFIRM_WINDOWS    = 2;
constexpr uint8_t FAULT_CONFIRM_WINDOWS  = 3;
// Motor start-up transients are normally larger than steady state. After 'o'
// the VIBRATION cut check is suspended for this many windows (temperature is
// still checked, WARN still shows). Set to 0 to disable.
constexpr uint8_t MOTOR_START_GRACE_WINDOWS = 2;

// ---- Temperature (DS18B20) -------------------------------------------------
constexpr uint8_t  DS18B20_RESOLUTION_BITS = 12;
constexpr uint32_t DS18B20_CONVERSION_MS   = 800;   // 12-bit needs 750 ms max

// ---- Twin-model (advisory ML) ----------------------------------------------
// The twin's temperature features describe a machine after 300-900 s of running
// (final temperature and rise from the start). Until that much run time has
// passed the output is flagged "warmup" and should be ignored.
constexpr uint32_t ML_WARMUP_S = 300;
constexpr uint32_t ML_PRINT_EVERY_N_WINDOWS = 5;   // one ML line every ~5 s

// ---- Serial ----------------------------------------------------------------
constexpr uint32_t SERIAL_BAUD = 115200;   // ignored by native USB CDC, kept for clarity

// ============================================================================
//  GLOBAL TYPES
// ============================================================================

enum NodeState : uint8_t { ST_OK = 0, ST_WARN = 1, ST_CUT = 2, ST_FAULT = 3 };
static const char* const STATE_NAMES[] = { "OK", "WARN", "CUT", "FAULT" };

enum TempStatus : uint8_t { TEMP_PENDING = 0, TEMP_OK = 1, TEMP_BAD = 2 };

struct WindowFeatures {
  float vel_rms_mm_s;
  float acc_rms_g;
  float acc_peak_g;
  float acc_p2p_g;      // peak-to-peak (max - min) of the mean-free signal
  float crest;
  float kurtosis;
};

// Compile-time sanity checks -------------------------------------------------
static_assert((WINDOW_SAMPLES & (WINDOW_SAMPLES - 1)) == 0, "WINDOW_SAMPLES must be a power of two");
static_assert(configTICK_RATE_HZ == 1000, "Sampler needs a 1 kHz RTOS tick (1 tick = 1 ms)");

// ============================================================================
//  SSR / OUTPUT CONTROL
// ============================================================================
// The SSR board is LOW-level trigger. We never drive it HIGH: "OFF" releases
// the pin (high impedance) so the board's own pull-up keeps the relay off even
// if the ESP32 resets or the pin floats; "ON" actively pulls it LOW.

static bool g_motorOn = false;

static void ssrOff() {
  pinMode(PIN_SSR_CH1, INPUT);
  g_motorOn = false;
}

static void ssrOn() {
  pinMode(PIN_SSR_CH1, OUTPUT);
  digitalWrite(PIN_SSR_CH1, LOW);
  g_motorOn = true;
}

// ============================================================================
//  PRINT HELPERS  (no String class; one Serial.write per line so lines from
//  loop() can never interleave)
// ============================================================================

static void infoPrintf(const char* fmt, ...) {
  char buf[200];
  buf[0] = '#';
  buf[1] = ' ';
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf + 2, sizeof(buf) - 4, fmt, ap);
  va_end(ap);
  if (n < 0) return;
  size_t len = 2 + (size_t)n;
  if (len > sizeof(buf) - 2) len = sizeof(buf) - 2;
  buf[len++] = '\n';
  Serial.write((const uint8_t*)buf, len);
}

// Writes "nan" for NaN/Inf so the laptop never sees "inf" or "-nan".
static void fmtFloat(char* dst, size_t cap, float v, int decimals) {
  if (isnan(v) || isinf(v)) {
    snprintf(dst, cap, "nan");
  } else {
    snprintf(dst, cap, "%.*f", decimals, (double)v);
  }
}

// ============================================================================
//  DSP  (shared by the live path and the self-test)
// ============================================================================
// ---- DSP BEGIN (extracted by the host-side test harness; keep self-contained)

static float g_hann[WINDOW_SAMPLES];            // Hann window coefficients
static float g_cosTab[WINDOW_SAMPLES / 2];      // twiddle factors
static float g_sinTab[WINDOW_SAMPLES / 2];
static float g_fftRe[WINDOW_SAMPLES];           // FFT work buffers
static float g_fftIm[WINDOW_SAMPLES];
static double g_hannSumSq = 1.0;                // sum(w^2), used for Parseval correction

static void dspInit() {
  const double twoPi = 6.283185307179586;
  double s2 = 0.0;
  for (uint16_t n = 0; n < WINDOW_SAMPLES; n++) {
    // Periodic Hann (denominator N) is the correct form for spectral analysis.
    double w = 0.5 * (1.0 - cos(twoPi * n / WINDOW_SAMPLES));
    g_hann[n] = (float)w;
    s2 += w * w;
  }
  g_hannSumSq = s2;
  for (uint16_t k = 0; k < WINDOW_SAMPLES / 2; k++) {
    g_cosTab[k] = (float)cos(twoPi * k / WINDOW_SAMPLES);
    g_sinTab[k] = (float)sin(twoPi * k / WINDOW_SAMPLES);
  }
}

// In-place iterative radix-2 decimation-in-time FFT (forward, unscaled).
static void fftInPlace(float* re, float* im) {
  const uint16_t N = WINDOW_SAMPLES;

  // Bit-reversal permutation.
  uint16_t j = 0;
  for (uint16_t i = 1; i < N; i++) {
    uint16_t bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      float tr = re[i]; re[i] = re[j]; re[j] = tr;
      float ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }

  // Butterflies.
  for (uint16_t len = 2; len <= N; len <<= 1) {
    const uint16_t half = len >> 1;
    const uint16_t step = N / len;          // index stride into the twiddle table
    for (uint16_t i = 0; i < N; i += len) {
      for (uint16_t k = 0; k < half; k++) {
        const float wr =  g_cosTab[k * step];
        const float wi = -g_sinTab[k * step];   // e^{-j*2*pi*k/len}
        const uint16_t a = i + k;
        const uint16_t b = a + half;
        const float tr = re[b] * wr - im[b] * wi;
        const float ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

// Computes all per-window features from WINDOW_SAMPLES accelerometer samples
// given in g (one axis, gravity/DC offset still included).
static void computeFeatures(const float* accel_g, WindowFeatures& out) {
  const uint16_t N = WINDOW_SAMPLES;

  // 1) Remove the mean. This removes gravity AND any static sensor offset;
  //    without it the DC bin would swamp the (tiny) vibration energy.
  double sum = 0.0;
  for (uint16_t i = 0; i < N; i++) sum += accel_g[i];
  const float mean_g = (float)(sum / N);

  // 2) Time-domain statistics on the mean-free signal (double accumulators:
  //    the 4th power loses precision quickly in float).
  double m2 = 0.0, m4 = 0.0;
  float peak_g = 0.0f;
  float min_g = 1e9f, max_g = -1e9f;
  for (uint16_t i = 0; i < N; i++) {
    const float d = accel_g[i] - mean_g;
    const double d2 = (double)d * d;
    m2 += d2;
    m4 += d2 * d2;
    const float a = fabsf(d);
    if (a > peak_g) peak_g = a;
    if (d < min_g) min_g = d;
    if (d > max_g) max_g = d;
    // Window + unit conversion (g -> m/s^2) for the FFT, done in the same pass.
    g_fftRe[i] = d * G_TO_MS2 * g_hann[i];
    g_fftIm[i] = 0.0f;
  }
  m2 /= N;
  m4 /= N;
  const float rms_g = (float)sqrt(m2);
  out.acc_rms_g  = rms_g;
  out.acc_peak_g = peak_g;
  out.acc_p2p_g  = max_g - min_g;
  if (m2 > 1e-12) {
    out.crest    = peak_g / rms_g;
    out.kurtosis = (float)(m4 / (m2 * m2));      // raw kurtosis: Gaussian = 3
  } else {
    out.crest    = NAN;
    out.kurtosis = NAN;
  }

  // 3) Velocity RMS from the spectrum.
  //    Parseval for a Hann-windowed record: mean-square of x ~= sum|X|^2 / (N * sum(w^2)).
  //    Single-sided spectrum -> factor 2 for 0 < k < N/2.
  //    Integration in the frequency domain: V = A / (2*pi*f), so each bin's
  //    mean-square is divided by (2*pi*f)^2 before summing.
  //    Summing power (not reading a single peak bin) makes the result immune
  //    to scalloping loss when a tone falls between bins.
  fftInPlace(g_fftRe, g_fftIm);

  const double binHz   = (double)SAMPLE_RATE_HZ / N;
  const uint16_t kLo   = (uint16_t)ceil(VEL_BAND_LO_HZ / binHz);
  const uint16_t kHi   = (uint16_t)floor(VEL_BAND_HI_HZ / binHz);
  const double scale   = 2.0 / ((double)N * g_hannSumSq);
  double velMeanSq     = 0.0;                         // (m/s)^2
  for (uint16_t k = kLo; k <= kHi && k < N / 2; k++) {
    const double p     = (double)g_fftRe[k] * g_fftRe[k] + (double)g_fftIm[k] * g_fftIm[k];
    const double omega = 6.283185307179586 * k * binHz;
    velMeanSq += (p * scale) / (omega * omega);
  }
  out.vel_rms_mm_s = (float)(sqrt(velMeanSq) * 1000.0);
}
// ---- DSP END

// ============================================================================
//  ACCELEROMETER (raw I2C) + SAMPLER TASK
// ============================================================================

constexpr uint8_t REG_SMPLRT_DIV   = 0x19;
constexpr uint8_t REG_CONFIG       = 0x1A;
constexpr uint8_t REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t REG_ACCEL_XOUT_H = 0x3B;
constexpr uint8_t REG_PWR_MGMT_1   = 0x6B;
constexpr uint8_t REG_WHO_AM_I     = 0x75;

static bool mpuWriteReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_I2C_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

static bool mpuReadReg(uint8_t reg, uint8_t& val) {
  Wire.beginTransmission(MPU_I2C_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_I2C_ADDR, (uint8_t)1) != 1) return false;
  val = (uint8_t)Wire.read();
  return true;
}

// Reads ONLY the selected axis (2 bytes) to keep each transaction short
// (~0.1 ms at 400 kHz), leaving plenty of margin inside the 1 ms period.
static bool mpuReadAxisRaw(int16_t& raw) {
  Wire.beginTransmission(MPU_I2C_ADDR);
  Wire.write((uint8_t)(REG_ACCEL_XOUT_H + 2 * (uint8_t)ACCEL_AXIS));
  if (Wire.endTransmission(false) != 0) return false;      // repeated start
  if (Wire.requestFrom((uint8_t)MPU_I2C_ADDR, (uint8_t)2) != 2) return false;
  const uint8_t hi = (uint8_t)Wire.read();
  const uint8_t lo = (uint8_t)Wire.read();
  raw = (int16_t)((hi << 8) | lo);
  return true;
}

// Returns true if the chip answered and accepted our configuration.
static bool mpuInit() {
  if (!mpuWriteReg(REG_PWR_MGMT_1, 0x80)) return false;     // device reset
  delay(100);                                               // datasheet: reset settles ~100 ms
  if (!mpuWriteReg(REG_PWR_MGMT_1, 0x01)) return false;     // wake, clock = gyro X PLL (more stable than internal RC)
  delay(10);
  bool ok = true;
  ok &= mpuWriteReg(REG_CONFIG, 0x01);          // DLPF_CFG=1: ~184 Hz accel low-pass, suppresses aliasing from >500 Hz vibration at 1 kHz sampling
  ok &= mpuWriteReg(REG_SMPLRT_DIV, 0);         // with DLPF on the base rate is 1 kHz, so divider 0 = 1 kHz (7 would give only 125 Hz)
  ok &= mpuWriteReg(REG_ACCEL_CONFIG, 0x10);    // AFS_SEL = 2 -> +-8 g
  uint8_t chk = 0;
  ok &= mpuReadReg(REG_ACCEL_CONFIG, chk);
  return ok && (chk == 0x10);
}

// ---- Double buffer shared between sampler task and loop() ------------------
static float    g_winBuf[2][WINDOW_SAMPLES];
static uint16_t g_winErr[2];       // failed I2C reads inside that window
static uint16_t g_winMissed[2];    // missed 1 ms slots inside that window
static QueueHandle_t g_winQueue;   // carries the index (0/1) of a completed buffer

static volatile uint32_t g_missedSamplesTotal = 0;   // slots the sampler could not serve on time
static volatile uint32_t g_i2cErrorsTotal     = 0;
static volatile uint32_t g_windowsDropped     = 0;   // completed windows loop() did not collect in time
static volatile bool     g_mpuInitOk          = false;

static void samplerTask(void*) {
  uint8_t  wIdx = 0;
  uint16_t wPos = 0;
  float    lastGood_g = 0.0f;
  uint16_t consecutiveFails = 0;

  TickType_t nextWake = xTaskGetTickCount();   // scheduled slot (RTOS ticks == ms)

  for (;;) {
    vTaskDelayUntil(&nextWake, 1);
    // If we woke later than the scheduled slot, those slots were missed.
    // Re-sync instead of "catching up" with a burst of reads, otherwise the
    // time axis of the window would be distorted. Missed slots are filled with
    // the last good value so the window still spans exactly 1024 ms.
    const TickType_t nowTick = xTaskGetTickCount();
    uint32_t late = (uint32_t)(nowTick - nextWake);
    if (late > 20) late = 20;                        // cap: never stall the window logic
    if (late > 0) {
      g_missedSamplesTotal += late;
      g_winMissed[wIdx] += late;
      nextWake = nowTick;
    }

    // Read the new sample (or note a failure).
    int16_t raw = 0;
    bool ok = mpuReadAxisRaw(raw);
    float sample_g;
    if (ok) {
      sample_g = (float)raw / ACCEL_LSB_PER_G;
      lastGood_g = sample_g;
      consecutiveFails = 0;
    } else {
      sample_g = lastGood_g;                          // hold value; window is flagged via error count
      g_winErr[wIdx]++;
      g_i2cErrorsTotal++;
      consecutiveFails++;
      // After half a second of nothing, try to re-initialise the chip once
      // (handles a brownout/re-plug). Blocks ~110 ms; counted as missed slots.
      if (consecutiveFails == 500) {
        g_mpuInitOk = mpuInit();
      }
    }

    // Push held values for missed slots, then the new sample.
    uint32_t toPush = 1 + late;
    while (toPush--) {
      g_winBuf[wIdx][wPos++] = (toPush == 0) ? sample_g : lastGood_g;
      if (wPos >= WINDOW_SAMPLES) {
        // Window complete: hand over to loop(). Queue length 1 => if loop()
        // has not collected the previous window, drop this one and reuse the
        // buffer (and count it) rather than corrupting data.
        const int8_t idxToSend = (int8_t)wIdx;
        if (xQueueSend(g_winQueue, &idxToSend, 0) == pdTRUE) {
          wIdx ^= 1;
        } else {
          g_windowsDropped++;
        }
        g_winErr[wIdx] = 0;
        g_winMissed[wIdx] = 0;
        wPos = 0;
      }
    }
  }
}

// ============================================================================
//  HALL / RPM
// ============================================================================

static portMUX_TYPE g_hallMux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t g_hallCount = 0;        // accepted pulses since last snapshot
static volatile int64_t  g_hallFirstUs = 0;      // timestamp of first pulse in the interval
static volatile int64_t  g_hallLastUs  = 0;      // timestamp of most recent pulse

void IRAM_ATTR hallIsr() {
  const int64_t now = esp_timer_get_time();
  portENTER_CRITICAL_ISR(&g_hallMux);
  if (g_hallCount == 0 || (now - g_hallLastUs) >= (int64_t)HALL_DEBOUNCE_US) {
    if (g_hallCount == 0) g_hallFirstUs = now;
    g_hallLastUs = now;
    g_hallCount++;
  }
  portEXIT_CRITICAL_ISR(&g_hallMux);
}

// Returns RPM for the interval since the previous call.
//   0 pulses -> 0 RPM (stopped), 1 pulse -> nan (cannot measure a period),
//   >=2 pulses -> (pulses-1) revolutions over the first-to-last pulse time,
//   which is more accurate than count / 1 s for slow shafts.
static float hallSnapshotRpm() {
  uint32_t count;
  int64_t first, last;
  portENTER_CRITICAL(&g_hallMux);
  count = g_hallCount;
  first = g_hallFirstUs;
  last  = g_hallLastUs;
  g_hallCount = 0;
  portEXIT_CRITICAL(&g_hallMux);

  if (count == 0) return 0.0f;
  if (count == 1 || last <= first) return NAN;
  const double revs = (double)(count - 1) / PULSES_PER_REV;
  const double sec  = (double)(last - first) / 1.0e6;
  return (float)(60.0 * revs / sec);
}

// ============================================================================
//  TEMPERATURE (DS18B20, asynchronous)
// ============================================================================

static OneWire           g_oneWire(PIN_ONEWIRE);
static DallasTemperature g_ds(&g_oneWire);
static DeviceAddress     g_dsAddr;
static bool              g_dsHaveAddr   = false;
static bool              g_dsConvActive = false;
static uint32_t          g_dsConvStartMs = 0;
static TempStatus        g_tempStatus   = TEMP_PENDING;
static float             g_tempC        = NAN;
static bool              g_dsFirstReadDone = false;

static void tempStartConversion() {
  if (!g_dsHaveAddr) {
    g_ds.begin();                                    // re-scan the bus (probe unplugged/re-plugged)
    g_dsHaveAddr = g_ds.getAddress(g_dsAddr, 0);
    if (g_dsHaveAddr) g_ds.setResolution(g_dsAddr, DS18B20_RESOLUTION_BITS);
  }
  g_ds.requestTemperatures();                        // returns immediately (setWaitForConversion(false))
  g_dsConvActive  = true;
  g_dsConvStartMs = millis();
}

// Called every loop(): never blocks for more than the ~ms of a scratchpad read.
static void tempService() {
  if (!g_dsConvActive) { tempStartConversion(); return; }
  if (millis() - g_dsConvStartMs < DS18B20_CONVERSION_MS) return;

  float t = DEVICE_DISCONNECTED_C;
  if (g_dsHaveAddr) t = g_ds.getTempC(g_dsAddr);
  g_dsConvActive = false;

  // 85.0 C is the DS18B20 power-on value: only trust it after a real reading.
  const bool powerOnValue = (t == 85.0f) && !g_dsFirstReadDone;
  if (t <= -126.0f || t > 125.0f) {                  // -127 = disconnected / CRC error
    g_tempStatus = TEMP_BAD;
    g_tempC = NAN;
    g_dsHaveAddr = false;                            // force a bus re-scan next time
  } else if (powerOnValue) {
    g_dsFirstReadDone = true;                        // discard once, keep PENDING/last state
  } else {
    g_tempStatus = TEMP_OK;
    g_tempC = t;
    g_dsFirstReadDone = true;
  }
  tempStartConversion();                             // immediately start the next one
}

// ============================================================================
//  SAFETY STATE MACHINE
// ============================================================================

static NodeState g_state = ST_OK;

static float   g_vibWarn_mm_s = VIB_WARN_MM_S;       // active thresholds (default or learned)
static float   g_vibCut_mm_s  = VIB_CUT_MM_S;
static bool    g_baselineValid = false;
static float   g_baseline_mm_s = NAN;

static uint8_t g_cutCount   = 0;                     // consecutive windows over the cut limit
static uint8_t g_faultCount = 0;                     // consecutive windows with a sensor fault
static uint8_t g_graceLeft  = 0;                     // windows of vibration-cut holdoff after 'o'

// Baseline learning
static bool    g_learning = false;
static uint8_t g_learnSkip = 0;
static uint8_t g_learnN = 0;
static double  g_learnSum = 0.0, g_learnSumSq = 0.0;

static void motorOff(const char* why) {
  const bool was = g_motorOn;
  ssrOff();
  if (was) infoPrintf("motor OFF (%s)", why);
}

static void learnAbort(const char* why) {
  if (g_learning) {
    g_learning = false;
    infoPrintf("baseline learning aborted: %s", why);
  }
}

static bool isLatched() { return g_state == ST_CUT || g_state == ST_FAULT; }

static void motorOnRequest() {
  if (isLatched()) {
    infoPrintf("motor ON refused: state %s is latched (send 'r' first)", STATE_NAMES[g_state]);
    return;
  }
  ssrOn();
  g_graceLeft = MOTOR_START_GRACE_WINDOWS;
  g_cutCount = 0;
  infoPrintf("motor ON");
}

static void resetLatch() {
  const NodeState old = g_state;
  g_state = ST_OK;
  g_cutCount = 0;
  g_faultCount = 0;
  learnAbort("reset");
  // Motor deliberately stays OFF: restarting must be a conscious 'o'.
  infoPrintf("reset: state %s -> OK, motor stays OFF", STATE_NAMES[old]);
}

static void startBaselineLearning() {
  if (!g_motorOn) { infoPrintf("baseline refused: motor is OFF (send 'o' first)"); return; }
  if (isLatched()) { infoPrintf("baseline refused: state %s is latched", STATE_NAMES[g_state]); return; }
  g_learning = true;
  g_learnSkip = 1;               // discard the window that was already in progress
  g_learnN = 0;
  g_learnSum = 0.0;
  g_learnSumSq = 0.0;
  infoPrintf("baseline learning started: %u windows, keep the motor at normal load", (unsigned)BASELINE_WINDOWS);
}

static void baselineAddWindow(float vel_mm_s) {
  if (g_learnSkip > 0) { g_learnSkip--; return; }
  g_learnSum += vel_mm_s;
  g_learnSumSq += (double)vel_mm_s * vel_mm_s;
  g_learnN++;
  if (g_learnN < BASELINE_WINDOWS) return;

  const double mean = g_learnSum / g_learnN;
  double var = g_learnSumSq / g_learnN - mean * mean;
  if (var < 0.0) var = 0.0;
  const double cv = (mean > 1e-6) ? sqrt(var) / mean : 0.0;
  float base = (float)mean;
  if (base < BASELINE_MIN_MM_S) base = BASELINE_MIN_MM_S;

  g_baseline_mm_s = base;
  g_baselineValid = true;
  g_vibWarn_mm_s = base * BASELINE_WARN_FACTOR;
  g_vibCut_mm_s  = base * BASELINE_CUT_FACTOR;
  g_learning = false;
  infoPrintf("BASELINE done: mean=%.3f mm/s cv=%.2f -> warn=%.3f cut=%.3f mm/s",
             (double)base, cv, (double)g_vibWarn_mm_s, (double)g_vibCut_mm_s);
  if (cv > 0.3) infoPrintf("warning: baseline unstable (cv>0.3); consider repeating with steady load");
}

// Evaluate one window. vib_mm_s / temp_c may be NaN (invalid).
static void safetyUpdate(float vib_mm_s, bool mpuBad, float temp_c, bool tempBad) {
  // --- sensor fault counting (3 consecutive bad windows => FAULT) ---
  if (mpuBad || tempBad) {
    if (g_faultCount < 255) g_faultCount++;
  } else {
    g_faultCount = 0;
  }

  const bool vibValid  = !mpuBad && !isnan(vib_mm_s);
  const bool tempValid = !tempBad && !isnan(temp_c);
  const bool vibCutActive = (g_graceLeft == 0);
  if (g_graceLeft > 0 && g_motorOn) g_graceLeft--;

  const bool vibCutNow = vibValid && vibCutActive && (vib_mm_s >= g_vibCut_mm_s);
  const bool tempCutNow = tempValid && (temp_c >= TEMP_CUT_C);
  const bool anyCutNow = vibCutNow || tempCutNow;
  const bool anyWarnNow = (vibValid && vib_mm_s >= g_vibWarn_mm_s) ||
                          (tempValid && temp_c >= TEMP_WARN_C) || anyCutNow;

  if (anyCutNow) { if (g_cutCount < 255) g_cutCount++; } else { g_cutCount = 0; }

  if (isLatched()) return;     // CUT / FAULT stay until 'r'

  if (g_faultCount >= FAULT_CONFIRM_WINDOWS) {
    g_state = ST_FAULT;
    motorOff(mpuBad ? "FAULT: accelerometer not responding" : "FAULT: temperature sensor failure");
    infoPrintf("state -> FAULT (latched, send 'r' after fixing the sensor)");
    learnAbort("fault");
  } else if (g_cutCount >= CUT_CONFIRM_WINDOWS) {
    g_state = ST_CUT;
    motorOff(tempCutNow ? "CUT: over-temperature" : "CUT: excessive vibration");
    infoPrintf("state -> CUT (latched, send 'r' to reset)");
    learnAbort("cut");
  } else if (anyWarnNow) {
    g_state = ST_WARN;
  } else {
    g_state = ST_OK;
  }
}

// ============================================================================
//  ADVISORY ML (teammate's twin-trained 5-class MLP)
// ============================================================================
// ADVISORY ONLY: this never changes the SSR, LEDs, buzzer or safety state.
// The network expects the same 7 features as the Python digital twin, in m/s^2
// and degC, computed on a MEAN-FREE signal (the twin has no gravity component).
#if ACUSENSE_TWIN_MODEL
static const char* const ML_CLASS_NAMES[NUM_CLASSES] = {
  "Healthy", "Imbalance", "Misalignment", "Early bearing fault", "Severe bearing fault"
};

static bool     g_mlTempStartSet = false;
static float    g_mlTempStart_c  = NAN;
static uint32_t g_mlRunWindows   = 0;

static void mlProcessWindow(const WindowFeatures& f, bool featuresValid, float temp_c) {
  // Run-time bookkeeping: "temperature rise" is measured from the start of the run.
  if (!g_motorOn) {
    g_mlTempStartSet = false;
    g_mlRunWindows = 0;
    return;                                   // the model learned running-machine behaviour
  }
  g_mlRunWindows++;
  if (!g_mlTempStartSet && !isnan(temp_c)) {
    g_mlTempStart_c = temp_c;
    g_mlTempStartSet = true;
  }
  if (!featuresValid || isnan(temp_c) || !g_mlTempStartSet) {
    infoPrintf("ML twin-model: no valid input this window");
    return;
  }

  float feat[NUM_FEATURES];
  feat[0] = f.acc_rms_g  * G_TO_MS2;          // vibration_rms_x          (m/s^2)
  feat[1] = f.acc_peak_g * G_TO_MS2;          // vibration_peak_x         (m/s^2)
  feat[2] = f.acc_p2p_g  * G_TO_MS2;          // vibration_peak_to_peak_x (m/s^2)
  feat[3] = f.crest;                          // crest_factor_x
  feat[4] = f.kurtosis;                       // kurtosis_x (raw, Gaussian = 3)
  feat[5] = temp_c;                           // final_temperature_c
  feat[6] = temp_c - g_mlTempStart_c;         // temperature_rise_c since run start
  for (int i = 0; i < NUM_FEATURES; i++) {
    if (isnan(feat[i]) || isinf(feat[i])) { infoPrintf("ML twin-model: invalid feature %d", i); return; }
  }

  float probs[NUM_CLASSES];
  AcuSense_Predict(feat, probs);
  int best = 0;
  for (int i = 1; i < NUM_CLASSES; i++) if (probs[i] > probs[best]) best = i;

  if ((g_mlRunWindows % ML_PRINT_EVERY_N_WINDOWS) != 0) return;   // keep the dashboard log readable
  const bool warm = (g_mlRunWindows * WINDOW_SAMPLES / SAMPLE_RATE_HZ) < (float)ML_WARMUP_S;
  infoPrintf("ML twin-model%s: %s p=%.2f (rms=%.2f m/s2 crest=%.2f kurt=%.2f dT=%.1f C) UNVALIDATED",
             warm ? " [WARMUP, ignore]" : "", ML_CLASS_NAMES[best], (double)probs[best],
             (double)feat[0], (double)feat[3], (double)feat[4], (double)feat[6]);
}
#endif

// ============================================================================
//  LEDs & BUZZER  (non-blocking patterns driven by millis())
// ============================================================================

static void indicatorsUpdate() {
  const uint32_t t = millis();
  bool green = false, yellow = false, red = false, buzz = false;

  switch (g_state) {
    case ST_OK:
      green = g_learning ? ((t / 250) % 2 == 0) : true;     // blink while learning baseline
      break;
    case ST_WARN:
      yellow = ((t / 250) % 2 == 0);                        // 2 Hz blink
      buzz = (t % 2000) < 80;                               // short beep every 2 s
      break;
    case ST_CUT:
      red = true;                                           // solid red
      buzz = ((t / 100) % 2 == 0);                          // fast beep
      break;
    case ST_FAULT:
      red = ((t / 125) % 2 == 0);                           // fast red blink
      yellow = true;                                        // + solid yellow = sensor problem
      buzz = ((t / 100) % 2 == 0);
      break;
  }
  digitalWrite(PIN_LED_GREEN,  green  ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, yellow ? HIGH : LOW);
  digitalWrite(PIN_LED_RED,    red    ? HIGH : LOW);
  const bool buzzOn = BUZZER_ENABLED && buzz;
  digitalWrite(PIN_BUZZER, buzzOn ? BUZZER_ON_LEVEL : (uint8_t)!BUZZER_ON_LEVEL);
}

// ============================================================================
//  WINDOW PROCESSING + OUTPUT
// ============================================================================

static uint32_t g_windowCounter = 0;

static void printDataLine(const WindowFeatures& f, bool featuresValid, float temp_c, float rpm) {
  char vib[16], arms[16], apk[16], crest[16], kurt[16], temp[16], rpmS[16];
  fmtFloat(vib,   sizeof(vib),   featuresValid ? f.vel_rms_mm_s : NAN, 3);
  fmtFloat(arms,  sizeof(arms),  featuresValid ? f.acc_rms_g    : NAN, 4);
  fmtFloat(apk,   sizeof(apk),   featuresValid ? f.acc_peak_g   : NAN, 4);
  fmtFloat(crest, sizeof(crest), featuresValid ? f.crest        : NAN, 3);
  fmtFloat(kurt,  sizeof(kurt),  featuresValid ? f.kurtosis     : NAN, 3);
  fmtFloat(temp,  sizeof(temp),  temp_c, 2);
  fmtFloat(rpmS,  sizeof(rpmS),  rpm, 1);

  char line[160];
  const int n = snprintf(line, sizeof(line), "%lu,%s,%s,%s,%s,%s,%s,%s,%s,%d\n",
                         (unsigned long)millis(), vib, arms, apk, crest, kurt, temp, rpmS,
                         STATE_NAMES[g_state], g_motorOn ? 1 : 0);
  if (n > 0) Serial.write((const uint8_t*)line, (size_t)min(n, (int)sizeof(line) - 1));
}

static void processWindow(int8_t bufIdx) {
  // Copy first (microseconds) so the sampler can never overwrite what we use.
  static float work_g[WINDOW_SAMPLES];
  memcpy(work_g, g_winBuf[bufIdx], sizeof(work_g));
  const uint16_t err    = g_winErr[bufIdx];
  const uint16_t missed = g_winMissed[bufIdx];

  g_windowCounter++;
  const bool mpuBad = (err >= MPU_ERR_PER_WINDOW_LIMIT);

  WindowFeatures f = { NAN, NAN, NAN, NAN, NAN, NAN };
  if (!mpuBad) computeFeatures(work_g, f);

  const float rpm = hallSnapshotRpm();
  const bool  tempBad = (g_tempStatus == TEMP_BAD);
  const float temp_c  = (g_tempStatus == TEMP_OK) ? g_tempC : NAN;

  if (missed > 0 || err > 0) {
    infoPrintf("window %lu: missed_slots=%u i2c_errors=%u", (unsigned long)g_windowCounter,
               (unsigned)missed, (unsigned)err);
  }

  // Baseline learning uses the vibration of valid windows only.
  if (g_learning) {
    if (!g_motorOn) learnAbort("motor stopped");
    else if (mpuBad || isnan(f.vel_rms_mm_s)) learnAbort("invalid vibration window");
    else if (!isLatched()) baselineAddWindow(f.vel_rms_mm_s);
  }

  safetyUpdate(mpuBad ? NAN : f.vel_rms_mm_s, mpuBad, temp_c, tempBad);
  printDataLine(f, !mpuBad, temp_c, rpm);
#if ACUSENSE_TWIN_MODEL
  mlProcessWindow(f, !mpuBad, temp_c);          // advisory only, after the safety decision
#endif
}

// ============================================================================
//  SELF-TEST
// ============================================================================
#if ACUSENSE_SELFTEST
// Feeds a synthetic 50 Hz, 10 m/s^2-peak sine (plus 1 g of "gravity" to prove
// the mean removal works) through the SAME computeFeatures() used live.
// Analytical result: v_peak = 10 / (2*pi*50) = 31.83 mm/s, v_rms = 22.51 mm/s.
static void runSelfTest() {
  static float synth_g[WINDOW_SAMPLES];
  const float amp_ms2 = 10.0f;
  const float freq_hz = 50.0f;
  const float dc_g    = 1.0f;
  for (uint16_t i = 0; i < WINDOW_SAMPLES; i++) {
    synth_g[i] = dc_g + (amp_ms2 / G_TO_MS2) * sinf(6.2831853f * freq_hz * i / SAMPLE_RATE_HZ);
  }
  WindowFeatures f;
  computeFeatures(synth_g, f);

  const float expected_mm_s = 22.5f;
  const float err_pct = 100.0f * (f.vel_rms_mm_s - expected_mm_s) / expected_mm_s;
  infoPrintf("SELFTEST 50 Hz sine, 10 m/s2 peak: vel_rms=%.3f mm/s (expected %.1f), vel_peak=%.3f mm/s",
             (double)f.vel_rms_mm_s, (double)expected_mm_s, (double)(f.vel_rms_mm_s * 1.41421356f));
  infoPrintf("SELFTEST acc_rms=%.4f g (exp 0.7211) acc_peak=%.4f g (exp 1.0197) crest=%.3f (exp 1.414) kurt=%.3f (exp 1.5)",
             (double)f.acc_rms_g, (double)f.acc_peak_g, (double)f.crest, (double)f.kurtosis);
  infoPrintf("SELFTEST error=%.2f %% -> %s (limit 3 %%)", (double)err_pct,
             (fabsf(err_pct) <= 3.0f) ? "PASS" : "FAIL");
}
#endif

// ============================================================================
//  COMMANDS
// ============================================================================

static void printStatus() {
  char base[16];
  fmtFloat(base, sizeof(base), g_baselineValid ? g_baseline_mm_s : NAN, 3);
  infoPrintf("STATUS state=%s motor=%d axis=%c uptime_s=%lu windows=%lu", STATE_NAMES[g_state],
             g_motorOn ? 1 : 0, "XYZ"[ACCEL_AXIS], (unsigned long)(millis() / 1000),
             (unsigned long)g_windowCounter);
  infoPrintf("STATUS vib_warn=%.3f vib_cut=%.3f mm/s temp_warn=%.1f temp_cut=%.1f C baseline=%s mm/s learning=%d",
             (double)g_vibWarn_mm_s, (double)g_vibCut_mm_s, (double)TEMP_WARN_C, (double)TEMP_CUT_C,
             base, g_learning ? 1 : 0);
  infoPrintf("STATUS missed_samples=%lu i2c_errors=%lu windows_dropped=%lu mpu_init_ok=%d temp_status=%d",
             (unsigned long)g_missedSamplesTotal, (unsigned long)g_i2cErrorsTotal,
             (unsigned long)g_windowsDropped, g_mpuInitOk ? 1 : 0, (int)g_tempStatus);
}

static void handleCommand(char c) {
  switch (c) {
    case 'o': case 'O': motorOnRequest(); break;
    case 'x': case 'X': learnAbort("motor off command"); ssrOff(); infoPrintf("motor OFF (command)"); break;
    case 'b': case 'B': startBaselineLearning(); break;
    case 'r': case 'R': resetLatch(); break;
    case 's': case 'S': printStatus(); break;
    case '\r': case '\n': case ' ': case '\t': break;      // ignore line endings/whitespace
    default: infoPrintf("unknown command 0x%02X", (unsigned)(uint8_t)c); break;
  }
}

// ============================================================================
//  SETUP / LOOP
// ============================================================================

void setup() {
  // FIRST thing: make sure the SSR is released, before anything else can fail.
  ssrOff();

  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_LED_GREEN, LOW);
  digitalWrite(PIN_LED_YELLOW, LOW);
  digitalWrite(PIN_LED_RED, LOW);
  digitalWrite(PIN_BUZZER, !BUZZER_ON_LEVEL);

  Serial.begin(SERIAL_BAUD);
#if ARDUINO_USB_CDC_ON_BOOT
  // Native USB: never stall loop() when no PC is attached or the PC is slow.
  Serial.setTxTimeoutMs(0);
#endif
  delay(300);   // let the host enumerate; setup() may block, loop() may not

  dspInit();

  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(I2C_CLOCK_HZ);
  Wire.setTimeOut(5);                 // ms; a hung bus must not freeze the sampler
  g_mpuInitOk = mpuInit();

  g_ds.begin();
  g_ds.setWaitForConversion(false);   // async mode: requestTemperatures() returns at once
  g_dsHaveAddr = g_ds.getAddress(g_dsAddr, 0);
  if (g_dsHaveAddr) g_ds.setResolution(g_dsAddr, DS18B20_RESOLUTION_BITS);

  pinMode(PIN_HALL, INPUT_PULLUP);    // module has its own driver; pull-up keeps an unplugged input quiet
  attachInterrupt(digitalPinToInterrupt(PIN_HALL), hallIsr, FALLING);

  g_winQueue = xQueueCreate(1, sizeof(int8_t));
  // Priority 5 (> loop task's 1) so 1 kHz sampling preempts serial/FFT work.
  xTaskCreatePinnedToCore(samplerTask, "sampler", 4096, nullptr, 5, nullptr, 1);

  Serial.print("ms,vib_mm_s,acc_rms_g,acc_peak_g,crest,kurtosis,temp_c,rpm,state,motor\n");
  infoPrintf("AcuSense node v2 boot. NOT a safety-rated system. SSR OFF.");
  infoPrintf("mpu_init=%s ds18b20=%s axis=%c window=%u samples", g_mpuInitOk ? "ok" : "FAILED",
             g_dsHaveAddr ? "found" : "NOT FOUND", "XYZ"[ACCEL_AXIS], (unsigned)WINDOW_SAMPLES);
#if ACUSENSE_SELFTEST
  runSelfTest();
#endif
}

void loop() {
  // 1) Commands from the laptop.
  while (Serial.available() > 0) handleCommand((char)Serial.read());

  // 2) Temperature conversion state machine (non-blocking).
  tempService();

  // 3) A completed vibration window?
  static uint32_t lastWindowMs = millis();
  int8_t idx;
  if (xQueueReceive(g_winQueue, &idx, 0) == pdTRUE) {
    lastWindowMs = millis();
    processWindow(idx);
  }
  // Watchdog: no window for 3 s means the sampler stalled -> fail safe.
  if (!isLatched() && (millis() - lastWindowMs) > 3000UL) {
    g_state = ST_FAULT;
    motorOff("FAULT: no vibration data");
    infoPrintf("state -> FAULT (sampler stalled, send 'r' after checking)");
    learnAbort("fault");
  }

  // 4) LEDs / buzzer.
  indicatorsUpdate();

  delay(2);   // yields CPU; well under the 10 ms limit
}
