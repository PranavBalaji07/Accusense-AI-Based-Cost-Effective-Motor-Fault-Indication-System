# AcuSense – low-cost condition-monitoring node (student prototype)

ESP32-S3 node that measures vibration (MPU6050), temperature (DS18B20) and RPM (Hall),
applies local safety rules (it can open a solid-state relay) and streams one CSV line per
window over USB. A Python/Tkinter dashboard runs an ML model on those lines and shows
**No fault / Bearing fault / Overheating**.
Yotutbe Link: https://www.youtube.com/watch?v=GCtqucjKgm0&t=96s
Google Drive Link : https://drive.google.com/drive/folders/1jTgE6i6YhtOvL7C7clA1WwjiXJKafYvS


> **Student prototype – NOT a safety-rated system.** It is not certified to any standard.
> The mains-rated hardware e-stop is the only real protection. All thresholds are
> placeholders until you tune them on your rig. The ML model is advisory.

## Files

```
acusense_node_v2/acusense_node_v2.ino   firmware (Arduino IDE sketch; folder name must match)
acusense_common.py                      parser, velocity reference, bundle helpers (shared, no GUI)
train_model.py                          trains acusense_model.joblib from the Kaggle CSV (+ your rig logs)
ring_spinning_ai_dashboard.py           Tkinter dashboard (live + manual)
fake_node.py                            ESP32 emulator for testing without hardware
tests/                                  pytest: parser, velocity algorithm, model bundle, auto-cut
requirements.txt
```

## Assumptions

1. Pins are exactly as specified; the buzzer is **active-high** (change `BUZZER_ON_LEVEL` if not).
2. "Window" = 1024 samples at 1 kHz = **1.024 s**, so a data line appears every ~1.02 s ("one per second").
3. *Confirm 2 windows before CUT, 3 before FAULT* is implemented as: CUT needs 2 consecutive
   windows over a cut limit; FAULT needs 3 consecutive windows with a sensor failure.
4. WARN is **not** latched (returns to OK when the condition clears). CUT and FAULT latch until `r`.
   `r` leaves the motor OFF; you must send `o` again.
5. Extra safety behaviour I added (all named constants at the top of the sketch):
   * `MOTOR_START_GRACE_WINDOWS = 2` – the *vibration* cut check is suspended for 2 windows after `o`
     (start-up transients). Temperature is still checked. Set to 0 to disable.
   * `BASELINE_MIN_MM_S = 0.5` – learned baseline is never below this (avoids noise-level thresholds).
   * `o` is refused while CUT/FAULT is latched; `b` is refused if the motor is off or latched.
   * Temperature faults: reading −127 °C (or out of range) counts as a sensor fault window.
6. Learned baseline thresholds live in RAM only (no Preferences/NVS – only the three allowed libraries).
   After a reboot the placeholder constants are active again.
7. The serial header is printed **once at boot**. If you open the port later the header is simply missing –
   the dashboard does not need it (fixed column order).
8. Dataset column names are not assumed: `train_model.py` prints what it finds and auto-detects.
   It also *assumes* (and prints that it assumes) vibration = mm/s and temperature = °C.
9. Class ids: 0 = No fault, 1 = Bearing fault, 2 = Overheating.
10. The dashboard only predicts while the motor is ON (a stopped machine is outside what the model learned).

## Wiring

| Part | Part pin | ESP32-S3 | Notes |
|---|---|---|---|
| MPU6050 (GY-521) | VCC / GND | 3V3 / GND | |
| | SDA | **GPIO8** | I²C 400 kHz |
| | SCL | **GPIO9** | |
| | AD0 | GND | address 0x68 |
| DS18B20 probe | red / black | 3V3 / GND | |
| | yellow (data) | **GPIO4** | **4.7 kΩ pull-up to 3V3** |
| Hall module | VCC / GND | 3V3 / GND | |
| | D0 | **GPIO5** | falling edge = 1 pulse/rev |
| SSR board (LOW-level trigger) | VCC / GND | per board (3V3 or 5V – check your board) | |
| | IN1 | **GPIO10** | OFF = pin released (input), ON = driven LOW |
| Green LED | anode via 220 Ω | **GPIO11** | cathode → GND |
| Yellow LED | anode via 220 Ω | **GPIO12** | cathode → GND |
| Red LED | anode via 220 Ω | **GPIO13** | cathode → GND |
| Active buzzer | + | **GPIO15** | − → GND (use a transistor if it draws > ~10 mA) |
| E-stop | – | – | mains-rated, in series with the motor supply, **hardware only** |

Mains wiring must be done by a qualified person, inside an enclosure, with the e-stop in the
mains path. Confirm the SSR board really has an input pull-up (relay stays OFF with the ESP32
unplugged) **before** connecting a motor – see the bench checklist.

## Arduino IDE settings

* Board package: **esp32 by Espressif, version 3.x**
* Libraries (Library Manager): **OneWire** (Paul Stoffregen), **DallasTemperature** (Miles Burton). `Wire` is built in.
* Tools menu:

| Setting | Value |
|---|---|
| Board | **ESP32S3 Dev Module** |
| PSRAM | **OPI PSRAM** (N16R8) |
| Flash Size | **16MB (128Mb)** |
| Partition Scheme | 16MB Flash (e.g. "16M Flash (3MB APP/9.9MB FATFS)") |
| USB CDC On Boot | **Enabled** |
| USB Mode | Hardware CDC and JTAG |
| Port | the COM port that appears for the **USB** (not UART) connector |
| Core Debug Level | None |

Open `acusense_node_v2/acusense_node_v2.ino`. To run the DSP self-test set
`#define ACUSENSE_SELFTEST 1`, upload, and read the `# SELFTEST ...` lines (expect `PASS`,
velocity RMS 22.5 mm/s ±3 %). The reference implementation in Python is tested with
`tests/test_velocity.py`.

## Run order

```powershell
cd acusense
py -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
pip install pytest                      # only for the tests

# 1. tests (no hardware)
python -m pytest -q

# 2. train (download the Kaggle CSV yourself; names are auto-detected and printed)
python train_model.py --csv data\industrial_iot.csv
#    overrides if detection is wrong:
#    python train_model.py --csv X.csv --vib-col "..." --temp-col "..." --label-col "..."

# 3. try the dashboard without hardware
python fake_node.py --scenario normal            # terminal 1  (TCP 127.0.0.1:7777)
python ring_spinning_ai_dashboard.py             # terminal 2  -> choose socket://127.0.0.1:7777 -> Connect
#    other scenarios: python fake_node.py --scenario bearing | overheating | sensor

# 4. real hardware: flash the sketch, close Arduino Serial Monitor, then
python ring_spinning_ai_dashboard.py             # choose the COM port -> Connect

# 5. collect rig data and retrain
#    Dashboard: choose label (healthy / bearing_fault / overheating / other) -> Record ... Stop.
#    Files land in recordings\acusense_rec_<time>_<label>.csv
python train_model.py --csv data\industrial_iot.csv --extra-csv recordings\*.csv
```

`fake_node.py` options: `--scenario normal|bearing|overheating|sensor`, `--tcp PORT`,
`--port COM11` (one end of a com0com virtual pair), `--stdout`, `--motor-on`, `--ramp-s 90`.
Like the real node it starts with the motor **OFF** – press *Motor ON* in the dashboard.
A client can also switch the scenario live by sending `1`..`4` (fake-only commands, e.g. via `socket`/`telnet`).

### Serial protocol

```
ms,vib_mm_s,acc_rms_g,acc_peak_g,crest,kurtosis,temp_c,rpm,state,motor     <- header, once
123456,2.345,0.0712,0.2210,3.104,3.412,41.25,1480.3,OK,1                    <- data, ~1 per second
# anything starting with '#' is info/debug, never a data line
```

Invalid values are printed as `nan`. Commands (single char): `o` motor on, `x` motor off,
`b` learn baseline (10 windows, motor ON), `r` reset latch, `s` status.

## Known limits

* **MPU6050 bandwidth.** Usable bandwidth is about 500 Hz. With the DLPF off the accelerometer
  is specified at ≈260 Hz (−3 dB) and sampled at 1 kHz, so content above 500 Hz **aliases** into the
  10–490 Hz band, and velocity between ~260 and 490 Hz is under-read. This is a screening tool for
  low-frequency faults (imbalance, misalignment, looseness), not a full bearing-defect analyser.
* **Noise floor.** From the datasheet noise density (~400 µg/√Hz) I estimate roughly 0.2 mm/s of
  velocity noise in the 10–490 Hz band (my estimate, not a measurement). Mount the sensor rigidly on the bearing housing.
* **Sampling.** The sampler uses a 1 ms RTOS tick with polling (no FIFO / data-ready interrupt), so a
  sample can occasionally be duplicated or skipped by sub-millisecond jitter. Missed 1 ms slots and I²C
  errors are counted and reported (`s`, and `#` lines when a window is affected).
* **DS18B20.** 1-Wire bit-banging briefly disables interrupts; 12-bit conversion takes ~750 ms, so
  temperature updates about once per second and lags the real value.
* **ISO 10816.** "ISO 10816 style" only describes the 10–1000 Hz velocity RMS idea. No claim of
  compliance, no machine-class thresholds are built in.
* **Model.** The Kaggle dataset describes a *different machine* (and may be synthetic – the trainer
  warns when test accuracy > 99 %). Treat its predictions on your rig as meaningless until you retrain
  with your own labelled recordings (`--extra-csv`). The ML alarm is advisory; the ESP32 thresholds are
  independent of the laptop and keep working if the PC disconnects.
* **Auto-cut on ML alarm** is off by default and only sends `x` over USB. It is not a protective function.
* The learned baseline is not stored across reboots.

## Bench-test checklist

1. **Power off, no motor connected.** Check wiring against the table; measure 3V3 and GND; confirm the 4.7 kΩ pull-up on GPIO4.
2. Flash the sketch with `ACUSENSE_SELFTEST 1`. Open the serial monitor at 115200: the header, `# ... boot` and `# SELFTEST ... PASS` (error ≤ 3 %) must appear. Set the flag back to 0 and re-flash.
3. **SSR default state:** with a multimeter or a lamp on the SSR *output*, press reset/unplug-replug USB several times. The relay must be **OFF** at every boot. If it ever pulses, your SSR input lacks a pull-up – fix before going further.
4. Run `python -m pytest -q` – all tests must pass.
5. `python fake_node.py` + dashboard: connect to `socket://127.0.0.1:7777`, press Motor ON, check live numbers, plot, probabilities, banner (should be hidden with a 2-feature model), and the Record button writes a CSV.
6. Dashboard on the real COM port: lines arrive about once per second, `temp_c` is plausible, `rpm` is 0 with the motor off, `state=OK`, and no `# window ... missed_slots` messages appear in steady state.
7. Press `s` (Query status): `missed_samples`, `i2c_errors`, `windows_dropped` should be 0 or very small.
8. **Accelerometer:** hold the sensor still – `vib_mm_s` is near the noise floor (~0.2–0.5 mm/s). Tap the rig – values spike and return. Check that `acc_peak_g` and `crest` rise with taps.
9. **Axis & orientation:** rotate/mount the sensor so the chosen axis (`ACCEL_AXIS`) points at the bearing housing; confirm that axis responds most.
10. **RPM:** spin the shaft by hand (no power): rpm appears and matches a phone-camera or tachometer estimate within a few %. Check `PULSES_PER_REV`.
11. **Temperature:** warm the probe in your hand/warm water: `temp_c` rises; compare with a reference thermometer.
12. **Sensor fault:** unplug the DS18B20 – after 3 windows the state is `FAULT` (red blink + yellow, fast buzzer), SSR OFF, `temp_c` shows `nan`. Re-plug, send `r`: state returns to `OK`, motor stays OFF. Repeat by unplugging the MPU6050 (SDA/SCL).
13. **Motor ON/OFF** with a harmless load first (lamp on the SSR output): `o` turns it on, `x` turns it off, `o` is refused while latched.
14. **Temperature cut:** temporarily lower `TEMP_WARN_C`/`TEMP_CUT_C` (or warm the probe) and confirm WARN (yellow blink, short beep), then CUT after 2 windows (red solid, fast beep, SSR OFF, latched until `r`).
15. **Vibration cut:** with the real motor at its normal speed and the hardware e-stop within reach, run for a few minutes, then press **Learn baseline**: wait for `# BASELINE done`. Check the printed warn/cut values are sensible. Add an unbalance (e.g. a small mass on the rotor) and confirm WARN then CUT.
16. **Hardware e-stop:** press it with the motor running – power must drop regardless of the software.
17. **Laptop independence:** unplug the USB cable (power the board separately) while a fault is forced – the node must still cut.
18. **Recording & retraining:** record several minutes each of *healthy*, then a *fault* condition you can induce safely, with correct labels; run `train_model.py --extra-csv ...`; load the new model in the dashboard and check that predictions match the condition.
19. **Tune the constants** (`TEMP_*`, `VIB_*`, `MOTOR_START_GRACE_WINDOWS`) from your measurements and note them in your report.
