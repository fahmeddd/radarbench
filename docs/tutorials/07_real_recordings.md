# Tutorial 7: reading a real recording (AERIS-10, TI, WAV)

!!! danger "Alpha"
    16 of 24 device readers have not yet read a real file from their radar (so far the MIT coffee-can readers, the TI DCA1000, MATLAB, CARRADA and RadarScenes readers have), so don't trust their numbers yet. Check range *and* velocity, including its sign, on a known target before relying on one. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/07_real_recordings.ipynb)

**What you will learn:** what a radar recording actually contains; why the
library must know the radar's waveform to make sense of it; and how to open
three very different recordings — an AERIS-10 USB capture, a TI mmWave
DCA1000 `adc_data.bin`, and a CW Doppler module's WAV file — and check range
and **velocity** against a known target.

**Before this:** [Tutorial 1](01_first_frame.md)–[2](02_range_doppler_cfar.md).

**Just want to see your recording?** `radarbench view adc_data_Raw_0.bin` opens it, finds the moving objects and shows them, without any
code ([what it shows](../devices.md#see-a-recording-with-one-command)). This tutorial explains what happens on the way.

---

## 1. A recording is just numbers

A file from a radar holds numbers, and nothing in those numbers says "metres"
or "metres per second". To turn them into range and velocity you need to know
**how the radar transmitted**: carrier frequency, chirp slope or pulse width,
sample rate, how many chirps per frame, and how the bytes are laid out. Get
one of these wrong and every detection lands at the wrong place — silently.

!!! tip blip "Blip's key idea"
    Ping! A recording is just numbers; the waveform is the dictionary that turns
    them into metres and metres per second. Copy it from the radar's own
    configuration, never from memory.

Radars also hand you data at different stages of processing. RadarBench calls
these **kinds**:

| kind | each frame holds | example |
|---|---|---|
| `raw` | ADC samples `(antennas, chirps, samples)` | TI DCA1000, CW audio |
| `rd` | a range-Doppler map the radar already computed | AERIS-10 |
| `points` | detections as a point cloud | TI UART demo, nuScenes |
| `tracks` | tracked objects | some automotive radars |
| `speed` | speed readouts | OPS241, CW speed meters |

A **device adapter** turns one product's files into `Frame` objects of the
right kind, with the waveform attached, so the pipeline, CFAR, tracker and
Studio all work unchanged. The full list is in [Supported radars](../devices.md).

```python
import numpy as np
import radarbench as rb
from radarbench.devices import list_devices, open_recording

for name, kind, description in list_devices():
    print(f"{name:20s} {kind:7s} {description[:60]}")
```

```text
acconeer-a121        raw     Acconeer A121 pulsed coherent radar, Exploration Tool .h5 re
adi-phaser           raw     Analog Devices CN0566 Phaser (Pluto) FMCW range-Doppler data
aeris10              rd      AERIS-10 / PLFM_RADAR USB capture (.bin) or GUI recording (.
asterix              points  ASTERIX category 048 detections and 062 tracks (plain file o
coffeecan-doppler    raw     MIT coffee-can radar, Doppler mode WAV
coffeecan-ranging    raw     MIT coffee-can radar, ranging/SAR mode stereo WAV
csv-detections       points  Generic CSV detection list (range, velocity, angle, SNR per
cw-audio             raw     CW Doppler module (HB100, CDM324, I/Q modules) via sound car
cw-audio-speed       speed   CW Doppler module (HB100, CDM324, I/Q modules) via sound car
infineon-bgt60       raw     Infineon XENSIV BGT60 60 GHz FMCW frames (.npy/.npz, SDK lay
infineon-bgt60-fifo  raw     Infineon XENSIV BGT60 raw FIFO dump (.bin, uint16 or packed
matlab               raw     MATLAB .mat raw data (radar data cube), or a file written by
npy_maps             rd      Range-Doppler / range-angle(-Doppler) .npy map datasets (CAR
nuscenes_radar       points  nuScenes radar point clouds (binary .pcd, Continental ARS 40
omnipresense-ops     speed   OmniPreSense OPS241/242/243 serial output log (plain or JSON
oxford-radar         rd      Oxford Radar RobotCar polar scan PNG (Navtech CTS350-X, rang
radarbench           raw     radarbench native recording (.orad.npz): any frame kind + ex
radarscenes          points  RadarScenes radar_data.h5 (4 sensors, per-scan detections wi
radarsimpy           raw     RadarSimPy simulation saved by RadarBench (.rsim.npz)
raw-binary           raw     Generic flat binary ADC file (you describe the layout)
rosbag2              points  ROS 2 bag (.db3 sqlite3 or .mcap): PointCloud2, radar_msgs R
sigmf                raw     SigMF IQ recording from any SDR radar (Pluto, USRP, HackRF,
ti-dca1000           raw     TI mmWave DCA1000 raw ADC capture (adc_data.bin) + chirp .cf
ti-uart              points  TI mmWave demo UART output (TLV byte stream: points, side in
vod_radar            points  View-of-Delft 3+1D radar point clouds (radar*/.../*.bin, flo
```

**Honest status:** every adapter was written from the vendor's published
format documentation and tested with simulated files in that format. None has
yet been checked against a recording from real hardware
(`hardware_verified = False`). So the rule for your first real file is
always: **put a target at a known, measured distance (a corner reflector, a
person standing still on a taped mark, a car moving at a known speed) and
check range *and* velocity, including the sign, before trusting anything
else.**

!!! tip blip "Blip's warning"
    Check the velocity *sign* on your first known target, not just its size. A
    flipped sign looks perfectly sensible in every picture, which is exactly what
    makes it sneaky.

Below, each recording is synthesised in the device's own byte format with a
target whose truth we know, then read back through the adapter exactly as you
would read a real file. That is the same "known target" check.

Tip: several adapters can match the same file extension (all `.wav` files, for
instance), so always name the adapter with `device="..."`.

---

## 2. AERIS-10: a radar that does its own processing

[AERIS-10](https://github.com/NawfalMotii79/PLFM_RADAR) is an open-source
10.5 GHz pulsed radar. Its FPGA does the range and Doppler FFTs and its own
CFAR, and streams finished **64 × 32 range-Doppler frames** over USB as
11-byte packets (`0xAA`, range I/Q, Doppler I/Q, flags, `0x55`).

Two details matter:

- **Staggered PRF.** Each frame is two sub-frames of 16 chirps, one with
  167 µs between pulses and one with 175 µs. Each sub-frame alone can only
  measure speeds up to `λ/(4·PRI)` ≈ 43 m/s; faster targets fold. Because the
  two fold *differently*, the pair together pins down the true speed (like two
  clocks with different periods; see theory section 15).
- **Sign convention.** AERIS-10 calls approaching speeds positive; RadarBench
  calls *receding* speeds positive. The adapter converts. Whether the real
  hardware's receiver mirrors the spectrum has not been confirmed on a real
  unit, so the adapter has a `doppler_sign` setting — check it with a target
  moving away.

To make a capture we model what the FPGA does to the echo of one target at
920 m receding at 55 m/s (faster than one sub-frame can measure): 32 chirps,
a 16-point Hamming-windowed Doppler FFT per sub-frame, and the CFAR flag on
the peak. Then `aeris10.build_stream` packs it into the exact USB bytes.

```python
from radarbench import aeris10 as ae

R_TRUE, V_TRUE = 920.0, 55.0          # m, m/s (RadarBench convention: + = moving away)

def fpga_frame(r, v, noise=2.0, seed=0):
    """One frame as the AERIS-10 FPGA would compute it for a target at range r, speed v."""
    rng = np.random.default_rng(seed)
    f_d = -2 * v * ae.FC / ae.C                         # receding -> negative Doppler
    r_bin = round(2 * r / ae.C * ae.FS_DDC / ae.DECIMATION)  # which of the 64 range bins
    chirps = np.zeros((32, 64), complex)
    for k in range(32):                                  # 16 chirps at 167 us, then 16 at 175 us
        t = k * ae.PRI_LONG if k < 16 else 16 * ae.PRI_LONG + (k - 16) * ae.PRI_SHORT
        chirps[k, r_bin] = 1000 * np.exp(2j * np.pi * f_d * t)
    chirps += noise * (rng.standard_normal(chirps.shape) + 1j * rng.standard_normal(chirps.shape))
    doppler = np.zeros((64, 32), complex)
    flags = np.zeros((64, 32), bool)
    for sub, pri in ((0, ae.PRI_LONG), (1, ae.PRI_SHORT)):
        spec = np.fft.fft(chirps[16 * sub:16 * sub + 16] * np.hamming(16)[:, None], axis=0).T
        doppler[:, 16 * sub:16 * sub + 16] = np.round(spec / 8)
        flags[r_bin, 16 * sub + int(round(f_d * 16 * pri)) % 16] = True   # the FPGA's CFAR flag
    return ae.Aeris10Frame(doppler, np.zeros_like(doppler), flags)

with open("capture.bin", "wb") as f:
    for k in range(3):
        f.write(ae.build_stream(fpga_frame(R_TRUE, V_TRUE, seed=k)))
print(f"capture.bin: {3 * 64 * 32} packets of 11 bytes")
```

```text
capture.bin: 6144 packets of 11 bytes
```

Now read it as if it came from the radar:

```python
for frame in open_recording("capture.bin", device="aeris10"):
    print(f"frame {frame.meta['frame_number']}: kind rd, map {frame.rd.shape} (Doppler x range), "
          f"one sub-frame covers +/-{frame.rd_axes['velocity'].max():.0f} m/s")
    for det in frame.detections:
        print(f"   detection: range {det.range:.0f} m, velocity {det.velocity:.2f} m/s "
              f"(truth {R_TRUE:.0f} m, {V_TRUE:.2f} m/s)")
        assert abs(det.range - R_TRUE) < ae.RANGE_BIN_M          # range bins are 24 m wide
        assert abs(det.velocity - V_TRUE) < 1.0                  # unwrapped from the two PRIs
```

```text
frame 0: kind rd, map (16, 64) (Doppler x range), one sub-frame covers +/-43 m/s
   detection: range 923 m, velocity 55.00 m/s (truth 920 m, 55.00 m/s)
frame 1: kind rd, map (16, 64) (Doppler x range), one sub-frame covers +/-43 m/s
   detection: range 923 m, velocity 55.01 m/s (truth 920 m, 55.00 m/s)
frame 2: kind rd, map (16, 64) (Doppler x range), one sub-frame covers +/-43 m/s
   detection: range 923 m, velocity 55.00 m/s (truth 920 m, 55.00 m/s)
```

<!-- notebook-code
# Picture it: the AERIS-10's own range-Doppler map (one sub-frame), as read from the bytes
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 5))
ra, va = frame.rd_axes["range"], frame.rd_axes["velocity"]
db = rb.to_db(frame.rd + 1e-9)
im = ax.imshow(db.T, origin="lower", aspect="auto", cmap="viridis", vmin=db.max() - 50, vmax=db.max(),
               extent=[va[0], va[-1], ra[0], ra[-1]])   # show the top 50 dB
ax.set(xlabel="folded velocity (m/s)", ylabel="range (m)", title="AERIS-10 frame, 167 us sub-frame")
fig.colorbar(im, label="dB"); plt.show()
-->

![The AERIS-10's own range-Doppler map: one target at about 900 m](../img/tutorials/07_1.png)

Neither sub-frame alone could report 55 m/s (each tops out near 43 m/s), but
the pair unwraps it to within a hundredth of a m/s. The range reads 923 m,
not 920 m: the FPGA keeps one value per 16 raw range samples, so each
reported bin is 24 m wide (911–935 m here) and the adapter reports its centre.

The `rd` map can also go through RadarBench's own CFAR, which is what Studio
does to compare detectors on AERIS-10 data:

```python
frame = next(open_recording("capture.bin", device="aeris10"))
hits = rb.ca_cfar_2d(frame.rd, guard=(1, 1), train=(2, 4), pfa=1e-4)
d, r = np.argwhere(hits.mask)[0]
print(f"CFAR hit at {frame.rd_axes['range'][r]:.0f} m, folded velocity "
      f"{frame.rd_axes['velocity'][d]:.1f} m/s in the 167 us sub-frame")
```

```text
CFAR hit at 923 m, folded velocity -32.1 m/s in the 167 us sub-frame
```

The folded velocity is `55 − 85.5 = −30.5 m/s` (one sub-frame's full span is
`λ/(2·PRI)` ≈ 85.5 m/s), rounded to the nearest 5.3 m/s bin — which is exactly why the
staggered pair is needed.

!!! tip blip "Blip's key idea"
    Each sub-frame folds speeds beyond about ±43 m/s, so 55 m/s alone reads as −30.5
    m/s. The two sub-frames fold differently, and only the true speed fits both: a
    two-clock puzzle, solved.

---

## 3. TI mmWave + DCA1000: raw ADC samples

TI's mmWave evaluation boards (xWR1642, xWR1843, IWR6843 ...) are 77/60 GHz
FMCW radars. With the DCA1000 capture card they save raw ADC samples to
`adc_data.bin`. That file has **no header**: the chirp settings live in the
`.cfg` text file you sent to the board. The key line is `profileCfg`:

```
profileCfg 0 77 100 6 60 0 0 29.982 1 128 4000 0 0 30
           |  |   |  |  |       |      |   |
           |  |   |  |  ramp end time 60 us
           |  |   |  ADC start 6 us after the ramp starts
           |  |   idle time 100 us between chirps
           |  start frequency 77 GHz
           profile id   slope 29.982 MHz/us, 128 samples at 4000 ksps
```

The adapter turns the `.cfg` into a waveform: here 2 transmitters taking
turns (TDM-MIMO) × 4 receivers = 8 virtual antennas.

```python
from radarbench.devices import ti_mmwave as ti

CFG = """dfeDataOutputMode 1
channelCfg 15 3 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
profileCfg 0 77 100 6 60 0 0 29.982 1 128 4000 0 0 30
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 2
frameCfg 0 1 64 0 50 1 0
"""
with open("profile.cfg", "w") as f:
    f.write(CFG)

cfg = ti.parse_cfg("profile.cfg")
radar = cfg.waveform(geometry="xwr1642boost")
print(radar.summary())

# Make a capture: a person 6 m away, 10 deg to the left, walking away at 0.9 m/s,
# written in the DCA1000's byte layout (16-bit complex, 2 LVDS lanes).
person = rb.Target(range=6.0, velocity=0.9, angle_deg=-10, snr_db=3)
words = [ti.encode_dca1000(rb.simulate_frame(radar, [person], rng=k) * 16, cfg.n_tx) for k in range(3)]
np.concatenate(words).tofile("adc_data.bin")
```

```text
Radar type          : TDM-MIMO FMCW
Wavelength          : 3.86 mm
Transmitters        : 2 (TDM)
Physical receivers  : 4
Virtual channels    : 8
Chirp slope         : 29.982 MHz/us
Sampled bandwidth   : 959.4 MHz
Range resolution    : 0.156 m
Unambiguous range   : 20.0 m
Velocity resolution : 0.094 m/s
Max |velocity|      : 3.02 m/s
Dwell time          : 20.48 ms
Rx channels         : 8
Unambiguous FOV     : +/-83.6 deg
Angle resolution    : 14.2 deg (boresight)
```

Read it back and run the full chain:

```python
for frame in open_recording("adc_data.bin", device="ti-dca1000", cfg="profile.cfg", geometry="xwr1642boost"):
    result = rb.RadarPipeline(frame.waveform).process(frame.raw)
    det = max(result.detections, key=lambda d: d.snr_db)
    print(f"t = {frame.t:.2f} s: range {det.range:.3f} m, velocity {det.velocity:+.3f} m/s, "
          f"angle {det.angle_deg:+.1f} deg")
    assert abs(det.range - person.range) < radar.range_resolution
    assert abs(det.velocity - person.velocity) < radar.velocity_resolution / 2   # sign included
    assert abs(det.angle_deg - person.angle_deg) < 3
print(f"truth:     range {person.range:.3f} m, velocity {person.velocity:+.3f} m/s, angle {person.angle_deg:+.1f} deg")
```

```text
t = 0.00 s: range 6.010 m, velocity +0.899 m/s, angle -10.0 deg
t = 0.05 s: range 6.010 m, velocity +0.899 m/s, angle -10.1 deg
t = 0.10 s: range 6.010 m, velocity +0.899 m/s, angle -10.1 deg
truth:     range 6.000 m, velocity +0.900 m/s, angle -10.0 deg
```

<!-- notebook-code
# Picture it: the range-Doppler map of the last TI frame, detection circled
from radarbench.plotting import plot_range_doppler
import matplotlib.pyplot as plt
plot_range_doppler(result); plt.show()
-->

![Range-Doppler map of a TI frame with the detection circled at 6 m and +0.9 m/s](../img/tutorials/07_2.png)

On a real board, if a target walking away reads *negative* velocity, or
targets appear at `max_range − R`, the I/Q or chirp order differs from the
documentation: the adapter's `doppler_sign=-1` and `conjugate=True` settings
fix those, and the known-target check is how you find out.

---

## 4. A CW Doppler module through a sound card

The cheapest radars are CW Doppler modules such as the HB100 (10.525 GHz).
They output an audio-frequency tone at the Doppler frequency
`f_D = 2v/λ` — about 70 Hz per m/s for the HB100 — so a sound card is the
receiver. A module with **two outputs (I and Q)**, recorded as a stereo WAV,
gives a complex signal whose frequency has a sign, so approaching and receding
can be told apart; a single output gives speed only.

```python
from radarbench.devices import cw_audio

fs = 8000                                         # sound-card sample rate, Hz
fc = cw_audio.carrier("hb100")
print(f"HB100 carrier {fc / 1e9:.3f} GHz -> {cw_audio.hz_per_mps(fc):.1f} Hz per m/s")

module = rb.CWDoppler(fc=fc, sample_rate=fs, n_samples=2 * fs)   # 2 s of signal
walker = rb.Target(range=10, velocity=1.5, snr_db=0)              # walking away at 1.5 m/s
z = rb.simulate_frame(module, [walker], rng=0)[0, :, 0]
cw_audio.write_iq_wav("walk.wav", fs, 0.9 * z / np.abs(z).max())    # left = I, right = Q, 16-bit
```

```text
HB100 carrier 10.525 GHz -> 70.2 Hz per m/s
```

```python
speeds = []
for frame in open_recording("walk.wav", device="cw-audio", module="hb100"):   # 0.1 s frames
    result = rb.RadarPipeline(frame.waveform).process(frame.raw)
    speeds.append(max(result.detections, key=lambda d: d.snr_db).velocity)
speeds = np.array(speeds)
print(f"{len(speeds)} frames: velocity {speeds.mean():+.3f} +/- {speeds.std():.3f} m/s "
      f"(truth {walker.velocity:+.3f}; bin {frame.waveform.velocity_resolution:.3f} m/s)")
assert abs(speeds.mean() - walker.velocity) < frame.waveform.velocity_resolution / 2
```

```text
20 frames: velocity +1.500 +/- 0.003 m/s (truth +1.500; bin 0.142 m/s)
```

<!-- notebook-code
# Picture it: velocity per 0.1 s frame against the truth
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(np.arange(len(speeds)) * 0.1, speeds, "o-", label="measured")
ax.axhline(walker.velocity, color="k", ls="--", label="truth")
ax.set(xlabel="time (s)", ylabel="velocity (m/s, + = away)", ylim=(0, 3)); ax.legend(); plt.show()
-->

![Speed of the walker over time: every measurement lies on the true 1.5 m/s](../img/tutorials/07_3.png)

The sign is right (positive = moving away) because the file is I/Q. On a real
module, walk *away* from it first: if the velocity reads negative, your
module's I and Q are the other way round; pass `doppler_sign=-1`.

!!! tip blip "Blip's challenge"
    Try `velocity=-1.5` for the walker (walking *towards* the module): with I/Q the
    reading flips to about −1.5 m/s. Then open the file with `doppler_sign=-1` and
    watch it flip back. That is the test to run on a real module.

---

## 5. Your own recording: the checklist

1. **Find the adapter** (`list_devices()`, [Supported radars](../devices.md)).
   If there is none, `raw-binary` reads any flat file once you describe the
   sample type and axis order, and `radarbench.devices` explains how to write a
   new adapter.
2. **Describe the waveform exactly** — copy the numbers from the radar's
   configuration, not from memory.
3. **Known target first.** Measured distance and, ideally, a known speed and
   direction. Check range, velocity *and its sign*, then angle.
4. **Use the settings for real data:** `RadarPipeline(wf, PipelineSettings.for_recordings(wf))`. A real transmitter leaks into its own
   receivers, which a simulated one does not, and the plain settings report that as objects near 0 m.
5. **Then** compare processing chains on it in Studio
   ([tutorial 8](08_studio_plugin.md)). A recording has no truth, so Studio
   shows detection counts and timing for it, not errors — unless you save it
   in RadarBench's own `.orad.npz` format with the truth included.

!!! tip blip "Blip's recap"
    Name the adapter, describe the waveform exactly, then check a known target in
    range *and* velocity, sign included. Only then compare algorithms. ...echo
    received.

**Next:** [Tutorial 8](08_studio_plugin.md) — write your own processing stage
and A/B test it.
