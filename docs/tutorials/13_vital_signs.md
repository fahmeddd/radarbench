# Tutorial 13: vital signs, breathing and heartbeat from the echo's phase

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/13_vital_signs.ipynb)

**What you will learn:** why the *phase* of an echo moves when a chest moves,
and why a 24 GHz radar therefore sees motions far smaller than a millimetre;
how to turn raw I/Q samples into chest displacement (fixing the receiver's DC
offset and I/Q imbalance first); how to measure breathing rate, heart rate and
beat-to-beat intervals, each checked against the simulation's truth, with the
chest **velocity** checked too; why a breathing harmonic can pose as a
heartbeat, and how to stop it; how an FMCW radar finds the chest's range bin;
and how the result degrades, and says so, as the echo gets weaker.

**RadarBench is a research and education tool, not a medical device; don't use it for diagnosis or monitoring.**

**Before you start:** [Tutorial 1](01_first_frame.md) (echoes, phase and
Doppler). Background: the [vital-signs guide](../vitals.md).

---

## 1. Phase is distance, measured in wavelengths

An echo travels to the chest and back, `2R`. Its phase counts how many
wavelengths fit into that trip: `φ = −4πR/λ`. Move the chest by `d` and the
phase moves by

```
Δφ = −4π d / λ          so          d = −λ/(4π) · Δφ
```

At 24 GHz, `λ` = 12.5 mm, so one millimetre turns the phase by 58 degrees.
Breathing (a few mm) sweeps whole turns; a heartbeat (a few tenths of a mm on
the chest wall) still moves it by 10-20 degrees, far above the noise of a
radar with a decent echo.

!!! tip blip "Blip's key idea"
    Ping! I never resolve your chest in range; I count wavelengths. The round trip
    doubles every motion, so 6.2 mm of chest travel is one full turn of phase at
    24 GHz, and a 0.3 mm heartbeat is 17 degrees on my dial.

Let us make a person: breathing 14 times a minute, 5 mm deep, heart at 68
beats a minute with natural beat-to-beat variation, sitting 0.6 m from a
24 GHz CW radar that samples I and Q 200 times a second for a minute.

```python
import numpy as np
import radarbench as rb
from radarbench import vitals as vs

person = vs.ChestMotion(duration_s=60, breathing_rate_bpm=14, breathing_depth_mm=5,
                        heart_rate_bpm=68, heart_amp_mm=0.3, seed=3)
print(f"truth: breathing {person.true_breathing_rate_bpm:.1f} /min, heart {person.true_heart_rate_bpm:.1f} /min, "
      f"{len(person.beat_intervals_s())} beat intervals")

radar = rb.CWDoppler(fc=24.0e9, sample_rate=200, n_samples=200 * 60)
chest = vs.ChestTarget(range=0.6, motion=person, snr_db=30)
iq = rb.simulate_frame(radar, [chest], rng=1)[0, :, 0]
print(f"wavelength {radar.wavelength * 1e3:.2f} mm: 1 mm of chest motion turns the phase by "
      f"{np.degrees(4 * np.pi * 1e-3 / radar.wavelength):.0f} degrees")
```

```text
truth: breathing 14.6 /min, heart 67.9 /min, 67 beat intervals
wavelength 12.49 mm: 1 mm of chest motion turns the phase by 58 degrees
```

(The truth is 14.6, not 14, because the simulated breathing rate wanders a
little, as a person's does.)

## 2. From I/Q to millimetres: fix the circle first

The I and Q samples of a moving reflector trace a circle: radius = echo
strength, angle = phase. A real receiver adds a constant (leakage and every
static object in the room) that shifts the circle, and its Q channel is never
exactly as strong as I nor exactly 90 degrees from it, which squashes the
circle into a tilted ellipse. Measure the angle from the wrong centre and the
displacement comes out wrong. So we fit the ellipse, undo it, and only then
take the angle (arctangent demodulation, with unwrapping so the phase can go
round many times).

```python
leak = 40 + 25j
iq_hw = vs.apply_iq_imbalance(iq, dc=leak, amplitude_imbalance=1.1, phase_imbalance_deg=6)
t = np.arange(len(iq)) / radar.sample_rate
truth_mm = (person.displacement(t) - person.displacement(0)) * 1e3
naive = vs.displacement_mm(iq_hw, radar.wavelength)
fixed_iq, fit = vs.correct_iq(iq_hw, "ellipse")
fixed = vs.displacement_mm(fixed_iq, radar.wavelength)
print(f"fit: centre {fit.center.real:.1f}{fit.center.imag:+.1f}j (true {leak.real:.0f}{leak.imag:+.0f}j), "
      f"Q/I gain {fit.amplitude_imbalance:.3f}, phase error {fit.phase_imbalance_deg:.1f} deg")
print(f"displacement error (rms): uncorrected {np.std(naive - truth_mm):.3f} mm, corrected {np.std(fixed - truth_mm) * 1e3:.0f} um")
smooth = lambda d: vs.bandpass(d, radar.sample_rate, 0.05, 3.0)   # keep 0.05-3 Hz: breathing + heartbeat
v_est = np.gradient(smooth(fixed)) * radar.sample_rate              # mm/s
v_true = np.gradient(smooth(truth_mm)) * radar.sample_rate
v_err = v_est - v_true
print(f"chest velocity: peak {np.max(np.abs(v_true)):.1f} mm/s, error (rms, 0.05-3 Hz) {np.std(v_err):.2f} mm/s")
assert np.std(fixed - truth_mm) < 0.03
assert np.std(v_err) < 0.1 * np.max(np.abs(v_true))   # chest velocity vs truth
```

```text
fit: centre 40.0+25.0j (true 40+25j), Q/I gain 1.100, phase error 6.0 deg
displacement error (rms): uncorrected 2.237 mm, corrected 22 um
chest velocity: peak 6.9 mm/s, error (rms, 0.05-3 Hz) 0.04 mm/s
```

The leftover 22 µm is exactly the noise theory predicts: at an SNR of 30 dB
the phase jitters by `1/√(2·SNR)` = 0.022 rad, and `λ/(4π)` × 0.022 rad = 22 µm.

!!! tip blip "Blip's tip on the I/Q circle"
    *whirr* A wall behind you is a postcard that never changes, so it just shifts
    my whole circle. Fit the circle (or ellipse) before reading angles, or your
    2 mm breath turns into a lopsided 4 mm mystery.

<!-- notebook-code
# Picture it: the raw I/Q trace (shifted, squashed) and the corrected one (a circle around 0),
# then the measured displacement on top of the truth.
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(iq_hw.real, iq_hw.imag, ".", ms=1, label="raw")
ax[0].plot(fixed_iq.real, fixed_iq.imag, ".", ms=1, label="corrected")
ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_xlabel("I"); ax[0].set_ylabel("Q")
ax[1].plot(t, truth_mm, lw=3, alpha=0.4, label="truth")
ax[1].plot(t, fixed, lw=0.8, label="radar")
ax[1].set_xlim(0, 20); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("chest displacement (mm)"); ax[1].legend()
plt.tight_layout(); plt.show()
-->

![Left: the raw I/Q circle is shifted, the corrected one is round and centred. Right: the measured chest movement lies on the true one](../img/tutorials/13_1.png)

## 3. Breathing rate, heart rate and beat intervals

[`estimate_vitals`](../vitals.md) does the whole chain: correct the I/Q,
demodulate, split breathing (0.1-0.6 Hz) from heartbeat (0.7-3 Hz), find each
rate, time each beat, and say how much to trust the answer.

```python
v = vs.estimate_vitals(iq_hw, radar.sample_rate, radar.wavelength)
print(v.summary())
print(f"breathing error {v.breathing_rate_bpm - person.true_breathing_rate_bpm:+.2f} /min, "
      f"heart error {v.heart_rate_bpm - person.true_heart_rate_bpm:+.2f} /min")
assert abs(v.breathing_rate_bpm - person.true_breathing_rate_bpm) <= 1.0
assert abs(v.heart_rate_bpm - person.true_heart_rate_bpm) <= 1.0
from radarbench.vitals import ibi_agreement
beats = person.beat_times_s[(person.beat_times_s > 1) & (person.beat_times_s < 59)]
ibi = ibi_agreement(v.beat_times_s, beats)
print(f"beat intervals: {ibi['n']} matched, error {ibi['bias_ms']:+.1f} ms mean, {ibi['rmse_ms']:.1f} ms rms; "
      f"radar pulse comes {ibi['delay_ms']:.0f} ms after the beat")
assert ibi["rmse_ms"] < 20
```

```text
breathing 14.8 /min (SNR 34.5 dB), heart 68.4 /min (SNR 26.5 dB, autocorr 67.2), 68 beats, motion 0 %, quality good (confidence 1.00)
breathing error +0.14 /min, heart error +0.44 /min
beat intervals: 64 matched, error -0.0 ms mean, 4.0 ms rms; radar pulse comes 172 ms after the beat
```

Beats are timed on the chest's *velocity*: the quick systolic push is a sharp
spike there, much easier to time than the round top of the displacement. The
radar's pulse comes a fixed delay after the heart's electrical beat (the
mechanical push takes time), which cancels in the *intervals*.

## 4. When breathing pretends to be a heartbeat

Breathing in is quicker than breathing out, so breathing is not a sine and
has harmonics at 2, 3, 4 ... times its rate. Breathing is 10-50 times bigger
than the heartbeat, so its 3rd or 4th harmonic can be the tallest peak in the
heart band. Here is a deep breather with a quick in-breath:

```python
deep = vs.ChestMotion(60, breathing_rate_bpm=15, breathing_depth_mm=8, inhale_fraction=0.25,
                      breathing_rate_jitter=0.0, heart_rate_bpm=82, heart_amp_mm=0.15, seed=20)
iq2 = rb.simulate_frame(radar, [vs.ChestTarget(0.6, deep, snr_db=30)], rng=2)[0, :, 0]
d2 = vs.displacement_mm(iq2, radar.wavelength)
naive_peak = vs.spectral_rate(vs.bandpass(d2, radar.sample_rate, *vs.HEART_BAND), radar.sample_rate)
k = naive_peak.rate_bpm / deep.true_breathing_rate_bpm
print(f"tallest peak in the heart band: {naive_peak.rate_bpm:.1f} /min = {k:.2f} x the breathing rate; "
      f"the heart is at {deep.true_heart_rate_bpm:.1f} /min")
v2 = vs.estimate_vitals(iq2, radar.sample_rate, radar.wavelength)
print(f"after subtracting the breathing harmonics: heart {v2.heart_rate_bpm:.1f} /min ({v2.quality})")
assert abs(v2.heart_rate_bpm - deep.true_heart_rate_bpm) <= 1.5
```

```text
tallest peak in the heart band: 45.0 /min = 3.00 x the breathing rate; the heart is at 82.2 /min
after subtracting the breathing harmonics: heart 82.2 /min (fair)
```

Simply skipping every peak near a multiple of the breathing rate does not
work: hearts often beat 3-5 times per breath, so the real heartbeat sits near
a multiple too and gets thrown away. Instead, RadarBench *subtracts*
breathing: it follows the breathing cycle's phase `θ(t)` and fits
`cos(kθ), sin(kθ)` for k = 1-4 by least squares. Everything locked to the
breathing cycle goes; the heartbeat, which keeps its own time, stays.

!!! tip blip "Blip's tip on harmonics"
    A false alarm! The horror. That 45 per minute peak is your breath's third
    harmonic in a heartbeat costume. Subtract what follows the breathing cycle and
    the real heart steps out from behind it.

## 5. FMCW: find the chest first

An FMCW radar first sorts echoes by range. The chest is not the strongest echo
(a wall usually is) but it is the one that *moves*: its range bin's value
swings back and forth at breathing and heart rates, while the wall's stays
put. So the chest bin is the one with the most power between 0.1 and 3 Hz
over slow time; its value chirp after chirp is then a CW I/Q signal like the
one above. Here a wall at 2 m is 20 dB stronger than a chest at 1 m.

```python
from radarbench.simulate import Target
fmcw = rb.FMCW(fc=60e9, bandwidth=2e9, chirp_duration=64e-6, idle_time=50e-3 - 64e-6,
               sample_rate=2e6, n_samples=128, n_chirps=1200)
wall = Target(range=2.0, snr_db=20)
raw = rb.simulate_frame(fmcw, [vs.ChestTarget(1.0, person, snr_db=0), wall], rng=3)
vf = vs.vitals_from_fmcw(raw, fmcw)
print(f"range bins {fmcw.range_resolution * 100:.1f} cm; chest found at {vf.range_m:.3f} m (truth 1.000 m), "
      f"slow-time rate {1 / fmcw.pri:.0f} Hz")
print(f"breathing {vf.breathing_rate_bpm:.1f} /min, heart {vf.heart_rate_bpm:.1f} /min, quality {vf.quality}")
assert abs(vf.range_m - 1.0) <= fmcw.range_resolution
assert abs(vf.heart_rate_bpm - person.true_heart_rate_bpm) <= 1.0
```

```text
range bins 7.5 cm; chest found at 0.974 m (truth 1.000 m), slow-time rate 20 Hz
breathing 14.8 /min, heart 68.6 /min, quality good
```

!!! tip blip "Blip's tip on range and velocity"
    Range is half the story. The chest sits 0.026 m from truth, a third of a range
    bin (practically a hug), and its velocity, the phase turning chirp to chirp,
    is what carries every breath and beat.

## 6. Weaker echoes: the answer degrades, and says so

```python
for snr in (30, 10, 0, -10):
    z = rb.simulate_frame(radar, [vs.ChestTarget(0.6, person, snr_db=snr)], rng=4)[0, :, 0]
    r = vs.estimate_vitals(z, radar.sample_rate, radar.wavelength)
    print(f"SNR {snr:+3d} dB: echo SNR measured {r.iq_snr_db:5.1f} dB, heart {r.heart_rate_bpm:6.1f} /min "
          f"(error {r.heart_rate_bpm - person.true_heart_rate_bpm:+5.1f}), quality {r.quality}")
    if r.quality == "good":
        assert abs(r.heart_rate_bpm - person.true_heart_rate_bpm) <= 2
```

```text
SNR +30 dB: echo SNR measured  33.1 dB, heart   68.2 /min (error  +0.3), quality good
SNR +10 dB: echo SNR measured  13.3 dB, heart   74.1 /min (error  +6.1), quality fair
SNR  +0 dB: echo SNR measured   5.0 dB, heart   68.3 /min (error  +0.4), quality poor
SNR -10 dB: echo SNR measured   2.7 dB, heart   69.9 /min (error  +1.9), quality poor
```

The measured echo SNR is 3 dB above the simulated one because the samples are
averaged in pairs (200 Hz down to 100 Hz) before the arctangent. Below about
8 dB the phase noise makes the unwrapping slip by whole turns now and then,
and each slip is a fake jump of `λ/2`; the result is labelled `poor` even when
it happens to land near the truth (as at 0 dB here: luck, not skill).

!!! tip blip "Blip's tip on trusting a number"
    Even Scope isn't sure below 8 dB, and neither am I. A "poor" label means do not
    use the number, even if it looks right; luck is not a measurement.

## 7. Real people

The [validation page](../validation/04_vital_signs.md#4-vital-signs-24-ghz-cw-radar-vs-ecg-and-impedance)
runs the same code on a published clinical dataset (24 GHz radar, ten
volunteers, synchronised ECG and thoracic impedance). At rest the heart rate
lands within ±5 beats/min of the ECG in 91 % of 20 s windows. Breathing has
no firm truth there: the radar agrees within ±2 breaths/min with a reference
estimate from thoracic impedance in 93 % of windows, but that reference itself
depends on how it is measured. The page also lists where things fail.
