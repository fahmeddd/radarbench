# Vital signs: breathing and heartbeat from radar

**RadarBench is a research and education tool, not a medical device; don't use it for diagnosis or monitoring.**

This guide explains, from the ground up, how a radar measures breathing and
heart rate without touching anyone, and how RadarBench does it
(module `radarbench.vitals`). Try it hands-on in
[Tutorial 13](tutorials/13_vital_signs.md); see how it does on real people on
the [validation page](validation/04_vital_signs.md#4-vital-signs-24-ghz-cw-radar-vs-ecg-and-impedance).

## 1. Why the phase moves when the chest moves

A radar sends out a wave and listens for the echo. The echo has travelled to
the chest and back, a distance `2R`. A wave repeats every wavelength `λ`, so
the echo arrives shifted by `2R/λ` cycles. The receiver measures that shift
as the echo's **phase**:

```
φ = −2π · (2R) / λ = −4π R / λ
```

(The minus sign is just RadarBench's convention: a longer path means a more
delayed, so more negative, phase.)

If the chest moves by a small amount `d`, the path changes by `2d`, and the phase by

```
Δφ = −4π d / λ          and back again:          d = −λ/(4π) · Δφ
```

That one line is the whole idea. Everything else in this guide is about
measuring `Δφ` cleanly.

## 2. Why a 24 GHz radar sees sub-millimetre motion

At 24 GHz the wavelength is `λ = c / f` = 3·10⁸ / 24·10⁹ = 12.5 mm.

| chest motion | path change | phase change |
|---|---|---|
| 5 mm (a breath) | 10 mm | 4π·5/12.5 = 5.0 rad = 288° |
| 1 mm | 2 mm | 1.0 rad = 58° |
| 0.3 mm (a heartbeat on the chest wall) | 0.6 mm | 0.30 rad = 17° |
| 0.02 mm | 0.04 mm | 0.02 rad = 1.2° |

How small can we go? The phase of an echo buried in noise jitters by about
`1/√(2·SNR)` radians (SNR as a power ratio, per sample). At an SNR of 30 dB
(1000) that is 0.022 rad, which `λ/(4π)` turns into 0.022 mm = 22 µm. And
averaging many samples lowers it further. So the radar measures motion
hundreds of times smaller than its wavelength.

Notice what the radar is **not** doing: it is not resolving the chest in
*range*. Range resolution is `c/(2B)`: 60 cm for the 250 MHz a 24 GHz band
allows. The chest is just one echo; we watch its phase. A shorter wavelength
helps (77 GHz turns the same 0.3 mm into 55°), but even 10 GHz works.

## 3. From raw I/Q samples to displacement

A receiver delivers two numbers per sample, **I** (in-phase) and **Q**
(quadrature): the echo as a point `I + jQ` in a plane. Its distance from the
origin is the echo strength; its angle is the phase. As the chest moves, the
point travels along a **circle**.

Two hardware effects spoil that circle:

* **DC offset.** Leakage from transmitter to receiver, and every *static*
  object (wall, chair, the person's own shoulders), adds a constant to every
  sample: the circle is shifted away from the origin.
* **I/Q imbalance.** The Q channel is never exactly as strong as I (gain
  mismatch `g`), nor exactly 90° away (phase error `p`): the circle becomes a
  tilted ellipse.

If you take the angle `atan2(Q, I)` from the origin while the circle sits
somewhere else, you get the wrong phase: the displacement comes out with the
wrong size and extra harmonics. So RadarBench first fits the trace:

* **Circle fit** (`correct_iq(z, "circle")`): finds the centre (the DC offset)
  and subtracts it. Algebraic least squares (Kasa) for a start, then
  Gauss-Newton on the true geometric distance. Works even when the trace
  covers only a short arc (small motion).
* **Ellipse fit** (`"ellipse"`): the direct least-squares conic fit
  (Fitzgibbon, Pilu and Fisher 1999, in Halir and Flusser's stable form).
  From the conic it reads the centre, `g` and `p`, and undoes them. It needs
  the trace to cover a good part of the ellipse (more than half a turn).
* `"auto"` (the default) uses the ellipse when the trace covers at least
  180° and the fit is sensible, otherwise the circle.

Then **arctangent demodulation**: `φ = atan2(Q, I)`, **unwrapped** (whenever
the angle jumps by more than π between samples, add or subtract 2π, so a
breath that turns the phase through 300° is followed smoothly), and
`d = −λ/(4π)·φ`. Before all this, the samples are averaged down to about
100 Hz: chest motion is slow, and averaging N samples lowers the noise N
times before the arctangent, which needs a clean signal to unwrap correctly.

**Velocity, too.** The chest's velocity is the rate of change of `d`, i.e.
the Doppler shift of the echo. RadarBench reports it (and Tutorial 13 checks
it against the truth): the systolic push of each heartbeat is a sharp spike
in velocity, which is what beats are timed on.

## 4. FMCW radars: find the chest first

An FMCW radar sorts echoes by range (an FFT of each chirp). Each range bin's
complex value, chirp after chirp, behaves exactly like the I/Q signal of a CW
radar, at a sample rate of one per chirp. Which bin holds the chest? Not the
strongest one: a wall usually is. The chest is the one that **moves**: its
value swings back and forth at breathing and heart rates, while a wall's
stays constant (all its energy at 0 Hz). So `select_chest_bin` picks the bin
with the most power between 0.1 and 3 Hz, and `vitals_from_fmcw` runs the CW
chain on it (the same phase-to-distance rule, with `λ` at the middle of the
sampled sweep, the frequency the range FFT effectively measures at).

## 5. Separating breathing from heartbeat

| | rate | frequency | chest motion |
|---|---|---|---|
| breathing | 6-36 /min | 0.1-0.6 Hz | 1-10 mm |
| heartbeat | 42-180 /min | 0.7-3 Hz | 0.1-0.5 mm |

A **band-pass filter** keeps one range of frequencies. RadarBench uses a
Butterworth filter run forwards and then backwards (so it does not delay the
signal) when SciPy is installed, or the same magnitude response applied in
the frequency domain when it is not.

## 6. Why heartbeats hide under breathing harmonics

Breathing is not a pure sine: most people breathe in faster than they
breathe out. Any repeating shape that is not a sine contains **harmonics**:
sine waves at exactly 2, 3, 4 ... times the repetition rate. At 15 breaths a
minute (0.25 Hz) those are at 0.5, 0.75, 1.0, 1.25 Hz... and from the 3rd one
on they are *inside the heart band*.

Now compare sizes. Breathing moves the chest 5 mm, the heartbeat 0.3 mm:
about 17 times smaller, or 25 dB in power. A breathing harmonic only needs to
be 4 % of the fundamental to be as tall as the heartbeat. So the tallest peak
in the "heart band" is often breathing in disguise
([Tutorial 13, section 4](tutorials/13_vital_signs.md#4-when-breathing-pretends-to-be-a-heartbeat)
shows one at exactly 3 × the breathing rate).

**What does not work well:** skip every spectral peak near a multiple of the
breathing rate. Hearts beat 3-5 times per breath, so the real heartbeat is
often near a multiple too, and gets thrown away. On simulations this naive
rule (`harmonics="reject"`) gets only 15 of 40 people within ±5 beats/min.

**What RadarBench does** (`harmonics="subtract"`, the default): breathing is a
function of its own cycle. Take the breathing band, find its *phase* `θ(t)`
(the angle of its analytic signal), which advances by one turn per breath
even when the rate drifts. Every breathing harmonic is a mix of `cos(kθ)` and
`sin(kθ)`. Fit those (k = 1..4) to the displacement by least squares, in
overlapping 30 s blocks, and subtract. The heartbeat keeps its own time, not
the breathing cycle's, so it is almost untouched
(`remove_breathing_harmonics`).

**The other trap: f or 2f.** A heartbeat is a pulse, so it has its own
harmonics, and on some chests the 2nd one is the taller peak. Scoring each
candidate by **harmonic summation**, `P(f) + P(2f) + P(3f)` (Hermes 1988),
fixes that: the true rate collects its harmonics; twice the rate only
collects every other one. As a check, the rate is also measured by
**autocorrelation** (the time lag at which the signal best repeats itself). If
the two estimates differ by a factor of two, the result is labelled `poor`:
nothing in the data says which one is right.

## 7. Rates over time, and beat-to-beat intervals

* **Short-time tracker.** 20 s windows every 2 s; in each, up to four
  candidate peaks; the track is the path through them that prefers tall
  peaks but punishes jumps a heart cannot make (a few beats/min per second),
  found by dynamic programming (Viterbi).
* **Beat counting.** Each beat's systolic push is a spike in chest velocity
  (0.7-8 Hz). Peaks at least 0.6 of a beat period apart are beats. Where the
  beats in a window are regular, 60 / (median interval) replaces the spectral
  value; that is how the final heart-rate track is built.
* **Beat-to-beat intervals.** The times between consecutive beats. The radar's
  pulse comes a roughly fixed delay after the heart's electrical beat (the ECG
  R peak); that delay cancels in the intervals.

## 8. The quality flag

Every result carries `quality` (`good`, `fair`, `poor`), a `confidence` in
[0, 1] and `flags` saying why:

* **In-band SNR**, compared with what pure noise would show. A spectrum of
  pure noise always has a highest bin: among N independent bins it is about
  `ln N / ln 2` times the median (8.5 dB for 140 bins). Only a peak well above
  that counts.
* **Echo SNR** (`iq_snr_db`), from how much the I/Q points scatter about their
  circle. Below 8 dB the arctangent slips whole turns: `poor`, always.
* **Body motion**: 2 s stretches swinging far more than breathing does.
* **Agreement** of the spectral and autocorrelation estimates (`fair` at best
  if they differ by more than 5 /min; `poor` if by a factor of 2).

A `poor` label means: do not use the number, even if it happens to look right.

## 9. The chest simulator

`ChestMotion` makes a test person with known truth: quasi-periodic breathing
(rate and depth wander slowly; in-breath quicker than out-breath),
heartbeats with a two-lobe pulse (systolic, then a smaller diastolic bump
whose timing scales with the beat interval), heart-rate variability including
respiratory sinus arrhythmia (the heart speeds up while breathing in), and
optional random body movements. Put it in any RadarBench simulation:

```python
import radarbench as orad
from radarbench import vitals as vs

person = vs.ChestMotion(duration_s=60, breathing_rate_bpm=14, heart_rate_bpm=68, seed=1)
radar = orad.CWDoppler(fc=24e9, sample_rate=200, n_samples=12000)
iq = orad.simulate_frame(radar, [vs.ChestTarget(0.6, person, snr_db=30)])[0, :, 0]
# or, next to clutter and multipath effects:
iq = orad.simulate_frame(radar, [], effects=[vs.ChestEffect(0.6, person, snr_db=30)])[0, :, 0]
v = vs.estimate_vitals(iq, radar.sample_rate, radar.wavelength)
print(v.summary(), "truth:", person.true_breathing_rate_bpm, person.true_heart_rate_bpm)
```

`ChestTarget` follows the chest sample by sample (exact for every waveform);
`ChestEffect` sets each repetition's phase (identical for CW; for FMCW it uses
the sweep's centre frequency, which is what the range FFT measures).
`SampledMotion` plays back a displacement you already have.

## 10. How well does it work?

On simulations (60 s, SNR 30 dB, 40 random people with heart rates 50-110 and
breathing 10-22 /min): all 40 within ±5 beats/min (mean error 0.26 /min). With
no harmonic handling: 38 of 40, and the two misses (heart at half its rate)
were labelled `good`; with naive rejection, 15 of 40.

On ten real volunteers at rest (Schellenberger et al. 2020; ECG truth): 91 %
of 20 s windows within ±5 beats/min, mean absolute error 1.8 /min, no window
off by a factor of two. Breathing has no firm truth in that dataset: the
radar agrees within ±2 /min with a reference estimate from thoracic impedance
in 93 % of windows, but the reference rate itself changes with the method used
to measure it on 4 of the 10 volunteers. Beat-to-beat intervals: RMS error 60 ms (as low as 13-15 ms
for some volunteers and over 100 ms for others). The
[validation page](validation/04_vital_signs.md#4-vital-signs-24-ghz-cw-radar-vs-ecg-and-impedance)
has every subject, the breath-hold recordings, and the failures.

## References

* Droitcour, A. D., Boric-Lubecke, O., Kovacs, G. T. A. (2009). Signal-to-noise
  ratio in Doppler radar system for heart and respiratory rate measurements.
  *IEEE Trans. Microwave Theory Tech.* 57(10). (phase noise and SNR)
* Park, B.-K., Boric-Lubecke, O., Lubecke, V. M. (2007). Arctangent demodulation
  with DC offset compensation in quadrature Doppler radar receiver systems.
  *IEEE Trans. Microwave Theory Tech.* 55(5).
* Singh, A., Gao, X., Yavari, E., et al. (2013). Data-based quadrature imbalance
  compensation for a CW Doppler radar system. *IEEE Trans. Microwave Theory
  Tech.* 61(4).
* Fitzgibbon, A., Pilu, M., Fisher, R. B. (1999). Direct least square fitting of
  ellipses. *IEEE Trans. PAMI* 21(5). Halir, R., Flusser, J. (1998). Numerically
  stable direct least squares fitting of ellipses. *WSCG*.
* Hermes, D. J. (1988). Measurement of pitch by subharmonic summation. *J.
  Acoust. Soc. Am.* 83(1).
* Pan, J., Tompkins, W. J. (1985). A real-time QRS detection algorithm. *IEEE
  Trans. Biomed. Eng.* 32(3). (the ECG truth detector)
* Schellenberger, S., Shi, K., Steigleder, T., et al. (2020). A dataset of
  clinically recorded radar vital signs with synchronised reference sensor
  signals. *Scientific Data* 7, 291. doi:10.1038/s41597-020-00629-5
