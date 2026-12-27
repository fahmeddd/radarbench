# What was checked, and known limits

The short lists. The evidence part by part is in [What's proven, and what's not yet](maturity.md), and results on real
recordings are in [RadarBench on real data](validation.md).

## Verified behaviour

What the test suite and tutorials check, on simulated data with an ideal,
calibrated array unless stated. Velocity is always checked next to range.
Results on **real recordings** (KTH/SAAB, Glasgow, RadarScenes, a clinical
vital-signs set, raw TI AWR1843 car-radar data and MIT's coffee-can files) are on
[RadarBench on real data](validation.md).

| Check | Range | Velocity (Doppler vs truth) | Other |
|---|---|---|---|
| FMCW, pulsed and CW radars, single target | error < 0.3 range bin | error < ¼ Doppler bin, same sign for every radar type (+ = moving away) | angle < 1° |
| 77 GHz FMCW pedestrian (tutorial 1) | 0.7 cm (bin 19.5 cm) | 0.2 cm/s (bin 30 cm/s) | — |
| Wide sweep, 60 GHz + 4 GHz (tutorial 1, theory §19) | — | exact with the centre-of-sweep wavelength; using the start frequency would read 3.3 % fast | — |
| CFAR (tutorial 2) | cyclist, car and a masked child all within 0.03 m | within 0.04 m/s | measured Pfa 1.1 × 10⁻³ for 10⁻³ requested |
| 3-D point cloud, 8 × 4 array on a pole (tutorial 3) | pedestrian centroid 3 cm, car 1.1 m (corners seen unequally) | cluster velocity within 1 cm/s | MUSIC splits sources 7° apart that beamforming merges |
| EKF tracker, crossing car + pedestrian (tutorial 4) | tracks within a few cm | radial velocity rms ≈ 1 cm/s; **full 2-D velocity within 4 cm/s** although Doppler sees only the radial part | — |
| TDM-MIMO, 3 TX × 4 RX | — | Doppler-induced phase compensated (else a 5 m/s target's angle is ~3.5° off) | 12 virtual channels |
| Micro-Doppler, 24 GHz CW (tutorial 5) | — | drone body within one 0.49 m/s bin; rotor band reaches the 52 m/s blade-tip speed (within 2–3 m/s) | blade flash 138 Hz vs 140 Hz predicted |
| Coffee-can radar via WAV (tutorial 6) | SAR peaks at the true positions; two targets 1.5 m apart at 40 m separated (theory 1.0 m) | Doppler speed 12.00 vs 12 m/s; walker range rate 1.003 vs 1.000 m/s | wall removed by 2-pulse canceller |
| AERIS-10 stream (tutorial 7) | reported at the 24 m bin centre | 55.00 vs 55 m/s, unwrapped from two staggered PRFs (each alone folds above 43 m/s) | hardware Doppler sign unconfirmed (`doppler_sign`) |
| TI DCA1000 file (tutorial 7) | 6.012 vs 6.000 m | +0.899 vs +0.900 m/s | angle −10.0° vs −10° |
| CW module I/Q WAV (tutorial 7) | — | +1.500 vs +1.500 m/s, sign correct | — |
| Toolbox | — | staggered PRFs unwrap 63 m/s from readings that each fold below 20 m/s | Taylor/Chebyshev windows hit −35/−60 dB; calibration removes 30° channel phase errors |
| Classifier (tutorial 5) | — | — | ~90 % on simulated drone/bird/person/vehicle (chance 25 %); **on real KTH/SAAB recordings 0.85 balanced accuracy per 15 ms, 0.96 per second** |
| Ego speed on a real car (RadarScenes) | — | median error 1–2 cm/s per scan; four radars combined, no scan off by > 0.5 m/s | — |
| Heart rate on real people (clinical 24 GHz CW vs ECG) | — | — | 91 % of 20 s windows within 5 beats/min, no double-rate errors |
| Full chain on real raw ADC (TI AWR1843 vs camera truth) | pedestrian found 100 % of frames (chance 22 %), held-out cyclist 79 % (chance 0.4 %); within ~0.4 m | Doppler within 0.04 m/s of the labelled range rate, sign right 94–97 % | angle within 1–3.5° |
| Angle methods on real raw ADC (same data) | — | — | all nine (Bartlett to ESPRIT) within +1.1 to +2.9° of the camera; a calibration fitted on one recording cuts ESPRIT's extra offset from 0.73° to 0.10° on another |
| Tracking on real raw ADC, everything at its defaults (detections grouped first) *(beta)* | pedestrian / cyclist / car: tracked in 100 / 98 / 81 % of the frames the detector saw them, 1.2 / 1.5 / 1.5 tracks on the object; 5.6–6.6 tracks per frame off the labelled object (some are real, unlabelled objects) | person and cyclist within 0.03 / 0.06 m/s of the camera's range rate, sign right 95–96 % (car: 0.54 m/s, only 39 moving frames) | — |
| CFAR false alarms on real 77 GHz maps (CARRADA) | CA / OS / log: 0.86x / 0.88x / 1.06x the design rate of 1e-2, with the maps' noise averaging measured from the data | — | 99–100 % of labelled movers found (chance 52–54 %) |
| CFAR on real raw receiver noise (TI AWR1843), `equalise=True` *(beta)* | three method recordings (26.3 M noise-only cells), CA / OS / log: 1.13 / 1.14 / 1.15x the design rate at 1e-4, 2.01 / 1.82 / 1.94x at the default 1e-6; plain CA 6.85x and 33.8x on the same cells | — | recording kept untouched for these rates (8.5 M cells): 1.10 / 1.14 / 1.10x at 1e-4, 1.66 / 2.13 / 1.42x at 1e-6 |
| Two objects closer than a beamwidth, real raw ADC vs camera *(beta)* | 246 pairs (19 distinct object pairs), median 5.5° apart, beam 14.3° | — | both angles within 3°: IAA + split-start ML 0.64 (95 % CI 0.58–0.70), ESPRIT 0.54, MUSIC 0.23, Bartlett 0.01; chance ≤ 0.07 |
| Tracking with merging and sidelobe blanking, CARRADA / TI AWR1843 / RadarScenes *(beta)* | 1.00–1.17 tracks per object (buses, trucks 1.6–1.9); tracks on nothing 0.04–0.17 per frame on held-out CARRADA (was 0.21–0.61), 0.33–0.66 per scan on RadarScenes (was 1.8–2.3) | TI: within 0.02–0.05 m/s of the camera's range rate, sign right 95–97 % | coverage below the 90 % bar for several people/cyclist sequences (61–71 %), RadarScenes (52–81 %) and the TI car (30 %) |

## Known limitations

- **Much is still beta or alpha, and "stable" is being re-audited.** Only part of RadarBench has been
  checked on real recorded data. The main processing chain, the angle methods and channel calibration
  have been checked on real 77 GHz data (TI AWR1843 raw ADC with camera truth); the camera truth is
  coarse (tenths of a metre). Apart from the default GNN tracker (stable as a verified port of Stone
  Soup's GNN) and the angle ports (stable as verified ports of doatools.py, Acoular CLEAN-SC and
  pyroomacoustics SRP-PHAT) and the single-target filters (stable as a verified port of FilterPy; opt-in),
  all re-checked in a separate pass on 16 December 2026, after they were written, and `roadusers`, `points3d`, `platform` and `egomotion` (final exams of 22 December 2026), none of the stable parts has yet had an
  untouched final-exam dataset or a separate check that re-derived its numbers, so each is marked
  *re-audit pending*.
- **CFAR is stable, re-audit pending, on one radar, with the bar set after the results** (the single exception, 16 Dec 2026). With `equalise=True`
  (`PipelineSettings(cfar_equalise=True)`), measured looks and balanced channels it holds its design
  false-alarm rate within 2x (upper 95 % limits included, at most 1.41x) at 1e-3, 1e-4 and 1e-5 on an
  untouched exam of TI AWR1843 raw noise, but only with the radar's own mover checks defining the noise
  cells (labels alone: 3.4-5.0x at 1e-5). The bar was moved to those rates, and the second-radar
  requirement dropped, after the exams (16 Dec 2026, owner decision). The separate check recommends
  *stable, re-audit pending* (box 1 open); that needs the owner to approve an exception to the rule that
  only parts stable before the ladder may be *re-audit pending*. Other
  radars are not validated. At the default 1e-6 it reads 2.1x (reported, not validated). Without
  `equalise=True` (the default) an uneven noise floor makes CFAR run 7-34x hot on raw data, which also
  applies to the stable processing chain.
- **Separating two objects closer than a beamwidth is beta.** On real recordings the best method gets
  both angles within 3° for 64 % of pairs, but only with a channel calibration and larger snapshots than
  the default, from just 19 distinct object pairs; source counting (MDL) over-counts people.
- **RadarBench's own tracker is beta** (the default GNN tracker is stable only as a verified port: its
  real-data performance misses the absolute bars too, with about 3-9x the false-track limit). With merging and sidelobe blanking it makes about one track per object, but
  buses and trucks still get 1.6–1.9, and it follows people and cyclists in only 61–71 % of the frames
  where the detector sees them in several sequences (the bar is 90 %). With everything at its defaults it
  keeps 5–7 tracks per frame off the one labelled object on the TI recordings, and on CARRADA's
  range-Doppler maps the default grouping (`uncertainty="spread"`) leaves 0.3–5.6 tracks on nothing per
  frame unless merging and blanking are turned on.
- **Only three device readers are hardware-verified:** the two MIT coffee-can readers, on MIT's own
  recordings, and TI's raw data, on an IWR6843 (range and velocity, [not angle](validation/25_a_real_ti_board.md)). Every other reader, the live DCA1000
  capture, the live ROS 2 node, the RadarSimPy bridge, the GPU engine and RadarBench Studio are alpha: they run, but have never met real hardware
  (see [Supported radars](devices.md)).
- **Simulated point targets have a fixed radar cross-section,** with no Swerling-style fluctuation;
  3-D shapes glint as they turn, but leave out edge diffraction. Clutter (ground, sea, rain), two-ray multipath, interference and moving or scanning
  radars can be added as effects, but their realism has not been compared with real recordings.
- **Zero-velocity blind zone:** static-clutter removal also deletes anything
  at zero radial velocity — a hovering drone's body, a person crossing exactly
  sideways. Rotor micro-Doppler survives; turn clutter removal off when needed.
  On real CARRADA recordings this is the main reason the tracker misses objects
  (people walking across the radar's view).
- **Antennas are ideal unless you say otherwise:** pass `simulate_frame(antenna=...)` for a pattern; the elements do not
  affect each other. MIMO is time-division (TDM), code-division (PMCW) or Doppler-division (`DDMMIMO`); no BPM.
- **Tracker** works in the range–azimuth plane, does not unwrap aliased
  velocity (open issue [#23](https://github.com/fahmeddd/radarbench/issues/23)), and skips detections
  without range (CW).
- **Range sidelobes:** strong targets show matched-filter or window sidelobes
  (Barker −22 dB, Hann-tapered LFM ≈ −30 dB) that a CFAR can detect as extra
  targets at the target's own speed.
- **Coffee-can sweep band is a parameter** (default 2.402–2.495 GHz, from the course's scripts): measure
  your unit's sweep; it sets the range scale.
- **Speed:** NumPy by default; the Numba engine (`pip install "radarbench[fast]"`) speeds up OS-CFAR
  and SAR backprojection, and a GPU engine (CuPy) exists but is alpha. OS-CFAR calibrates its
  threshold once per process (seconds to tens of seconds), then runs ~0.1 s per 128 × 256 frame;
  CA-CFAR is faster. SAR offers backprojection (exact, slowest), omega-k and polar-format imaging.
- **Real-data results have weak spots,** all listed on [RadarBench on real data](validation.md):
  telling sitting from standing (Glasgow) is near chance; for two of the ten people in the vital-signs
  data the heart rate reads about 3 beats/min high in a quarter of windows while marked "good"; and
  beat-to-beat timing (60 ms RMS) is less precise than the dataset authors' own processing.
