# 5. The full chain on raw ADC data: TI AWR1843, 77 GHz car radar

Every other section starts from data someone already processed: point clouds,
or range cells cut out around a target. This one starts from the radar's raw
samples, exactly what a TI board writes, and runs RadarBench's **standard**
chain on them with default settings: range and Doppler FFTs, static-clutter
removal, CFAR, peak grouping, angle finding, and the tracker. It is the first
check of that chain against an independent truth on a real radar.

## The dataset

"Raw ADC data of 77 GHz mmWave radar for automotive object detection" by
Xiangyu Gao, Guanbin Xing, Sumit Roy and Hui Liu (University of Washington),
on [IEEE DataPort](https://ieee-dataport.org/documents/raw-adc-data-77ghz-mmwave-radar-automotive-object-detection)
(doi 10.21227/xm40-jx59), with its format described on
[GitHub](https://github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection).
A TI AWR1843 board with two transmitters taking turns and four receivers (an
8-element virtual array), 30 frames per second, on campus roads and car parks.

In RadarBench terms (from the dataset's `config.py`): 77 GHz, 672 MHz sampled
sweep, so **22.3 cm range bins** out to 28.6 m; and because the two transmitters
take turns, speeds are unambiguous only within **±8.08 m/s** (6.3 cm/s bins).

Used here: three 30-second sequences with one labelled object each, a
pedestrian (`2019_04_09_pms1000`), a car (`cms1000`) and a cyclist
(`bms1000`), about 900 frames each. Only the radar frames and labels are read
(not the camera images). The download is one 15 GB archive; the three
sequences are about 0.9 GB each.

## Truth

The labels are **independent of the radar**: the authors made them from the
synchronised camera, by object detection plus depth estimation, then corrected
them by hand (Gao et al., RAMP-CNN, IEEE Sensors J. 2021). Depth from one
camera is coarse, so treat the range truth as good to a few tenths of a metre.
The camera judges direction (angle) better.

There are no velocity labels. The truth radial velocity here is the rate at
which the labelled range changes: a straight line through ±7 frames (0.47 s)
of the label track. That is independent of the radar's Doppler but noisy, a
few tenths of a m/s.

Three things the dataset does not state were **measured on the pedestrian
sequence, then held fixed** for the car and the cyclist (a held-out check):
the labels run 2 frames (67 ms) behind the radar frames; the radar's Doppler
needs no sign flip; and the label x axis must be negated to match the azimuth
this check computes.

*Correction (22 December 2026).* The last point is not a property of the labels, which are positive to the right. This check's waveform listed the
antennas from left to right, while the board has them from right to left. The code is corrected ([section 18](18_left_and_right.md#18-left-and-right-a-mirror-in-our-own-antenna-list-corrected)), and on this
page a positive azimuth means *right*. Range and radial velocity of detections do not depend on it.

## Scoring, and the chance level

For each labelled frame, the radar's answer is the strongest detection (or
the longest-lived confirmed track) inside a gate of ±1 m and ±8° around the
truth. But each frame has 14–20 detections (other objects, clutter, and
several echoes from one object), so some land in the gate **by luck**. To
measure that, every frame is also scored against the label from 7 s earlier:
the **chance** column. A result only means something when "found" is well
above chance.

Velocity is scored on frames where the object moves along the line of sight
faster than 0.5 m/s (slower than that, removing stationary clutter also
removes most of the object).

## Results

| sequence | what | found | chance | range error | angle error | velocity error (moving frames) | velocity sign right |
|---|---|---|---|---|---|---|---|
| pedestrian *(conventions fitted here)* | detections | 100 % | 22 % | −0.19 m | +1.9° | −0.03 m/s (spread 0.36), 521 frames | 94 % |
| | tracks | 99 % | 20 % | −0.16 m | +1.9° | +0.02 m/s (spread 0.41) | 94 % |
| cyclist *(held out)* | detections | 79 % | 0.4 % | +0.40 m | +1.3° | +0.04 m/s (spread 0.36), 569 frames | 97 % |
| | tracks | 77 % | 0.1 % | +0.36 m | +0.6° | +0.07 m/s (spread 0.54) | 98 % |
| car *(held out)* | detections | 91 % | **46 %** | +0.43 m | −3.5° | not meaningful (55 frames) | 71 % |

*Error = radar minus camera truth, median; "spread" = median absolute
deviation. With a tighter gate (±0.75 m, ±5°) the pedestrian's chance level
drops to 10 % and it is still found in 100 % of frames. The tracks rows were run again with the corrected antenna order, at the
settings they were recorded with (per-peak error bars, no iteration guard).*

**A narrow pass at today's default settings.** The evidence test asks for the right velocity sign in at least 90 % of moving frames. For the walker's
ungrouped tracks the share is **0.906**. With the old antenna order it was 0.923, but that is not a real drop: with 0.00002° of random jitter on the azimuths the
old order gives 0.902 to 0.923 and the new one 0.904 to 0.912. Either order passes by less than one point in some runs. The detections themselves stand at 0.944 in both.

What this shows:

- **The chain finds real moving people and cyclists** in raw data, far above
  chance, and measures their **velocity to within a few cm/s of the camera
  truth**, with the right sign in 92–97 % of moving frames. The remaining spread
  (about 0.4 m/s) is close to the noise of the camera-derived truth itself.
- **Range agrees within about half a metre**, about as well as single-camera
  depth allows; **angle within 1–3.5°**, with an 8-element array whose beam is
  about 14° wide.
- **The tracker follows the object** (tracked in 77–100 % of frames; the tracks rows
  were re-run after the December 2026 range-uncertainty fix) and keeps
  its radial velocity as accurate as the raw Doppler.

## Failures, honestly

- **One object, many tracks.** A walking person and a cyclist each get 5–6
  confirmed tracks (median, inside the gate): the chain tracks each echo (torso, arms,
  legs, wheels) separately. Grouping detections first fixes most of it
  ([section 6](06_angle_methods.md#6-angle-methods-calibration-and-one-track-per-object)).
- **False tracks are not measured here.** Each frame has 13–15 confirmed tracks, but
  only one object is labelled, so we cannot tell how many of the others are real
  (other people, parked cars, poles) and how many are false. CARRADA, where every
  mover is labelled, measures it ([section 7](07_cfar_false_alarms_and_false_tracks.md#7-cfar-false-alarms-and-false-tracks-carrada-77-ghz-maps)).
- **The car sequence proves little.** The car is 9–10.5 m away and mostly crosses
  sideways, moving along the line of sight faster than 0.5 m/s in only 7 % of
  frames. Stationary-clutter removal deletes most of it, and the gate catches
  other things 46 % of the time by chance.
- **The cyclist is found in 79 % of frames,** not 100 %: at 10–14 m and wide angles
  (up to 31° off boresight) it is sometimes outside the gate or too weak.
- **The truth is coarse** (camera depth), so this proves the chain at the level
  of tenths of a metre and tenths of a m/s, not centimetres. A corner reflector at
  tape-measured distances is still needed for that.

Reproduce: `radarbench.validation.raw_adc_awr1843.run_chain`, `score`,
`chance_level` and `fit_conventions` (about 100 s per sequence on one core).
