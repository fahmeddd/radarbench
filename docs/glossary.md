# Radar glossary

This glossary explains the words used across the RadarBench tutorials in plain
language, from first principles. Each entry links to the tutorial section that
goes through the term in depth. Conventions follow the rest of the docs: positive
radial velocity means moving away from the radar, and range is measured along the
line of sight.

## Aliasing

When a target's radial velocity exceeds `±λ/(4T_c)`, the phase step from chirp to
chirp passes half a circle and the Doppler fast Fourier transform (FFT) reports a
wrong velocity. With a limit of 10 m/s, 12 m/s away reads as 8 m/s closer, and 23 m/s
away reads as 3 m/s away: the speed goes round and round in steps of twice the limit. See
[Tutorial 1: speed with many chirps](tutorials/01_first_frame.md#speed-with-many-chirps).

## Azimuth

Azimuth is the target's left-right angle measured from boresight in the horizontal
plane, with positive angles to the right and negative to the left. It is
estimated from the phase difference between receive antennas. See
[Tutorial 3: direction from a phase difference](tutorials/03_angle_point_clouds.md#1-direction-from-a-phase-difference).

## Beam squint

A phase-steered beam is set for one design frequency, but the phase needed to
point at an angle depends on frequency, so a wide chirp makes the beam wander
during each sweep. True time delay aligns all frequencies at once and removes the
squint. See
[Tutorial 12: wide chirps and beam squint](tutorials/12_beamforming.md#6-wide-chirps-and-beam-squint).

## Beamforming

Beamforming combines the signals from several receive antennas with complex
weights so that echoes from one direction add in phase while echoes from other
directions partly cancel. Steering the weights across candidate angles turns an
antenna array into a directional receiver. See
[Tutorial 12: a beam is a weighted sum](tutorials/12_beamforming.md#1-a-beam-is-a-weighted-sum).

## Beat frequency

In a frequency-modulated continuous-wave (FMCW) radar the received echo is mixed
with the transmitted chirp, leaving a steady difference tone called the beat
frequency. For a target at range `R` it is `f_beat = 2SR/c`, where `S` is the chirp
slope and `c` is the speed of light, so measuring a frequency measures distance.
See
[Tutorial 1: range with a chirp](tutorials/01_first_frame.md#range-with-an-fmcw-chirp).

## Bin

A bin is one discrete cell of a Fourier transform: a range bin covers a distance
step `ΔR = c/(2B)`, where `B` is the sampled bandwidth, and a Doppler bin covers a
velocity step `Δv = λ/(2MT_c)`. Returns are assigned to the nearest bin, and
interpolation refines the estimate between bins when the signal is strong enough.
See
[Tutorial 1: range FFT, then Doppler FFT](tutorials/01_first_frame.md#4-range-fft-then-doppler-fft).

## Boresight

Boresight is the direction straight ahead of the antenna, where it sends and hears best. Angles are counted
from it: 0° is boresight, and in RadarBench positive azimuth is to the right. See
[Tutorial 3: angle finding](tutorials/03_angle_point_clouds.md).

## Carrier frequency

The carrier frequency `f_c` is the radio frequency at which the radar transmits,
and in RadarBench's FMCW model it is the frequency at the first analogue-to-digital
converter (ADC) sample of each chirp. Velocity uses the centre of the sampled
sweep rather than the start, because the range fast Fourier transform (FFT)
averages the echo phase across the sweep. See
[Tutorial 1: which frequency sets the velocity?](tutorials/01_first_frame.md#6-one-subtle-point-which-frequency-sets-the-velocity).

## Cell-averaging CFAR

Cell-averaging constant false alarm rate (CA-CFAR) estimates the local noise level
by averaging a ring of training cells around each cell under test, skipping guard
cells next to it. The cell is declared a detection when its power exceeds the
estimated noise times a threshold factor `α` chosen for the desired false-alarm
probability. See
[Tutorial 2: cell-averaging CFAR](tutorials/02_range_doppler_cfar.md#3-cell-averaging-cfar).

## CFAR detection

Constant false alarm rate (CFAR) detection compares every range-Doppler cell with
a threshold derived from the surrounding noise, so the false-alarm rate stays near
the requested value even when the noise floor changes across the map. It avoids a
single fixed threshold that would fail in a louder part of the scene. See
[Tutorial 2: the detection problem](tutorials/02_range_doppler_cfar.md#1-the-detection-problem).

## Chirp

A chirp is a frequency-modulated continuous-wave (FMCW) ramp whose frequency rises
linearly from one frequency to another over the chirp duration. Mixing the echo
with the transmitted chirp turns the echo delay into a beat frequency, which the
range fast Fourier transform (FFT) converts into distance. See
[Tutorial 1: range with a chirp](tutorials/01_first_frame.md#range-with-an-fmcw-chirp).

## Clustering (DBSCAN)

Clustering groups nearby detections into objects, and DBSCAN (Density-Based
Spatial Clustering of Applications with Noise) is the density-based method used in
Tutorial 3. It grows clusters from dense regions and marks isolated points as
noise, so a point cloud becomes a list of candidate objects. See
[Tutorial 3: clustering points into objects](tutorials/03_angle_point_clouds.md#5-clustering-points-into-objects-dbscan).

## Clutter

Clutter is real echo from objects the radar does not care about, such as ground,
sea, rain and buildings, rather than receiver noise. It is coherent within a chirp
like a target and can be much stronger than a weak target, so detectors and
filters must suppress or model it. See
[Tutorial 11: clutter is real echo](tutorials/11_clutter_multipath.md#1-clutter-is-real-echo-the-radar-equation-for-a-patch-of-ground).

## Decibel (dB)

A decibel is a way to write a ratio of two powers: `dB = 10 log10(P1 / P2)`. So +3 dB is about twice the power,
+10 dB ten times, +20 dB a hundred times, and −10 dB a tenth. Echo strengths differ by factors of millions, and
decibels turn those into small numbers that can be added: 10 times stronger and then 100 times stronger is
10 + 20 = 30 dB. See [Tutorial 1: simulate one frame](tutorials/01_first_frame.md#3-simulate-one-frame).

## Detection probability (Pd)

The probability of detection, written Pd, is the fraction of opportunities in
which a real target in a cell rises above the detector threshold. It trades off
against the false-alarm probability (Pfa): lowering the threshold raises Pd and
also raises Pfa. See
[Tutorial 2: the detection problem](tutorials/02_range_doppler_cfar.md#1-the-detection-problem).

## Doppler frequency

When a target moves along the line of sight at radial velocity `v`, the echo phase
shifts by a constant amount from chirp to chirp; that phase ramp is a tone at the
Doppler frequency `f_D = 2v/λ`. The Doppler fast Fourier transform (FFT) across
chirps measures `f_D`, and therefore radial velocity. See
[Tutorial 1: speed with many chirps](tutorials/01_first_frame.md#speed-with-many-chirps).

## Dwell time

Dwell time (or coherent processing interval) is the total time spanned by one
frame of chirps, equal to the number of chirps times the chirp repetition period.
For example, 128 chirps with a 50 µs period give `128 × 50 µs = 6.40 ms` of
observation. See
[Tutorial 1: describe the radar](tutorials/01_first_frame.md#2-describe-the-radar).

## Ego-motion

Ego-motion is the radar platform's own velocity, inferred because stationary
objects appear to have Doppler shifts that vary with their bearing when the radar
moves. Estimating ego-motion lets the tracker separate the platform's motion from
genuinely moving targets. See
[Ego-motion: why parked cars seem to move](egomotion.md#1-why-parked-cars-seem-to-move).

## False-alarm probability (Pfa)

The probability of false alarm, written Pfa, is the chance that a cell containing
only noise crosses the detector threshold and is reported as a target. Radar
design fixes Pfa first, then sets the threshold to achieve it. See
[Tutorial 2: the detection problem](tutorials/02_range_doppler_cfar.md#1-the-detection-problem).

## Fast Fourier Transform (FFT)

The Fast Fourier Transform (FFT) is the algorithm that converts time-domain
samples into frequency components. In a frequency-modulated continuous-wave
(FMCW) radar, an FFT across samples within each chirp gives range, and an FFT
across chirps gives Doppler velocity. See
[Tutorial 1: range FFT, then Doppler FFT](tutorials/01_first_frame.md#4-range-fft-then-doppler-fft).

## Frame

A frame is one measurement: the burst of chirps or pulses that is turned into one range-Doppler map. A car radar's
frame lasts a few milliseconds and comes 10 to 30 times per second. The time the burst takes is the
[dwell time](#dwell-time). See [Tutorial 1: simulate one frame](tutorials/01_first_frame.md#3-simulate-one-frame).

## Grating lobe

A grating lobe is an extra full-strength beam direction that appears when antenna
elements are spaced wider than half a wavelength, because two different arrival
angles produce the same phase pattern. Keeping spacing at half a wavelength or
less avoids grating lobes across the visible field of view. See
[Tutorial 3: direction from a phase difference](tutorials/03_angle_point_clouds.md#1-direction-from-a-phase-difference).

## Guard cell

A guard cell is a cell immediately next to the cell under test that is excluded
from the local noise estimate because a target's energy spills into its neighbours
and would bias the estimate upward. Guard cells are part of the constant false
alarm rate (CFAR) window, between the cell under test and the training cells. See
[Tutorial 2: cell-averaging CFAR](tutorials/02_range_doppler_cfar.md#3-cell-averaging-cfar).

## I/Q

I/Q means in-phase (I) and quadrature (Q), the two real samples that together
represent a complex-valued radar signal and preserve both amplitude and phase. A
moving reflector traces a circle in the I/Q plane, which is how RadarBench turns
phase into small displacements. See
[Tutorial 13: from I/Q to millimetres](tutorials/13_vital_signs.md#2-from-iq-to-millimetres-fix-the-circle-first).

## Kalman filter

A Kalman filter tracks an object by predicting its next state from a motion model
and then blending that prediction with the new measurement according to their
uncertainties. It maintains a covariance that captures how uncertain the state is
and how errors are correlated. See
[Tutorial 4: the Kalman filter, in words](tutorials/04_tracking.md#3-the-kalman-filter-in-words).

## Leakage

Two different things have this name. *Transmitter leakage* is the part of the radar's own signal that goes straight
from the transmitting into the receiving antenna: it looks like a strong object at 0 m
([settings for real data](devices.md#settings-for-real-data)). *Spectral leakage* is the part of a strong peak that an
FFT spreads over the bins around it; a [window](#window) keeps it small.

## Micro-Doppler

Micro-Doppler is the spread of Doppler frequencies produced by parts of an object
that move relative to its body, such as a drone's spinning rotor blades or a
person's swinging arms. A rigid car gives a narrow Doppler line, while a rotating
blade sweeps a wide band from body velocity minus tip speed to body velocity plus
tip speed. See [Tutorial 5: the physics](tutorials/05_micro_doppler.md#1-the-physics).

## Moving Target Indicator (MTI)

A moving target indicator (MTI) filter suppresses stationary and slowly moving
clutter by subtracting samples or chirps from their neighbours, so echoes that do
not change cancel out. A target with a different Doppler shift survives the
subtraction, except a slow one close to zero velocity, and one so fast that its phase
turns a whole number of times between pulses (a *blind speed*).
See
[Tutorial 11: clutter's Doppler spread and the MTI canceller](tutorials/11_clutter_multipath.md#4-clutters-doppler-spread-and-the-mti-canceller).

## Multipath

Multipath occurs when an echo reaches the radar by more than one path, typically a
direct path plus a reflection from the ground or sea. The two copies add or cancel
with range, producing fading peaks and nulls that can make a low target disappear
or appear much brighter. See
[Tutorial 11: a calm sea is a mirror](tutorials/11_clutter_multipath.md#6-a-calm-sea-is-a-mirror-two-ray-lobing).

## MUSIC

MUSIC (Multiple Signal Classification) is a super-resolution angle-finding method
that estimates the antennas' covariance matrix and finds angles where the steering
vector is perpendicular to the noise subspace. It separates sources closer than
one beamwidth when enough snapshots are available. See
[Tutorial 3: super-resolution MUSIC](tutorials/03_angle_point_clouds.md#3-super-resolution-music-splits-what-the-beam-cannot).

## Null steering

Null steering chooses array weights that keep the gain in a look direction nearly
unchanged while placing a deep response zero in one or more known interference
directions. The weights are adjusted as little as possible, which protects the
wanted beam while rejecting the interferer. See
[Tutorial 12: putting a null where you want it](tutorials/12_beamforming.md#3-putting-a-null-where-you-want-it).

## Phase

Phase is the angle of a sinusoidal or complex signal, and a radar measures distance
changes by how much the echo's phase rotates. For example, a 77 GHz radio wave has
wavelength `λ = c/f = 299,792,458 / (77 × 10^9) ≈ 3.89 mm`, and the round-trip
phase turns once fully when the target moves by *half* a wavelength, 1.95 mm, because
the wave travels the extra distance twice, out and back. So radar can measure movements
of a small fraction of a millimetre. See
[Tutorial 1: what a radar actually does](tutorials/01_first_frame.md#1-what-a-radar-actually-does).

## Point cloud

A point cloud is the set of detections from one frame, each placed in three
dimensions using range, azimuth and elevation. Clustering and tracking then turn
the cloud into objects and tracks. See
[Tutorial 3: from detections to a 3-D point cloud](tutorials/03_angle_point_clouds.md#4-from-detections-to-a-3-d-point-cloud).

## Radial velocity

Radial velocity is the component of a target's velocity along the line of sight to
the radar, measured by Doppler shift, with positive values meaning the target is
moving away. Motion sideways to the radar produces little or no Doppler shift even
when the target is moving fast. See
[Tutorial 1: speed with many chirps](tutorials/01_first_frame.md#speed-with-many-chirps).

## Range resolution

Range resolution `ΔR` is the smallest separation at which two targets can be told
apart in range, given by `ΔR = c/(2B)` where `B` is the sampled bandwidth. For a
sampled bandwidth of 768 MHz, `ΔR = 299,792,458 / (2 × 768 × 10^6) ≈ 0.195 m`.
See
[Tutorial 1: range with a chirp](tutorials/01_first_frame.md#range-with-an-fmcw-chirp).

## Range-Doppler coupling

Range-Doppler coupling is the small range error caused because a moving target's
Doppler shift adds to its beat frequency, so the range fast Fourier transform
(FFT) reads it slightly farther away or closer. The pipeline corrects it using the
velocity already measured by the Doppler FFT. See
[Tutorial 1: the whole chain and the check against truth](tutorials/01_first_frame.md#5-the-whole-chain-in-one-call-and-the-check-against-truth).

## Range-Doppler map

A range-Doppler map is a two-dimensional grid of power values indexed by Doppler
velocity and range, produced by applying a fast Fourier transform (FFT) across
samples within each chirp and then across chirps. Bright cells indicate echoes,
and constant false alarm rate (CFAR) detection searches this map for targets. See
[Tutorial 1: range FFT, then Doppler FFT](tutorials/01_first_frame.md#4-range-fft-then-doppler-fft).

## Sidelobe

A sidelobe is a secondary patch of gain or spectral leakage away from the main
beam or main peak, and strong echoes in a sidelobe can leak into other bins or
directions. Tapers or windows lower sidelobes at the cost of a slightly wider main
peak. See
[Tutorial 12: tapers and low sidelobes](tutorials/12_beamforming.md#2-tapers-trading-a-little-width-for-low-sidelobes).

## Signal-to-noise ratio (SNR)

Signal-to-noise ratio (SNR) compares echo power with receiver noise power, usually
expressed in decibels (dB) as `10 log10(signal power / noise power)`. Fast Fourier
transform (FFT) processing gain adds coherent signal power faster than random
noise power, so a weak echo can rise well above the noise floor after the range
and Doppler transforms. See
[Tutorial 1: simulate one frame](tutorials/01_first_frame.md#3-simulate-one-frame).

## Spectrogram

A spectrogram is an image of Doppler velocity against time made by taking a
short-time Fourier transform over overlapping windows of the slow-time signal.
Longer windows resolve velocity more finely, while shorter windows follow fast
changes in time. See
[Tutorial 5: a spectrogram of a drone](tutorials/05_micro_doppler.md#2-a-spectrogram-of-a-drone).

## Static clutter removal

Static clutter removal subtracts the average chirp from every chirp, removing
echoes that are identical from chirp to chirp, such as walls and other stationary
objects. It places a notch at zero radial velocity, so anything exactly stationary
in the radar frame disappears too. See
[Tutorial 2: remove what does not move](tutorials/02_range_doppler_cfar.md#step-1-remove-what-does-not-move).

## Synthetic Aperture Radar (SAR)

Synthetic aperture radar (SAR) moves a small antenna along a track and combines the
echoes with their phases undone, synthesizing a much larger effective aperture.
This produces a sharp two-dimensional image whose cross-range resolution improves
with the length of the track. See
[Tutorial 9: the radar and the rail](tutorials/09_sar.md#1-the-radar-and-the-rail).

## Taper

A taper multiplies array elements or Fourier transform samples by weights that are
largest in the middle and smaller at the edges, trading a wider main lobe for much
lower sidelobes. Common examples include Hann and Taylor windows. See
[Tutorial 12: tapers](tutorials/12_beamforming.md#2-tapers-trading-a-little-width-for-low-sidelobes).

## Track

A track is the running estimate of an object's state over time, maintained by a
tracker that predicts the next position, associates new detections with existing
tracks and filters out one-frame false alarms. A new detection starts a tentative
track, which is confirmed only after enough consistent hits. See
[Tutorial 4: why track?](tutorials/04_tracking.md#1-why-track).

## Training cell

Training cells are the surrounding cells whose average power estimates the local
noise level in a constant false alarm rate (CFAR) detector. They sit on either side
of the guard cells so the target's own spread does not contaminate the noise
estimate. See
[Tutorial 2: cell-averaging CFAR](tutorials/02_range_doppler_cfar.md#3-cell-averaging-cfar).

## Two-ray lobing

Two-ray lobing is the interference pattern created when a direct echo and a
ground- or sea-reflected echo add at the radar, producing alternating peaks and
deep nulls with range. On a calm sea the reflection is strong and the nulls can
nearly cancel a low target. See
[Tutorial 11: a calm sea is a mirror](tutorials/11_clutter_multipath.md#6-a-calm-sea-is-a-mirror-two-ray-lobing).

## Unambiguous range

Unambiguous range is the largest range the radar can tell apart from a shorter one. For
chirps it is where the beat frequency stops being distinct, `f_max c/(2S)` for a slope `S`, where `f_max` is
the sample rate for complex in-phase and quadrature (I/Q) sampling or half the
sample rate for a real analogue-to-digital converter (ADC). For a 10 MHz complex
sampling rate and a 30 MHz/µs slope, the limit is
`10 × 10^6 × 299,792,458 / (2 × 30 × 10^12) ≈ 50.0 m`. See
[Tutorial 1: describe the radar](tutorials/01_first_frame.md#2-describe-the-radar).

## Unambiguous velocity

Unambiguous velocity is the largest radial speed the radar can measure without
aliasing, given for complex sampling across chirps by `±λ/(4T_c)`, where `T_c` is
the chirp period and `λ` is the wavelength. Speeds beyond that limit do not disappear: they
read as another speed inside it, often with the opposite sign (see *Aliasing*). See
[Tutorial 1: speed with many chirps](tutorials/01_first_frame.md#speed-with-many-chirps).

## Window

A window fades the start and the end of the samples out before an FFT. An FFT treats the samples as if they repeated
for ever, and where the end does not fit the start, the jump spreads a strong echo over many bins. Fading removes the
jump, at the cost of a slightly wider peak. The Hann window is the usual choice. See
[Tutorial 1: range FFT, then Doppler FFT](tutorials/01_first_frame.md#4-range-fft-then-doppler-fft).
