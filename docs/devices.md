# Supported radars and recording formats

!!! danger "Alpha"
    16 of 24 device readers have not yet read a real file from their radar (so far the MIT coffee-can readers, the TI DCA1000, MATLAB, CARRADA and RadarScenes readers have), so don't trust their numbers yet. Check range *and* velocity, including its sign, on a known target before relying on one. See [what's proven, and what's not yet](maturity.md).

radarbench reads data from many radars through **device adapters**
(`radarbench/devices/`). Each adapter turns one product's files or stream into
`radarbench.devices.Frame` objects, so the rest of radarbench (pipeline, CFAR,
tracker, point clouds, Studio) works the same whatever radar made the data.

```python
from radarbench.devices import list_devices, guess_device, open_recording

print(list_devices())                        # every adapter: (name, kind, description)
print(guess_device("capture.bin"))           # which adapters recognise this file
for frame in open_recording("adc_data.bin", device="ti-dca1000", cfg="profile.cfg"):
    ...                                      # frame.raw + frame.waveform -> RadarPipeline
```

## See a recording with one command

```bash
pip install "radarbench[plot]"
radarbench view adc_data_Raw_0.bin
```

It works out which radar made the file, processes whatever the radar did not do itself, prints the objects it followed, and opens a window with a play button. This is a person walking toward a TI IWR6843
([H. Sevinç and L. Seyfi](https://doi.org/10.5281/zenodo.25006900), CC BY 4.0):

![Left: a range-Doppler map with the echoes of a walking person circled. Right: the same scene from above, with an orange dot for the person and faint rings for his echoes off the walls](img/view.png)

```text
adc_data_P02_Walking0_Raw_0.bin: 50 frames, 3.9 s, read as ti-dca1000
radar: 60.5 GHz, distance up to 16.7 m, speed up to ±27.0 m/s
points: 15.0 per frame (closer than 0.50 m left out, where the radar hears itself: --min-range 0 keeps them)

object   seen from   to        distance           speed (+ = moving away)
     1       0.3 s     3.9 s     4.8 ->   1.5 m     -1.0 m/s
    10       2.2 s     3.9 s    15.8 ->  13.7 m     -1.2 m/s
     5       1.3 s     2.7 s     6.6 ->   6.3 m     -0.3 m/s
    11       2.5 s     3.9 s    14.2 ->  11.1 m     -2.1 m/s
    14       2.7 s     3.9 s     3.3 ->   2.7 m     -0.9 m/s
     2       1.0 s     1.5 s     1.3 ->   1.5 m     +0.7 m/s
8 more are likely echoes of these by way of a wall: farther, weaker, moving along.
```

The person is object 1. Where do the others come from? Indoors, part of his echo reaches the radar by way of a wall. That way is longer, so the copy looks farther away. The view marks a track as a likely wall echo when a nearer object

* moves at the same time and in the same direction, and at least about as fast, and
* is much stronger: by 10 dB, after taking out that echoes fade with the 4th power of distance.

It is a guess, so nothing is dropped: likely echoes are drawn as faint rings. On 18 recordings with one person, not used to set the rule, the objects per frame went from 7.2 to 2.6. On four outdoor recordings with labels, also not used, 3 of 4,391 real
objects were taken for an echo, and none of the 1,814 people. In the recordings used to set it, one car in eleven was. Someone small who walks behind something big, the same way, can be taken for its echo.

| Option | |
|---|---|
| `--save walk.gif` | write a film (`.gif`, `.mp4`) or one picture (`.png`) instead of opening a window |
| `--device ti-dca1000` | which radar made it, if the file name does not say; `radarbench devices` lists them |
| `--cfg profile.cfg` | TI: the settings file, if there is no `_LogFile.txt` beside the recording |
| `--frames 0` | read all of it (default: the first 300 frames) |
| `--min-range 0` | also show what is closer than 0.5 m |
| `--text` | only the words |

In Python: `radarbench.view.read(path)`, `describe`, `draw` and `save`.

### Settings for real data

The view uses `PipelineSettings.for_recordings(waveform)`. So does Studio when you open a raw recording, and so should your own code for a real radar. Why: a radar sends and listens at the same time, so part of what it sends goes straight from the transmit antenna into the receivers. That
"echo" has travelled almost no distance, so it sits near 0 m, thousands of times stronger than a person's, and its slow noise looks like movement. A simulated radar has none of this, and the plain settings are made for one.

| per frame, 10 recordings of people walking and running | plain settings | for recordings |
|---|---|---|
| points closer than 0.5 m | **17.2** | 0.0 |
| points farther than 0.5 m | 21.3 | 16.8 |

On five car-radar recordings with labels (TI AWR1843), the labelled people, cyclists, cars and trucks were found just as often with both, except one car: in 45 of 81 frames instead of 46. (In a sixth recording the labelled objects were found with neither.) Points at 0 m and in the last range step went from between 5 and 10 per frame to fewer than 0.1.

The limits: an object closer than 0.5 m is hidden, unless you pass `min_range=0`, and echoes by way of the walls stay among the points, because they are real echoes.

---

## The readers

**Hardware status: the two MIT coffee-can readers and the TI DCA1000 reader have been checked on real
radar recordings** (`hardware_verified = True`; for TI see [a real TI board](validation/25_a_real_ti_board.md)). The ASTERIX reader was compared
with two independent decoders on real records. Every adapter was
written from the vendor's public documentation or open-source code. It is
tested on files built byte for byte from that documentation, and (for raw
data) on simulated targets whose range and velocity are known. The table says
what to check first when you try a real unit.

---

## 1. From bytes to a radar cube (first principles)

A radar file is just a long row of bytes. To turn it into something you can
measure range and speed from, a reader has to answer five questions. Every
adapter in radarbench is these five answers written down for one product.

### 1.1 How big is one number, and in which byte order?

An ADC (analog-to-digital converter) turns the received voltage into integers.
A 16-bit ADC gives values -32768..32767 stored in two bytes. "Little-endian"
means the low byte comes first: the bytes `34 12` mean 0x1234 = 4660. Some
chips pack 12-bit samples three bytes for two samples (Infineon FIFO). A JSON
or text format (OmniPreSense) prints numbers as characters instead.

```python
import numpy as np
words = np.frombuffer(data, dtype="<i2")     # "<" little-endian, "i2" 16-bit signed
```

### 1.2 Real or complex (I/Q)?

A *real* ADC records one number per instant. A *complex* (I/Q) receiver
records two: I (in-phase) and Q (quadrature, 90 degrees shifted). With I/Q you
can tell a positive frequency from a negative one. In radar, that is the
difference between a target coming towards you and one going away. Formats
interleave I and Q differently: TI's DCA1000 sends `I0 I1 Q0 Q1` (two samples'
I then their Q), SigMF `cf32_le` sends `I Q I Q ...`.

```python
z = words[0::2] + 1j * words[1::2]          # for plain I Q I Q interleaving
```

### 1.3 In what order were receivers, chirps and samples written?

A radar frame is three-dimensional: **receiver** (which antenna) x **pulse or
chirp** (slow time, one per transmission) x **sample** (fast time, within one
transmission). The file stores this 3-D block as a flat row, and the format
says which index changes fastest. radarbench always wants the cube in the order
`(n_rx, n_pulses, n_samples)`:

```python
cube = z.reshape(n_chirps, n_rx, n_samples).transpose(1, 0, 2)  # file: chirp > rx > sample
```

Get this wrong and the data are scrambled. Range and Doppler come out as
noise, which is why every adapter has a byte-exact test.

### 1.4 What waveform made these samples?

Numbers alone do not give metres. For an FMCW (frequency-modulated continuous
wave) radar, the transmitter sweeps its frequency upward at a **slope** S
(Hz per second). An echo from range R arrives tau = 2R/c later, so when it is
mixed with the transmitter it leaves a **beat tone** at f_b = S * tau. Range
is therefore

    R = c * f_b / (2 * S)

The adapter reads the slope, sample rate, start frequency, chirp timing and
antenna layout from the device's configuration (a TI `.cfg`, an Infineon JSON,
a header). It describes them as a radarbench `Waveform` (`FMCW`, `TDMMIMO`,
`Pulsed`, `CWDoppler`), and the pipeline uses that to label range and velocity
bins.

**Which frequency is fc?** Adapters set `fc` = the transmit frequency **at the
first ADC sample** (TI: `startFreq + slope * adcStartTime`; Phaser:
`output_freq + slope * 10 % of the ramp`; BGT60: the lower frequency). Why it
matters: from one chirp to the next, a target moving at v changes its delay by
2vT/c, and each sample's phase moves by 2*pi*f*(that change), where f is the
frequency *at that sample*. The range FFT averages over all samples, so the
phase step follows the **centre** of the sampled sweep, fc + B/2. That is
`FMCW.centre_frequency`, and radarbench uses it for velocity and angle.
Using the start frequency instead makes every speed read too fast by
(fc + B/2)/fc: 3.4 % for a 58-62 GHz sweep, 0.7 % for 1 GHz at 77 GHz.
The physical antenna spacing stays fixed at the board's design frequency.

### 1.5 Which way is positive?

radarbench's conventions: **velocity + = moving away (receding)**; coordinates
are right-handed with **x to the right** when looking along boresight, **y
along boresight**, **z up**; azimuth + toward +x. Many devices use other
conventions (ROS and car datasets put x forward and y left; OmniPreSense
prints + for *approaching*). Each adapter converts and records the device's
own convention in `meta["device_convention"]`. Where documentation does not
prove the sign, the adapter takes **`doppler_sign=+1|-1`** (the same name
everywhere; Studio has one control for it). Test it with a person walking away
from the radar: the velocity must come out positive.

For raw FMCW data the flip is done by storing the chirps in reverse order:
each chirp-to-chirp phase step turns around, exactly as for a target at -v.
The adapter must then build the waveform with **`chirps_reversed=True`**. Why:
inside each chirp the echo's Doppler shift also moves the beat tone, so the
range FFT reads a moving target `v·f_c/S` too far (range-Doppler coupling), and
the pipeline subtracts that using the measured velocity. That shift and the
chirp-to-chirp step come from the same echo phase, so they agree in the order
the chirps were *recorded*. Reversing the rows flips only the step, so the
pipeline has to know about the flip, or the range moves by `2·v·f_c/S` (about
2 cm at 3 m/s for a 77 GHz, 25 MHz/µs chirp). With the flag set, a flip changes
the velocity sign and nothing else.

### 1.6 Then: the cube becomes range-Doppler

Once the cube and waveform are right, everything else is the same for every
radar: an FFT along fast time gives range (the beat tone frequency), an FFT
along slow time gives Doppler (how fast the phase rotates from chirp to chirp
gives velocity v = -f_d * wavelength / 2), and the phase differences across
receivers give angle. See `docs/theory.md`.

---

## 2. How radarbench recognises a file

`guess_device(path)` asks every adapter "is this yours?". File extensions are
shared (`.bin`, `.h5`, `.npy`, `.wav` are used by many radars), so adapters
whose extension is generic **look inside the file** before claiming it:

| Extension | Who looks, and for what |
|---|---|
| `.bin` | `aeris10`: 16 back-to-back 11-byte packets that start with 0xAA and end with 0x55 (status packets 0xBB...0x55 may sit between). Random or ADC bytes pass one packet by chance about 1 time in 65 536, so 16 in a row means the file came from the FPGA. `ti-dca1000`: name `adc_data*.bin`. `vod_radar`: inside a `radar*/` folder. `infineon-bgt60-fifo`: `*.raw.bin` / `*.bgt60.bin`. |
| `.h5` | `aeris10`: HDF5 signature plus a `frames` group holding `range_doppler_i/q` and `detections`. `acconeer-a121`: dataset `generation` = `"a121"`. `radarscenes`: the name `radar_data.h5`. |
| `.npy` / `.npz` | `adi-phaser`: a `<stem>_config.npy` sidecar. `infineon-bgt60`: a BGT60 JSON sidecar. `npy_maps`: CARRADA/RADDet folder names. |
| `.csv` | `csv-detections`: a header row with `range_m` or `velocity_mps`, or with `range`/`velocity` *plus* an angle or frame/time column (RadarBench's own `PointCloud.to_csv` files). A bare `range` column on its own is left alone, since many unrelated tables have one. |
| `.npz` (RadarSimPy) | `radarsimpy`: an `.npz` holding the `radarsimpy_meta` entry, written by `save_radarsimpy_recording` (conventionally `*.rsim.npz`). |
| `.png` | `oxford-radar`: an 8-bit greyscale PNG of the published scan size (400 x 3779), or any such PNG inside a `radar/` folder. Other PNGs are left alone; pass `device="oxford-radar"` for a scan in a different configuration. |
| `.wav` | `cw-audio` and `cw-audio-speed` claim every `.wav`. `coffeecan-ranging` adds itself when the first 10 s hold the sync square wave of a ranging/SAR recording, `coffeecan-doppler` when they do not. Several always match, so pass `device=`. |

When exactly one adapter matches, `open_recording(path)` and Studio's "Open
file" pick it without asking. Otherwise pass `device="name"`, which always
works and is the clearest habit in scripts.

---

## 3. Compatibility table

Verification: **sim** = a target simulated, encoded in the device format,
decoded and run through `RadarPipeline`, with range and velocity checked
against truth; **doc** = byte vectors built by hand from the vendor's
documented layout and decoded exactly; **real** = tested on a real recording
(so far MIT's own coffee-can files and TI's IWR6843). Most rows are also checked by independent vectors in
`tests/test_review_devices.py`, written from the format
documents rather than from the adapter. The exceptions: `coffeecan-*`,
`raw-binary` and `npy_maps` (only their own tests) and `aeris10` (independent
vectors in `tests/test_review.py`).

| Adapter (`device=`) | Radar / format | Kind | Verified | `doppler_sign` status | Known limits / check first on hardware |
|---|---|---|---|---|---|
| `ti-dca1000` | TI mmWave xWR16xx/18xx/68xx + DCA1000 `adc_data.bin` (or mmWave Studio's `..._Raw_0.bin`) + chirp `.cfg` or Studio's `..._LogFile.txt` | raw | **real** (IWR6843: [range and velocity](validation/25_a_real_ti_board.md), not angle) + sim (1-3 TX, 1-4 GHz sweeps at 77 GHz: velocity within 0.3 %, range, angle) + doc | raw beat sign follows from physics; option to flip (reverses chirp order and TX order) | complex ADC only (real-ADC lane layout not supported); antenna spacing = lambda/2 at `design_freq` (default: `fc`, first ADC sample; set your board's design frequency for exact angles); check IQ swap (`conjugate=True` if a target appears at max_range - R) |
| `ti-uart` | TI mmWave demo UART TLV stream (SDK 1-3, L-SDK, people-counting TLVs 1010-1021, 301) | points (+rd heatmap, tracks) | doc | assumed + = receding (TI does not state it; their visualisers use it); option | `x_sign` for the side of +x; TLV 1020 SNR is a linear ratio (`meta["snr_db_is"]`); points without TLV 7 have no SNR |
| `infineon-bgt60` | Infineon XENSIV BGT60 frames from the Radar SDK (`.npy`/`.npz` + JSON) | raw | sim (58-62 GHz 4 GHz sweep: velocity within 0.3 %, range, angle; down-chirps) + doc | **proven** from physics (real beat signal); option kept | assumes the configured band is the one swept while sampling; BGT60TR13C receivers are not a uniform line: pass `rx_positions` before trusting angles |
| `infineon-bgt60-fifo` | BGT60 raw FIFO dump (`uint16` or packed 12-bit) | raw | sim + doc | as above | interleave order and packing: check on a real dump |
| `adi-phaser` | ADI CN0566 Phaser, ADI's `Range_Doppler_Plot.py` `.npy` + `_config.npy` | raw | sim (velocity within 0.3 %, range) + doc | derived from ADI's code, unproven on hardware; option | two channels are 4-element sub-arrays 6 cm apart: angle from two channels has grating lobes; IF-tone phase may jump at the 2^18-sample buffer wrap |
| `sigmf` | any SDR radar recording in SigMF (Pluto, USRP, HackRF, GNU Radio) | raw | sim (77 GHz 4 GHz FMCW round trip) + doc | depends on your radio; `doppler_sign` and `conjugate` | timing (`pri_samples`, `pulse_offset`) must be exact to the sample; radarbench writes `core:frequency` = centre of the sampled sweep (SigMF "centre frequency"), exact `fc` inside `radarbench:waveform` |
| `radarbench` | radarbench native `.orad.npz` | any | sim (exact round trip) | radarbench convention by construction | none known |
| `acconeer-a121` | Acconeer A121 60 GHz pulsed coherent radar, Exploration Tool `.h5` | raw | sim + doc | phase sign undocumented, assumed; option | sweep-rate fallback when not stored |
| `omnipresense-ops` | OmniPreSense OPS24x/OPS243 text output (log or live serial) | speed | doc | sensor prints + = approaching (inferred, not documented); converted; option | no SNR (`meta["snr_db_is"]`); magnitude only when enabled |
| `cw-audio`, `cw-audio-speed` | CW Doppler modules (HB100 etc.) recorded as WAV, mono or I/Q stereo | raw / speed | sim | I/Q wiring not standardised; option (conjugates) | mono gives speed without sign; HB100 carrier varies per unit |
| `aeris10` | AERIS-10 (PLFM_RADAR) USB capture `.bin` or GUI `.h5` | rd (+detections) | sim (re-implemented FPGA frame) + doc | hardware sign unproven (receiver may mirror the spectrum); option | 64 x 32 maps only; range quantised to 24 m bins |
| `coffeecan-ranging`, `coffeecan-doppler` | MIT coffee-can radar WAV (sync + video; PCM 8-32 bit or float, any rate) | raw | sim + **real** (MIT's own recordings) | not applicable: one real channel gives speed without sign | ranging: set your unit's sweep (`preset`, `f_start`/`f_stop`), 16 ramps per frame by default; Doppler: carrier defaults to the course's 2.495 GHz (measure yours) |
| `raw-binary` | any flat binary ADC file you describe | raw | sim | you describe the data; flip with your waveform | you must know the layout |
| `rosbag2` | ROS 2 bags (sqlite3 `.db3`, `.mcap`): PointCloud2, radar_msgs RadarScan/RadarTracks; also `sensor_msgs/Image` (range-Doppler, 32FC1) and `vision_msgs/Detection3DArray` ([naming objects](validation/24_two_views.md)) | points / tracks | doc | REP does not state it; assumed + = receding; option | ROS 1 `.bag` not read; `snr_db` from the first of snr/intensity/power/rcs/amplitude (`meta["snr_db_is"]` unless it is an SNR) |
| `nuscenes_radar` | nuScenes radar `.pcd` | points | doc | dataset sign assumed; option | `snr_db` holds RCS (dBsm) |
| `vod_radar` | View-of-Delft radar `.bin` | points | doc | assumed; option | `snr_db` holds RCS |
| `radarscenes` | RadarScenes `radar_data.h5` | points | doc | assumed; option (`azimuth_sign` too) | `snr_db` holds RCS |
| `csv-detections` | any CSV detection list: one row per detection (range, radial velocity, azimuth, elevation, SNR, optional 1-sigma stds), grouped into frames by `frame` or `t`; also RadarBench's own point-cloud CSVs (contributed by GitHub user ShashankS1011, PR #15) | points | sim (tracker follows range and velocity) | you state it: `doppler_sign` and `azimuth_sign` (+1 = RadarBench convention) | units via `range_unit` / `speed_unit`; column names via `columns=`; no SNR column gives `meta["snr_db_is"]` |
| `asterix` | ASTERIX category 048 (detections, edition 1.32) and 062 (tracks, edition 1.21), plain file or `.pcap` capture of UDP | points / tracks | doc + every field compared with two independent decoders on real records | the standard recommends + = receding but leaves it to each radar; `doppler_sign` | range step 7.2 m and speed step 1 m/s in category 048; no date in the time; other categories are skipped with a warning; see [below](#asterix-in-and-out) |
| `radarsimpy` | RadarSimPy simulation saved by RadarBench (`.rsim.npz`) | raw | sim (documented signal model; RadarSimPy itself never imported, GPL) + doc | documented: FMCW as is, CW/pulsed conjugated; option | run `check_convention` once on your RadarSimPy version; no down-chirps, `gate_delay` or CDM; see [RadarSimPy simulations](radarsimpy.md) |
| `matlab` | MATLAB `.mat` raw data (v5-7.3), and files written by `write_matlab` | raw | real AWR1843 frames read as by the validated loader + echoes built with MATLAB's `dechirp` formula; no exchange with a running MATLAB yet | `dechirp` gives RadarBench's sign; `conjugate`, `doppler_sign` | you give the waveform and, if not samples x receivers x pulses, `dims`; see [MATLAB](matlab.md) |
| `npy_maps` | CARRADA / RADDet `.npy` maps | rd | sim (CARRADA RD) + doc | axis order, flips and sign from papers, unproven; option | angle axis assumed uniform in sin(angle) |
| `oxford-radar` | Oxford Radar RobotCar polar scan PNG (Navtech CTS350-X): one row per azimuth, 11 metadata columns (timestamp, sweep counter, valid flag), then 8-bit power per range bin | rd (range-azimuth) | doc (byte-exact PNG, peak range/azimuth vs truth) | no Doppler: `meta["velocity_available"] = False`, velocity NaN, never 0 | azimuth sign and little-endian metadata unproven on a real scan: check a target on the right reads +90 degrees (`azimuth_sign=-1` flips) and timestamps match the file name; invalid (interpolated) rows are masked NaN; needs Pillow |

### Writing detections back to CSV

`radarbench.devices.csv_detections.write_detections_csv(path, frames)` is the
companion writer to the `csv-detections` reader. Pass a sequence of
`(t, detections)` pairs, `(t, FrameResult)` pairs, bare `FrameResult`s, or
`Frame` objects; it writes the same `frame`, `t`, `range_m`, `velocity_mps`,
`azimuth_deg`, `elevation_deg`, `snr_db` columns (plus `range_std` and
`velocity_std` whenever detections carry them). Unmeasured quantities such as a
CW radar's `range` are written as empty fields rather than `0`, so reading the
file back with `open_recording(path, device="csv-detections")` restores them as
`NaN` and round-trips finite measurements at full floating-point precision.

```python
from radarbench.devices import open_recording
from radarbench.devices.csv_detections import write_detections_csv

write_detections_csv("detections.csv", [(t, res.detections) for t, res in results])
frames = list(open_recording("detections.csv", device="csv-detections"))
```

### ASTERIX in and out

ASTERIX is EUROCONTROL's public format for sending a radar's *results* to displays, trackers and recorders.
Category 048 carries detections; category 062 carries tracks. Neither holds the raw echo, so an ASTERIX file
can feed RadarBench's trackers and plots but not its range-Doppler maps, beamforming or CFAR.

```python
import radarbench as rb
from radarbench.devices import Frame, open_recording
from radarbench.devices.asterix import write_asterix

tracker, frames = rb.Tracker(), []
for f in open_recording("plots.ast", device="asterix", boresight_deg=30.0):
    frames.append(Frame(t=f.t, tracks=tracker.update(f.detections, t=f.t)))
write_asterix("tracks.ast", frames, boresight_deg=30.0, sac=1, sic=2)
```

* `boresight_deg` is where the radar points, clockwise from north. ASTERIX measures from north, RadarBench from
  where the radar looks.
* For a rotating radar pass `frame_period=` (its turn time in seconds), so that one turn makes one frame.
* **Short ranges:** category 048 counts range in steps of 7.2 m and speed in steps of 1 m/s. Category 062 uses
  0.5 m and 0.25 m/s, so send tracks when the targets are close.
* `sac` and `sic` are the sender's two identity numbers; use the ones the receiving system expects.
* To send live, `detections_to_asterix(detections, t)` and `tracks_to_asterix(tracks, t)` return blocks small
  enough for one UDP packet each: `for b in tracks_to_asterix(tracks, t): sock.sendto(b, (host, port))`.
* Checked on a real recording of five Spanish air traffic radars (`068test_rrd3.gps` from
  [reader_network](https://github.com/ifsnop/reader_network)): for 114 aircraft, the range rate read from the file agrees with
  the speed and heading each aircraft reported itself, with a median error of 2.1 m/s. Those radars send no Doppler, so
  the Doppler item itself is still untested on real data.
* `meta["records"]` keeps every item of every record, also those RadarBench does not use.

* Studio opens ASTERIX files like any other recording: its trackers run on the detections, and tracks in the file are
  drawn as the device's own.
* `examples/asterix_in_out.py` runs the whole trip: detections in, tracks out.

For research and testing. It is not certified for operational use.

### Common keys (contract v3)

* `meta["frame_number"]`, `meta["device_convention"]` on every frame.
* Maps: `rd_axes["dims"]` names the axes from `"range"`, `"doppler"`,
  `"angle"`; values in `rd_axes["range"]` (m), `rd_axes["velocity"]` (m/s,
  + receding) and `rd_axes["angle_deg"]` (degrees, + right).
* `meta["snr_db_is"]`: present when `snr_db` holds something other than a
  signal-to-noise ratio in dB (RCS, amplitude, a linear ratio, nothing).
  Why: an SNR threshold applied to RCS values would remove the wrong points.

---

## 4. Tutorial: add your own radar (about 50 lines)

Suppose your radar, a homemade 24 GHz FMCW unit, writes files like this:
an 8-byte magic `b"MYRADAR1"`; a little-endian header of `f_start`,
`slope`, `sample_rate`, `chirp_period` (four float64) and `n_rx`, `n_chirps`,
`n_samples` (three uint32); then frames of int16 I/Q pairs, in the order chirp,
receiver, sample. The adapter answers the five questions of section 1 in code:

```python
# tutorial: add-your-radar
import struct
import numpy as np
from radarbench import FMCW
from radarbench.devices import Adapter, Frame, register_device

MAGIC, HEADER = b"MYRADAR1", struct.Struct("<4d3I")


@register_device
class MyRadar(Adapter):
    """Homemade 24 GHz FMCW radar (.myr). Not tested on hardware."""

    name = "myradar"
    description = "Homemade 24 GHz FMCW radar (.myr)"
    kind = "raw"
    file_patterns = ("*.myr",)

    def matches(self, path):  # asked about EVERY file opened, so it must never raise
        if not super().matches(path):             # cheap name check first
            return False
        try:                                      # then look inside
            with open(path, "rb") as fh:
                return fh.read(8) == MAGIC
        except OSError:                           # missing file, folder, no permission
            return False

    def open(self, path, doppler_sign=1, **_):
        with open(path, "rb") as fh:
            if fh.read(8) != MAGIC:               # raise, not assert: python -O strips asserts
                raise ValueError("not a MyRadar file (wrong magic bytes)")
            f0, slope, fs, period, n_rx, n_ch, n_s = HEADER.unpack(fh.read(HEADER.size))
            data = np.frombuffer(fh.read(), dtype="<i2")         # 1.1 int16, little-endian
        wf = FMCW(fc=f0, bandwidth=slope * n_s / fs, chirp_duration=n_s / fs,
                  sample_rate=fs, n_samples=n_s, n_chirps=n_ch,  # 1.4 the waveform
                  idle_time=period - n_s / fs, n_rx=n_rx,
                  chirps_reversed=doppler_sign == -1)            # 1.5 see "Which way is positive?"
        z = data[0::2] + 1j * data[1::2]                         # 1.2 I/Q pairs
        per_frame = n_ch * n_rx * n_s
        for k in range(len(z) // per_frame):
            cube = z[k * per_frame:(k + 1) * per_frame]
            cube = cube.reshape(n_ch, n_rx, n_s).transpose(1, 0, 2)  # 1.3 -> (rx, chirp, sample)
            if doppler_sign == -1:                               # 1.5 flip by reversing slow time
                cube = cube[:, ::-1, :]
            yield Frame(t=k * n_ch * period, raw=cube, waveform=wf,
                        meta={"frame_number": k, "doppler_sign": doppler_sign,
                              "device_convention": "MyRadar I/Q, Tx*conj(Rx) beat"})
```

Then prove it with physics, not just "it runs": simulate a target, write it in
your format, read it back, and check range **and velocity** against truth.

```python
# tutorial: add-your-radar-test
from radarbench import RadarPipeline, Target, simulate_frame
from radarbench.devices import open_recording

wf = FMCW(fc=24.0e9, bandwidth=250e6, chirp_duration=256e-6, sample_rate=1e6,
          n_samples=256, n_chirps=64, idle_time=44e-6, n_rx=2)
raw = simulate_frame(wf, [Target(range=12.0, velocity=1.5, snr_db=10)], rng=0)
iq = raw.transpose(1, 0, 2).ravel() * 100                     # back to chirp > rx > sample
words = np.empty(2 * iq.size, "<i2"); words[0::2], words[1::2] = iq.real, iq.imag
path = "test.myr"
with open(path, "wb") as fh:
    fh.write(MAGIC + HEADER.pack(wf.fc, wf.slope, wf.sample_rate, wf.pri, 2, 64, 256))
    fh.write(words.tobytes())
(frame,) = open_recording(path)                                # auto-detected by matches()
det = max(RadarPipeline(frame.waveform).process(frame.raw).detections, key=lambda d: d.snr_db)
assert abs(det.range - 12.0) < wf.range_resolution
assert abs(det.velocity - 1.5) < wf.velocity_resolution / 2   # Doppler vs truth, sign included
```

Checklist before you share it: put the documentation URLs in `vendor_docs`;
leave `hardware_verified = False` until a real recording has been checked;
import optional packages inside functions; set `meta["snr_db_is"]` if your
points carry RCS or amplitude in `snr_db`. Then try one real recording with a
reflector at a known distance and a person walking away (velocity must be
positive). The full rules are in `docs/devices_contract.md`.
