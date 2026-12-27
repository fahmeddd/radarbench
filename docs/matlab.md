# MATLAB and RadarBench

RadarBench reads raw data from `.mat` files and writes files that MATLAB opens with `load`. Below that, a table of which MATLAB function matches which
RadarBench function. Needs SciPy (`pip install scipy`); version 7.3 files need `pip install "radarbench[hdf5]"`.

## From MATLAB to RadarBench

A `.mat` file holds arrays, but not how the radar was set. So you say that once:

```text
import radarbench as rb
from radarbench.devices import open_recording

radar = rb.FMCW(fc=77e9, bandwidth=600e6, chirp_duration=40e-6, sample_rate=8e6, n_samples=256, n_chirps=64, n_rx=4)
for frame in open_recording("run1.mat", waveform=radar):
    for d in rb.RadarPipeline(radar).process(frame.raw).detections:
        print(d.range, d.velocity, d.angle_deg)
```

By default the array is taken as MathWorks' *radar data cube*: samples x receivers x pulses. For any other order, name the axes:
`dims=("fast", "pulse", "rx", "tx")`. With several arrays in the file, `variable="adc"` picks one, `variable="run.adc"` a field of a struct.

**Check two things on the first file:**

- **Range.** MATLAB's `dechirp(x, xref)` gives the sign RadarBench expects. If a target appears at *maximum range minus its distance*, the signals were mixed the other way
  round: add `conjugate=True`.
- **Left and right.** MATLAB counts azimuth to the left, RadarBench to the right, and `phased.ULA` numbers its elements from right to left. Add `mirror=True` for data from such an array.
  With several transmitters, give the real antenna positions in the waveform instead (x to the right).

## From RadarBench to MATLAB

```python
import radarbench as rb
from radarbench.devices import open_recording
from radarbench.devices.matlab import write_matlab

radar = rb.FMCW(fc=77e9, bandwidth=600e6, chirp_duration=40e-6, sample_rate=8e6, n_samples=256, n_chirps=64, n_rx=4)
raw = rb.simulate_frame(radar, [rb.Target(range=20, velocity=-3, angle_deg=10, snr_db=5)], rng=0)
path = write_matlab("run1.mat", [raw], waveform=radar)

frame = next(iter(open_recording(path)))           # the file knows its own settings
d = max(rb.RadarPipeline(frame.waveform).process(frame.raw).detections, key=lambda d: d.snr_db)
print(f"range {d.range:.2f} m, velocity {d.velocity:+.2f} m/s")
assert abs(d.range - 20) < 0.05 and abs(d.velocity + 3) < 0.05
```

In MATLAB:

```matlab
s = load('run1.mat');
s.radar                                   % the settings, in SI units
plot(abs(fft(s.data(:, 1, 1, 1))))        % first receiver, first pulse, first frame
```

`data` is samples x receivers x pulses x frames. Frames with detections also give a struct `detections` with columns `frame`, `range`, `velocity`, `azimuth_deg`,
`elevation_deg` and `snr_db`.

## What matches what

The methods are the same, the defaults are not: windows, training cells and scaling differ, so numbers agree only when you set them alike.

| Task | MATLAB (Phased Array System / Radar / Sensor Fusion toolboxes) | RadarBench |
|---|---|---|
| describe a chirp radar | `phased.FMCWWaveform` | `rb.FMCW` |
| describe a pulse | `phased.LinearFMWaveform` (*see below*), `phased.PhaseCodedWaveform` | `rb.Pulsed` with `rb.LFMPulse`, `rb.PhaseCodedPulse` |
| simulate targets | `radarTransceiver`, `phased.RadarTarget` | `rb.simulate_frame` with `rb.Target` |
| range-Doppler map | `phased.RangeDopplerResponse` | `rb.range_doppler` |
| add up pulses or antennas | `pulsint` | `rb.noncoherent_power` |
| find targets in noise | `phased.CFARDetector2D` | `rb.ca_cfar_2d`, `rb.os_cfar_2d` |
| SNR needed for a detection | `albersheim`, `rocpfa` | `rb.albersheim_snr_db`, `rb.pd_from_snr` |
| radar equation: how far | `radareqrng` | `rb.max_detection_range` |
| steering vector | `steervec` | `rb.steering_vector` |
| direction finding | `phased.MUSICEstimator`, `phased.ESPRITEstimator` | `rb.music_spectrum`, `rb.esprit` |
| adaptive beam: its weights | `mvdrweights` | `radarbench.beamforming.mvdr_weights` |
| adaptive beam: a spectrum over angle | `phased.MVDREstimator` | `rb.mvdr_spectrum` |
| ambiguity function | `ambgfun` | `rb.ambiguity_function` |
| group detections | `clusterDBSCAN` | `rb.dbscan` |
| follow several objects | `trackerGNN` | `rb.GNNTracker` |

**Chirped pulses start elsewhere.** `phased.LinearFMWaveform` sweeps from 0 to the bandwidth by default, `rb.LFMPulse` from minus half to plus half of it. Mixed up, every
distance comes out short by a quarter of the pulse's length in space, 375 m for a 5 µs pulse. Set `'SweepInterval','Symmetric'` in MATLAB.

## How far it is checked

Raw frames of a TI AWR1843 that their owners published as `.mat` files read identically to RadarBench's validated loader, and echoes built by hand with MATLAB's `dechirp` formula
give the right range, speed and side. No file has yet been exchanged with a running MATLAB; if you try one, [tell us](https://github.com/fahmeddd/radarbench/issues) how it went.
