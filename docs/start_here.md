# Start here

Five minutes, no radar background needed. By the end you will have run a radar
comparison in RadarBench Studio, run ten-odd lines of Python, and know where to go next.

## What RadarBench is

A **radar** sends out a radio wave and listens for echoes. How long an echo takes to come
back tells you how far away the object is; how the echo's frequency is shifted (the
**Doppler effect**) tells you how fast it is moving towards or away from you. Turning raw
echoes into "a car at 30 m, coming closer at 11 m/s" is called **signal processing**.
RadarBench is a free, open-source (MIT) toolkit for that job, in Python and NumPy. It can
also *simulate* a radar, so you always know the right answer and can check every result
against it, for distance **and** speed.

Every part of RadarBench carries one of three labels, so you know how far to trust it:

- **Alpha:** it exists and runs, but don't trust its numbers yet.
- **Beta:** its numbers match theory and simulation, within a stated tolerance; not yet proven on real radar data.
- **Stable:** proven on real radar data within a stated scope (or pure maths checked against published results).

The full list, part by part, is on [What's proven, and what's not yet](maturity.md).

## Two ways in

### (a) Studio: no Python needed

**RadarBench Studio** is a desktop app. Its installer carries everything it needs
(Python, NumPy, the Qt window toolkit), so you install it like any other app.

1. Open the [Releases page](https://github.com/fahmeddd/radarbench/releases) and, under
   **Assets** of the newest release, download the file for your computer: `...-windows-x64-setup.exe`,
   `...-macos-arm64.dmg` (Apple M1 and later), `...-macos-x64.dmg` (Intel Mac) or
   `...-linux-x64.tar.gz`.

    !!! note "Release v0.4.0 is not published yet"
        Version 0.4.0 will appear on the Releases page once it is published. Until then,
        the same installers are built by the
        [**Studio installers** workflow](https://github.com/fahmeddd/radarbench/actions/workflows/installers.yml):
        open its newest successful run and download your file from **Artifacts** at the
        bottom of the page (you need to be signed in to GitHub; each download is a `.zip`
        with the installer inside).

2. Install it:
    - **Windows:** double-click the `setup.exe`. If a blue box says *"Windows protected your
      PC"* (SmartScreen), click **More info**, then **Run anyway**.
    - **macOS:** open the `.dmg` and drag **RadarBenchStudio** onto **Applications**. The
      first time, macOS refuses to open it. Right-click (or Control-click) the app and choose
      **Open**, then **Open** again; on macOS 15 Sequoia and later, try to open it once,
      then go to **System Settings > Privacy & Security**, scroll down and click **Open Anyway**.
    - **Linux:** `tar -xzf RadarBenchStudio-*-linux-x64.tar.gz`, then run
      `./RadarBenchStudio/RadarBenchStudio`.

The warnings appear because the app is not code-signed (signing certificates cost money
every year), not because anything is wrong; the installers are built in public from this
repository's source. The [Studio guide](studio.md#2-install-and-launch) has the details.

### (b) Python

If you have Python 3.10 or newer:

```bash
pip install "git+https://github.com/fahmeddd/radarbench"            # the library (NumPy only)
pip install "radarbench[studio] @ git+https://github.com/fahmeddd/radarbench"   # + Studio
```

`pip install radarbench` from PyPI is coming soon. Start Studio with `radarbench-studio`.

## Your first A/B comparison in Studio

Studio answers one question: **is a change to the processing really an improvement?** It
runs the same radar data through two chains of processing steps: **A** (the stock
settings, drawn in blue) and **B** (your change, drawn in orange). Because both see
identical data and the simulator knows the truth, any difference in the scores comes from
your change and nothing else.

Here the change is the **CFAR detector**, the step that decides which echoes are real
targets. It compares each spot on the radar's picture with the noise around it. The stock
detector (`ca`, cell-averaging) averages the surroundings, so a strong neighbour inflates
the average and can hide a weak target ("masking"). The example plug-in `trimmed_mean`
throws away the loudest surroundings before averaging.

1. **Pick a scene.** Start Studio. In the **Source** box, set **Scenario** to
   `crowded_street_77ghz`: a 77 GHz car radar looking at a busy street with close pairs of
   targets. Leave **Frames** at *scenario default* (8 frames).
2. **Load the plug-in.** Click **Open plugin...** and choose
   `examples/plugins/trimmed_mean_cfar.py` (from the repository; with the installed app,
   download that one file first). The log says `loaded trimmed_mean_cfar.py: cfar/trimmed_mean`.
3. **Change chain B only.** Scroll the settings column down to **Chain B - candidate**
   (orange stripe) and set **CFAR detector** to `trimmed_mean`. Leave chain A alone.

    ![Studio before the run: chain B's CFAR detector set to trimmed_mean](img/studio/start_here_1_setup.png)

4. **Run.** Click **Run A vs B**. Frames appear as they are processed.
5. **Read the result.** In the **Metrics** table, B finds every target (`pd` 1.000) where
   A misses some (`pd` 0.818, 72 of 88 target-frames), with no extra false alarms. Use **▶**,
   **‹ ›** or the slider to step through the frames. A longer run gives slightly different
   numbers: the 14-frame animation on the README has B at about 97 % and A at about 82 %.

    ![Studio after the run: B finds every target, A misses two](img/studio/01_scenario_ab.png)

### What each panel means

| Panel | What it shows |
|---|---|
| **Range-Doppler A / B** | The radar's basic picture: distance across, radial speed up (+ = moving away), colour = echo strength. Circles are each chain's detections; white crosses are the true targets; grey crosses are real but unscored objects (a parked car). |
| **CFAR cut** | One column of that picture (one distance), with both chains' detection thresholds. A peak above a chain's dashed line is a detection. Near a strong target A's blue threshold jumps up (masking); B's orange one stays low. |
| **Top-down view** | The street seen from above, radar at the bottom: A's detections (blue circles), B's (orange squares) and the truth. |
| **Metrics A vs B** | Scores over all frames. `pd` = fraction of targets found; `false_per_frame` = detections that match nothing; `range_rmse`, `velocity_rmse`, `angle_rmse` = typical error in distance, **speed** and direction; `mean_ms` = processing time. Green marks the better chain, only when the gap is bigger than noise. |
| **Per-frame** | Detections (solid) and false alarms (dashed) in each frame; the dotted line is how many targets are really there. |
| **Blip** | The guide in the corner: explains the result in plain words. Hover over any "(?)" for help. |

## Your first 10 lines of Python

A radar of this kind (FMCW) sends frequency "chirps". The echo from an object at distance
$R$ comes back after a delay $\tau = 2R/c$ (there and back, at the speed of light $c$),
and an object moving at radial speed $v$ shifts the echo's frequency by the Doppler
frequency $f_D = 2v/\lambda$, where $\lambda$ is the wavelength (3.9 mm at 77 GHz). The
code below simulates what the radar would record, measures both, and prints them next to
the truth:

```python
import radarbench as rb

radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)   # a 77 GHz car radar
scene = [rb.Target(range=12, velocity=1.4, angle_deg=-10, snr_db=0, label="walker"),
         rb.Target(range=30, velocity=-11, angle_deg=5, snr_db=10, label="car")]  # + = moving away
raw = rb.simulate_frame(radar, scene, rng=0)        # what the radar's receiver records
result = rb.RadarPipeline(radar).process(raw)       # FFTs -> CFAR detection -> angle
truth = [t.at(radar.dwell_time / 2) for t in scene]  # where each one was mid-measurement
for d in result.detections:
    t = min(truth, key=lambda t: abs(t.range - d.range))  # the nearest true object
    print(f"{t.label:<6}  range {d.range:6.3f} m (truth {t.range:6.3f})  "
          f"speed {d.velocity:+7.3f} m/s (truth {t.velocity:+7.3f})")
```

```text
car     range 29.967 m (truth 29.965)  speed -11.004 m/s (truth -11.000)
walker  range 12.004 m (truth 12.004)  speed  +1.395 m/s (truth  +1.400)
```

Both distance and speed are right to a few millimetres (per second). The car's true range
is 29.965 m, not 30 m, because it moves 3.5 cm closer during the 6.4 ms the radar takes
to measure; the truth is taken at the middle of that time. `tests/test_start_here.py` runs
this block and checks it still prints these numbers.

## Where to go next

**Tutorials, in order.** Each one runs as written and checks its results against the
truth, speed included:

1. [Your first radar frame](tutorials/01_first_frame.md): where range and speed come from, derived from scratch.
2. [Range-Doppler and CFAR](tutorials/02_range_doppler_cfar.md): finding targets in noise.
3. [Angle finding and point clouds](tutorials/03_angle_point_clouds.md): which direction.
4. [Tracking](tutorials/04_tracking.md): following objects over time.
5. Then pick by interest from the [home page's table](index.md#where-to-start): micro-Doppler,
   the coffee-can radar you can build, real recordings, Studio plug-ins, SAR, clutter,
   beamforming, vital signs.

**How far to trust each part:** [What's proven, and what's not yet](maturity.md), and
[RadarBench on real data](validation.md) for results on public recordings, failures included.

**Contribute.** Issues labelled
[`good first issue`](https://github.com/fahmeddd/radarbench/labels/good%20first%20issue)
are small and say what physics you need, which files to touch and how to know you are done.
The [contributing guide](https://github.com/fahmeddd/radarbench/blob/main/CONTRIBUTING.md)
walks you through your first pull request.
