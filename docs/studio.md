# RadarBench Studio — user guide

!!! warning "Beta"
    Checked so far: On all 15 built-in scenes, the points, the range-Doppler map, its axes and the score table in the window equal the library's own answer to the last digit shown. Runs and lays out correctly on Windows, Mac and Linux at screen sizes from 1024 px to 4K (automated tests). Not yet proven: Use by real people on their own computers and recordings. The SAR and tracking views have not been compared number by number. See [what's proven, and what's not yet](maturity.md).

RadarBench Studio is a desktop app for one job: **finding out whether a change to
the radar signal-processing chain is actually an improvement.** You write a new
version of one processing stage (say, a new CFAR detector) as a small Python
file, run it next to the stock chain on exactly the same data, and read off the
numbers: how many targets each finds, how many false alarms each makes, how far
their range, **velocity (Doppler vs truth)** and angle are from the truth, and
how long each takes.

To see it without clicking anything, this command runs a comparison in an
invisible window and saves a picture of it:
`radarbench-studio --screenshot studio.png --scenario crowded_street_77ghz --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean`

---

## 1. The idea: A/B testing (first principles)

A radar processing chain is a sequence of steps. Each takes the output of the
one before:

| # | Stage | What it does, in one sentence |
|---|---|---|
| 1 | **Clutter removal** | Subtract what is identical in every chirp/pulse — echoes from things that do not move (walls, parked cars). |
| 2 | Range FFT | Turn each chirp's echo into "power versus distance". |
| 3 | Doppler FFT | Compare the phase of each distance cell from chirp to chirp: a steady phase step means motion, which gives radial velocity. |
| 4 | **CFAR detector** | Decide which (range, velocity) cells hold a target by comparing each with an estimate of the local noise. |
| 5 | **Angle estimator** | Compare the phase across receive antennas to find each target's direction. |
| 6 | **Detection filter** | Optional clean-up of the final list of detections. |

The **bold** stages are *pluggable*: you can swap them for your own function.

To judge a change you need a fair comparison: **the same input** through two
chains that differ only in that change.

* **Chain A — baseline**: usually the stock settings.
* **Chain B — candidate**: your change.

Studio feeds every frame (one "dwell" of chirps) to both chains at once, so A
and B see identical numbers. With a **simulated scenario** the true position
and speed of every target are known, so each chain is scored objectively:

| Metric | Meaning | Better is |
|---|---|---|
| `pd` | probability of detection: the fraction of (target, frame) pairs that were found | higher |
| `false_per_frame` | detections that match no real object, per frame | lower |
| `range_rmse` | typical range error of found targets (root-mean-square), m | lower |
| `velocity_rmse` | typical radial-velocity error: the Doppler measurement vs the true speed, m/s | lower |
| `angle_rmse` | typical azimuth error, degrees | lower |
| `detections_per_frame` | how many detections per frame (the only count available for recordings) | — |
| `mean_ms` | processing time per frame | lower |

"Root-mean-square" error = square each error, average, take the square root;
it is the size of a typical error, with big misses weighted more.

The "better" column only marks a winner when the difference is meaningful: any
change in `pd` or false alarms, more than 5 % for the errors, and more than
20 % for the time (timing jumps with whatever else the computer is doing).
**One frame can be luck — trust the totals over many frames** (use the
*Frames* box to run more).

For the error rows, "meaningful" also means bigger than 1/20 of a resolution
bin: an FFT bin is the finest step the radar can separate, and peak
interpolation refines it to roughly a twentieth, so two chains that differ by
less are equally good.

**Like-for-like errors.** Each chain's RMSE averages over the targets *it*
found. If B also finds a weak target hiding next to a strong one, that target
is measured less precisely (low signal-to-noise ratio), so B's overall RMSE can
rise even though B is no worse on any target A also found. When the pd differs,
Studio therefore also prints the errors on the (frame, target) pairs that
**both** chains found, and batch mode's quality gate uses those.

A detection counts as "found" when it lies within about 3 range bins and 2
velocity bins of a true target. Objects that are real but not scored (a parked
car, a lamp post: grey crosses) count neither as hits nor as false alarms.

---

## 2. Install and launch

There are two ways to get Studio. If you have never used Python, take the first.

### Install Studio (no Python needed)

A program written in Python normally needs Python itself, plus every library it
uses, installed first. The **installer** packs all of that (a private copy of
Python, NumPy, SciPy, the Qt window toolkit and RadarBench) into one download, so
you install Studio like any other app. Nothing else on your computer changes.

1. Open the project's [Releases page](https://github.com/fahmeddd/radarbench/releases)
   and, under **Assets** of the newest release, download the file for your computer:

    | your computer | file to download |
    |---|---|
    | Windows 10 or 11 | `RadarBenchStudio-<version>-windows-x64-setup.exe` |
    | Mac with Apple silicon (M1, M2, M3, M4 ...; Apple menu > About This Mac says "Chip: Apple ...") | `RadarBenchStudio-<version>-macos-arm64.dmg` |
    | Mac with an Intel processor ("Processor: ... Intel ...") | `RadarBenchStudio-<version>-macos-x64.dmg` |
    | Linux (64-bit PC) | `RadarBenchStudio-<version>-linux-x64.tar.gz` |


2. Install it:

    - **Windows:** double-click the `setup.exe`. Windows may show a blue box, *"Windows
      protected your PC"* (SmartScreen). Click **More info**, then **Run anyway**. Then
      Next, Next, Install. Studio appears in the Start menu; it is installed for you only, so
      no administrator password is needed. To remove it: Settings > Apps > RadarBench Studio >
      Uninstall.
    - **macOS:** double-click the `.dmg`, then drag **RadarBenchStudio** onto the
      **Applications** folder in the same window. The first time, macOS refuses to open it
      ("cannot be opened because Apple cannot check it for malicious software"). Either
      **right-click** (or Control-click) the app in Applications and choose **Open**, then
      **Open** again; or, on macOS 15 Sequoia and later, where that no longer works, try to
      open it once, then go to **System Settings > Privacy & Security**, scroll down and click
      **Open Anyway**. After that it opens normally.
    - **Linux:** unpack it (`tar -xzf RadarBenchStudio-*-linux-x64.tar.gz`), then either run
      `./RadarBenchStudio/RadarBenchStudio` inside the folder, or run `./install.sh` once to add
      Studio (with Blip's icon) to your applications menu and a `radarbench-studio-app` command,
      for your user only (`./install.sh --uninstall` removes it). Qt's X11 helper libraries
      (`libxcb-cursor0` and others) are included in the download. If the window still does not
      open, read the startup log (below); on Debian or Ubuntu,
      `sudo apt install libxcb-cursor0 libxkbcommon-x11-0` usually fixes it.

**Why the warnings?** Windows and macOS trust an app when its maker has bought a
code-signing certificate and signed it. These builds are not signed (it costs money every
year), so the systems say they cannot tell who made it. The files are built from this
repository's source code by its public GitHub Actions workflow (`.github/workflows/installers.yml`),
and each one is installed and test-run there before it is published.

**Size** (the v0.4.0 release files; 1 MB = 1,000,000 bytes):

| download | size |
|---|---|
| Windows `setup.exe` | about 82 MB |
| macOS Apple silicon `.dmg` | about 91 MB |
| macOS Intel `.dmg` | about 101 MB |
| Linux `.tar.gz` | about 154 MB (about 384 MB unpacked) |

All four were built, installed and run on a test scenario automatically (run 51900519006).

Almost all of it is the Qt window toolkit, Python, NumPy and SciPy.

**If Studio does not start.** Studio opens as a normal window, with no console beside it. So
that a problem before the window appears is still visible, every start writes a short log,
`startup.log` (when and how Studio started, and the full error if it failed), and a failed
start also shows a message box saying where the log is:

| system | startup log |
|---|---|
| Windows | `%LOCALAPPDATA%\RadarBench Studio\logs\startup.log` |
| macOS | `~/Library/Logs/RadarBench Studio/startup.log` |
| Linux | `~/.local/state/radarbench-studio/startup.log` |

For terminal use (`--batch`, `--list`, `--help`) the app also has a console launcher,
`RadarBenchStudio-cli` (Windows: `RadarBenchStudio-cli.exe` in the install folder; macOS:
`RadarBenchStudio.app/Contents/MacOS/RadarBenchStudio-cli`; Linux: next to `RadarBenchStudio`,
or the `radarbench-studio-app` command after `./install.sh`).

The installed app has every built-in feature. Optional extras that are not included
(PyTorch for `radarbench.ml`, Numba speed-ups, the Stone Soup backend) need the Python way.

### Install with pip (for programmers)

Studio needs two extra packages: PySide6 (the Qt window toolkit) and pyqtgraph
(fast plots). The processing itself stays pure NumPy (SciPy is used when present, e.g. by
the default tracker and the ported angle methods).

**Windows** (Command Prompt or PowerShell, in the folder where you unpacked radarbench):

```bat
py -m pip install -e ".[studio]"
radarbench-studio
```

If `radarbench-studio` is "not recognized", Python's Scripts folder is not on your
PATH; use `py -m radarbench.studio` instead (it is the same program).

**macOS / Linux:**

```bash
pip install -e ".[studio]"
radarbench-studio            # or: python -m radarbench.studio
```

Useful start options (all optional):

```bash
radarbench-studio --scenario crowded_street_77ghz --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean
radarbench-studio --list     # scenarios and every registered stage, then exit
```

**Screen sizes.** Studio opens at a size that fits your screen and works from a
1024-pixel-wide laptop up to a 4K monitor, including Windows display scaling
(125 %, 150 %) and Retina Macs:

- On a big monitor the plots sit in two columns. On a laptop (for example a
  Dell XPS 13 at Windows' default 150 % scaling) the plots stay in two columns
  but the metrics table and the per-frame chart each get a full row, so no
  column is cut off. In a narrow window everything stacks in one column and the
  area scrolls, so no plot is squeezed into a sliver.
- Drag the edge between the settings column and the plots to make either wider.
- Drag the line above the log to give the plots more height.
- Hide Blip with **View > Blip** for more room.

**Two looks.** **View > Theme** switches between *Modern* (the default) and *Apple II
terminal*: black glass, green phosphor text, square corners, the `]` prompt of Apple II
BASIC with a blinking block cursor, and faint CRT scanlines (turn those off under
**View > Theme > CRT scanlines**). Range-Doppler maps and SAR images turn green too. Chain
A stays blue and chain B orange in both looks, so the plots mean the same thing either way;
"better" cells use inverse video, the Apple II's own way of highlighting. Studio remembers
your choice. Blip changes with it, and turns phosphor green too. To start in it:
`radarbench-studio --theme apple2`.

The terminal look uses a monospace font. If you have an Apple II font installed (for
example *Print Char 21* or *PR Number 3*), Studio uses it; otherwise it falls back to your
system's monospace font. The cursor stays still if **View > Reduce motion** is ticked.

![RadarBench Studio in the Apple II terminal look](img/studio/02_apple2_theme.png)

---

## 3. A first comparison (5 minutes)

1. Start Studio. The **Source** box shows *Scenario* `street_77ghz`; its
   description says what is in the scene.
2. Pick scenario **`crowded_street_77ghz`**. It contains close pairs of
   targets, where a strong target can hide a weak neighbour.
3. Chain A: leave everything as it is (`ca` = cell-averaging CFAR).
4. Click **Open plugin...** and choose `examples/plugins/trimmed_mean_cfar.py`.
   The log says `loaded trimmed_mean_cfar.py: cfar/trimmed_mean`.
5. Chain B: set **CFAR detector** to `trimmed_mean`.
6. Click **Run A vs B**. Frames appear as they are processed (the window stays
   responsive; **Stop** ends the run early).
7. Read the **Metrics** table: B finds every target (`pd` 1.000) where A misses
   two (`pd` 0.818), with no extra false alarms.
8. Find out *why* in the **CFAR cut**: it shows the power along velocity at one
   range bin (pick it with the spin box; it is the pink dashed line on the maps)
   with **both thresholds**. Wherever the power rises above a chain's dashed
   threshold, that chain declares a detection. Near a strong target, A's
   threshold (blue) jumps up — the strong target sits in A's training cells and
   inflates its noise estimate ("masking"). B's (orange) stays low.
9. Use **▶** (play / pause), **‹** and **›** (step back / forward) or the slider to look at other frames.

Hover over any control or view title (the "(?)" marks) for a plain-language
explanation. **Help → How A/B testing works** repeats the essentials.

### The views

| View | What you see |
|---|---|
| Range-Doppler A / B | colour = echo power (dB) over radial velocity (along the bottom, + = moving away) and range (up the side). Circles = this chain's detections, white crosses = true targets, grey crosses = real but unscored objects. |
| CFAR cut | power vs velocity at the chosen range bin, plus both chains' thresholds. |
| Top-down | the radar at (0, 0) looking up the y axis; A's detections (blue circles), B's (orange squares), truth (crosses). |
| Metrics | the summary over all processed frames; green = the better chain on that row. **File → Copy metrics table** copies it as text. |
| Per-frame | detections (solid) and false alarms (dashed) per frame for both chains; the dotted line is the number of true targets. |
| Log | plugin loading, errors (with line numbers), and the final table. |

### Present mode: for a class or a meeting

Press **F5** (or **View → Present on the whole screen**). One plot fills the screen, in letters that can be read from the back row, and every object says how far away it is and how fast it moves *as measured*; the crosses show where it
really is.

![Present mode: a large range-Doppler map in which each found object has a caption such as "motorbike 34.0 m, -6.5 m/s"](img/studio/present.png)

| Key | |
|---|---|
| Space | play or pause |
| ← → | one frame back or on |
| M | the other view: distance and speed, or from above |
| C | the other chain |
| Esc | back to Studio |

### Meet Blip (your guide)

Blip is RadarBench's pixel-art lab robot. It lives in the panel on the right
with Scope, its pet oscilloscope, and explains what you just did, one short
idea at a time:

| You do this | Blip tells you |
|---|---|
| open Studio | what A/B testing is: same data, two chains, so any difference comes from your change |
| pick a scenario / open a recording | what is on screen, and whether there is truth to score against |
| change a chain setting | what that stage does from first principles, and what the option you picked changes |
| run A vs B | which chain did better on detections, false alarms, range error **and** velocity error, and whether each difference is real or within noise (the same tests the Metrics table uses) |
| load a plugin | how to try it fairly (chain B only, chain A stock) |
| switch to SAR | why a moving rail makes a sharp image, and why a still scene has no velocity to score |
| hit an error | what happened, kindly, and what to try |

**Next tip** cycles through general radar tips. Blip blinks now and then,
Scope's trace wiggles, and Blip hops when a new tip appears.

* **View > Blip** hides or shows the panel; Studio remembers your choice.
* **View > Reduce motion** keeps Blip still (also remembered).
* A welcome window may appear on the first starts. It never blocks the app;
  tick **Don't show again** to stop it.
* Blip works offline, uses no CPU while hidden or minimised, and does not
  exist in batch mode (`--batch`).
* The tip texts are a plain table in `radarbench/studio/blip.py` (`TIPS`); edit
  them there. The stage explanations reuse the tooltip texts in
  `radarbench/studio/help.py`, so tooltips and Blip never disagree.

---

## 3b. More chain options, and how far to trust each

Below the stock settings each chain has a few more. Every one is **off by default**, and with
the defaults a chain gives exactly the numbers it gave before these options existed (a test
checks this).

**How far to trust a choice.** Hover over any setting: the last line of the tooltip says how
well the current choice is proven, taken from RadarBench's
[maturity registry](maturity.md): *stable* (proven on real radar data within a stated scope),
*stable, re-audit pending* (stable, with some evidence boxes still open), *beta* (matches
theory and simulations with known truth), *alpha* (runs; do not trust its numbers yet), or
*... but not this combination* (the part is stable, but your settings as a whole are not what
was proven; the line says what differs). Studio itself is alpha.

**CFAR is judged as a whole.** CFAR's stable claim (see [maturity](maturity.md), "CFAR
detectors") covers one combination: a built-in CFAR (ca, os or log), `equalise=on`,
`looks=balanced`, `neighbours=0`, no signal gate, and a Pfa from 1e-3 to 1e-5, measured on the
TI AWR1843. Studio's default Pfa, 1e-6, is *reported, not validated*, and the default chain does
not equalise or balance, so the stock chain is **not** inside the claim. The tooltip says
"within its stable claim" only when every item holds, and otherwise lists what differs, for
example *"Pfa 1e-6: reported, not validated; looks=channels: outside the stable claim"*.

**Angle method (ported).** Each detection's direction comes from the phase step between
antennas (section 1). *default* keeps the Angle estimator above. The other names are methods
ported from published libraries and checked to give those libraries' answers: from doatools.py
(`doatools_bartlett`, `doatools_mvdr`, `doatools_music`, `min_norm`, `doatools_root_music`,
`doatools_esprit`, `esprit_tls`, `cml`, `aml`, `wsf`), Acoular's `clean_sc` and
pyroomacoustics' `srp_phat`. They need antennas evenly spaced on one horizontal line and use
the detected cell and its 3 x 3 neighbours as snapshots (several looks at the same echo).
They are stable as verified ports; how accurate they are on real data is reported, not claimed.

**CFAR equalise.** On a real radar the noise is not equally strong at every range; the CFAR's
training cells then mix quiet and loud ranges and the false-alarm rate rises. `equalise=on`
divides each range column by its own noise level first.

**CFAR looks.** The power map adds K channels' powers. If all K carry equal, independent noise,
the sum follows a known curve (Gamma(K)) and the CFAR threshold is set from it. Where one
channel carries extra noise (a spur on one receiver), the sum behaves like *fewer* looks, its
tail is heavier, and false alarms pile up in that range column.

- `channels` (default): assume K looks everywhere.
- `measured`: measure each range column's looks from the channels and raise the threshold where
  they are fewer (alone it under-corrects unequal channels).
- `balanced`: first give every channel the same noise level in those columns, then measure again.
  This is the configuration CFAR's stable claim is about (with the other conditions above).
- `neighbours=2` (with `balanced`) also balances two columns on each side, because the range
  window spreads a column's extra noise into its neighbours. `signal_gate=0.5` keeps K in a
  column where no channel dominates, as for a real echo spread in Doppler (a wheel, a fan),
  so the threshold is not raised right where a target is. Both are opt-in and not part of
  the stable claim. Recordings that hold ready-made maps (no channels) cannot use `looks`.

**Windows.** The range and Doppler window lists include *blackmanharris* and *nuttall*
(4-term, highest sidelobes about -92 dB and -98 dB), for a weak target next to a very strong one.

**Tracker.** *gnn* (default, a port of Stone Soup's GNN; stable) or *radarbench*
(RadarBench's own; beta), whose *association* (gnn / jpda / nn) and *motion* (cv / ct / imm /
adaptive) settings are selectable. RadarBench's EKF and IMM steps are shown equal to the
verified FilterPy port (`radarbench.filters_filterpy`) where the maths is the same; that port is
a separate module for your own scripts, and the trackers do not use it.

![Chain B's new settings at 1280 x 800](img/studio/03_new_options.png)

---

## 4. Writing your own stage (a plugin)

A plugin is an ordinary Python file. Put it in your **plugins folder** —
`~/.radarbench/plugins`, which on Windows is `C:\Users\<you>\.radarbench\plugins`
(create it if it does not exist) — or load it from anywhere with
**Open plugin...**. **Folder...** changes which folder is scanned.

The smallest possible plugin (`examples/plugins/my_first_plugin.py`):

```python
import numpy as np
from radarbench.cfar import CFARResult
from radarbench.detection_theory import threshold_from_pfa
from radarbench.registry import register

@register("cfar", "fixed_threshold", description="one global threshold")
def fixed_threshold(power, ctx):
    k = ctx.n_integrated                                  # receivers whose powers were added
    noise = np.median(power) * k / threshold_from_pfa(0.5, k)  # half of all noise cells lie above the median
    factor = threshold_from_pfa(ctx.settings.pfa, k) / k  # how far above the noise only a share pfa lies
    thr = np.full_like(power, factor * noise)
    return CFARResult(mask=power > thr, threshold=thr, noise=np.full_like(power, noise),
                      alpha=factor, n_train=power.size)
```

Rules:

* `@register(kind, name, description=...)` — `kind` is `clutter`, `cfar`,
  `angle` or `detections`; `name` is what appears in the dropdown; the
  description is its tooltip.
* The function gets the stage's input and `ctx` (a
  `radarbench.registry.StageContext`): `ctx.settings` (all knobs: `pfa`,
  `cfar_guard`, ...), `ctx.guard` / `ctx.train` (the cells actually to use),
  `ctx.exclude` (cells a CFAR should not train on), `ctx.n_integrated`,
  `ctx.range_axis`, `ctx.velocity_axis`, `ctx.rd_cube`, `ctx.frame_index`
  (for multi-frame ideas) and `ctx.wf` (the radar).

| kind | input | return |
|---|---|---|
| `clutter` | raw cube `(n_rx, n_pulses, n_fast)` | cube, same n_rx and n_fast |
| `cfar` | power map `(n_doppler, n_range)` | `CFARResult` (lets Studio draw your threshold) or a bool mask |
| `angle` | channel vector `(n_rx,)` | `(azimuth_deg, elevation_deg)` |
| `detections` | `list[Detection]` | `list[Detection]` |

* Edit the file, press **Reload**: the new version replaces the old one; no
  restart. Files whose names start with `_` are skipped.
* **Hot reload:** with *Auto-reload when a plugin file is saved* ticked (the
  default), Studio watches your plugin files and folder and re-imports a file
  the moment you save it in your editor. A save during a run waits until the
  run ends, so code is never swapped under a running chain.
* **Mistakes never crash Studio.** A syntax error or an exception while
  importing, or an exception while processing, is explained in plain words in
  the log and summarised in a red box under the plugin buttons: *where* (your
  file and line), *what* (the Python error), *what it usually means*, and what
  the stage receives and must return. For example:

  ```
  ERROR in chain B (the other chain still runs):
  plugin stages in this chain: cfar=crashy
  IndexError: too many indices for array: array is 2-dimensional, but 3 were indexed
    where: crash_plugin.py, line 5: return power[:, :, 0] > 1
    what it usually means: An index is outside the array, or the array has fewer dimensions
    than you indexed. Print power.shape to see what you really received.
    reminder: a 'cfar' stage receives a 2-D power map shaped (n_doppler, n_range) and must
    return a CFARResult or a bool mask of the same shape.
  ```

  A file that fails to load keeps its last working version registered; the
  healthy chain still finishes; the failed chain's map says so.

### The example: trimmed-mean CFAR

`examples/plugins/trimmed_mean_cfar.py` is a genuinely different detector,
explained line by line. The stock CA-CFAR estimates the noise as the *mean* of
the training cells around each cell; one strong neighbour in those cells drags
the mean up and hides weak targets. The trimmed-mean CFAR sorts the training
cells, **throws away the strongest 25 %**, and averages the rest. Because that
makes the estimate smaller than the true noise mean, its threshold factor is
recalibrated so the false-alarm probability is still exactly the requested
Pfa (it averages the exact Gamma-distribution tail probability over simulated
noise rings — see the file). Results on `crowded_street_77ghz`: Pd 0.818 → 1.000,
same false alarms. Price: it is slower (sorting), and the first frame takes a
second or two longer while it calibrates.

---

## 5. Batch mode (no window, e.g. CI)

```bash
radarbench-studio --batch --scenario crowded_street_77ghz \
    --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean
```

prints the comparison table (including per-target Pd), a verdict and a
**quality gate**, and needs neither PySide6 nor a display. `--a` and `--b` take comma-separated
`key=value` pairs; unset keys keep the stock defaults:

| key | example | meaning |
|---|---|---|
| `clutter` | `clutter=mti1` | clutter-removal stage |
| `cfar` | `cfar=os` | CFAR stage |
| `angle` | `angle=mvdr` | angle stage |
| `detections` (or `filter`) | `detections=my_filter` | detection filter |
| `pfa` | `pfa=1e-5` | false-alarm probability |
| `guard`, `train` | `guard=2x2`, `train=4x8` | CFAR cells (velocity x range) each side |
| `os_k_frac` | `os_k_frac=0.8` | OS-CFAR rank |
| `range_window`, `doppler_window` | `doppler_window=blackmanharris` | tapers before the FFTs (also `nuttall`, `hann`, ...) |
| `angle_method` | `angle_method=doatools_root_music` | a ported angle method instead of the angle stage (section 3b) |
| `equalise` | `equalise=on` | CFAR: flatten the noise floor across range first |
| `looks` | `looks=balanced` | CFAR: `channels` (default), `measured` or `balanced` (section 3b) |
| `neighbours` | `neighbours=2` | with `looks=balanced`: also balance this many range columns each side |
| `signal_gate` | `signal_gate=0.5` | with `looks=measured` or `balanced`: keep the looks for a real, spread echo |
| `tracker`, `association`, `motion` | `motion=imm` | tracker (`gnn` default, or `radarbench`) and the RadarBench tracker's settings |

Other options: `--frames N`, `--plugin-dir DIR`, `--list`, and for `--screenshot` the window size
`--size 1280x800`.

Recordings work in batch mode too, through the device adapters (see section 6):

```bash
radarbench-studio --batch --file capture.bin --device aeris10 --b cfar=os
radarbench-studio --batch --file adc_data.bin --device ti-dca1000 --device-params cfg=profile.cfg --b cfar=os
```

`--device` can be left out when only one adapter matches the file name;
`--device-params` passes the adapter's settings as `key=value` pairs;
`--doppler-sign -1` flips the velocity sign (section 6).

### The quality gate (for CI)

After the table, batch mode checks whether chain B is **worse** than chain A by
more than a margin, and sets the exit code so a CI job fails on a regression:

| metric | B fails when |
|---|---|
| `pd` | B < A × (1 − margin) |
| `false_per_frame` | B > A × (1 + margin) + `--fa-margin` (default 0.1 per frame: false alarms are rare random events, so short runs differ by chance) |
| range / velocity / angle RMSE | B > A × (1 + margin) **and** by more than 1/20 of a resolution bin; compared on the targets both chains found |
| `mean_ms` | only with `--max-slowdown PCT` (timing depends on machine load) |

`--max-regression PCT` sets the margin (default 5); `--max-regression off`
disables the gate. Recordings without truth skip the gate (exit 0) and say so:
detection counts alone cannot tell which chain is better.

```
quality gate (B may be at most 5 % worse than A):
  ok   pd: A 0.818, B 1.000 (allowed: B >= 0.777)
  ok   false_per_frame: A 0.333, B 0.333 (allowed: B <= 0.45)
  ok   velocity_rmse: A 0.00441 m/s, B 0.00441 m/s (allowed: B <= 0.0195) [same 27 target-frames]
  ...
RESULT: PASS
```

Exit codes: **0** = ran and passed (or no truth to judge), **1** = error (bad
plugin, unknown stage or scenario; plugin errors are explained as in the GUI),
**2** = bad command line, **3** = chain B regressed.

`--screenshot PATH` runs the comparison in an invisible window, saves it as a
PNG and exits (`--frame N` picks the frame shown). With `--file PATH [--device NAME]`
the window (screenshot or normal launch) opens with that recording as the
source; if it cannot be read, Studio stops with an error (exit 1) instead of
quietly showing a scenario.

---

## 6. Recordings (real data)

**Open recording...** (File menu or Source box) reads data from disk. A
recording is just numbers, so Studio must know how the radar transmitted (its
waveform) to turn them into range and velocity. Recordings have **no truth**,
so the truth-based metrics read "n/a" and only detection counts and timing are
compared.

**Real radar.** A real radar hears its own transmitter, which looks like objects near 0 m. When you open a raw recording, Studio switches on
**Real radar** in both chains, which leaves that out ([why, and what it costs](devices.md#settings-for-real-data)). Untick it in one chain to
see the difference. In batch mode it is on too; `--a real_data=off` switches it off.

| File type | What to fill in |
|---|---|
| **Any radar (device adapters)** | Uses the adapters in `radarbench.devices` (one per product/format). Choose the device or leave "auto-detect from file name"; add `key=value` settings if the adapter needs them. What runs depends on what the device recorded: **raw** ADC samples → both full chains; **rd** (ready-made range-Doppler maps) → CFAR onward; **points / speed / tracks** (detections only) → detection filter + the chain's tracker (default: the Stone Soup GNN port; "Tracker" box or `tracker=radarbench` for RadarBench's own), shown in the top-down view (crosses = tracks). |
| Raw binary (FMCW cube) | chirp start frequency, bandwidth, chirp and idle time, ADC rate, receivers, chirps per frame, samples per chirp, sample format, axis order |
| TI DCA1000 `adc_data.bin` | the same FMCW values, plus the number of transmitters (TDM) |
| Coffee-can `.wav`, Doppler mode | audio samples per frame (4410 = 0.1 s). One real audio channel measures **speed but not its sign**, so Studio keeps only one half of the spectrum (the mirror half would otherwise mask targets in the CFAR) and shows the speed as a positive number. The velocity axis of 44.1 kHz audio spans about ±1.4 km/s, so the views zoom to where the echoes are (scroll, or right-click > View All, to see everything). |
| Coffee-can `.wav`, ranging mode | ramps per frame (left channel = sync, right = video) |
| AERIS-10 capture (`.bin` USB stream or GUI `.h5`) | sub-frame 0 or 1 |

**Doppler sign.** Velocity comes from the direction the echo's phase turns
from one chirp to the next. If a receiver's mixer swaps its I and Q outputs (a
wiring or firmware convention that documentation cannot always prove), the
spectrum is mirrored and everything moving away reads as approaching. The
**Doppler sign** box in *Open recording* (`--doppler-sign -1` in batch mode)
flips it; range is unchanged. Check once: record someone walking **away** from
the radar; radarbench's convention is + = receding, so their velocity must read
positive. The box is enabled for every device adapter that has a
`doppler_sign` option, for raw binary files (Studio reverses the order of the
pulses: the phase steps then run backwards, exactly as for a target at −v)
and for AERIS-10. It is greyed out, with the reason in its tooltip, where a
flip is meaningless (a single-channel coffee-can recording cannot know the
direction at all).

**Recordings with truth.** radarbench's own format (`.orad.npz`, device
`radarbench`) can store the true targets of every frame. Such recordings are
scored like scenarios (pd, false alarms, range / velocity / angle errors).
**File → Save scenario as recording** writes the current scenario this way,
so you can share exactly the data a comparison ran on.

**AERIS-10** is an open-source 10.5 GHz pulsed radar whose FPGA already does
the range and Doppler FFTs and its own CFAR. Studio therefore runs only the
**CFAR and detection filter** of chains A and B on the chosen sub-frame's
64 × 16 map; the radar's own CFAR detections are drawn as **magenta
diamonds**, with velocity unwrapped across its two pulse spacings
(staggered PRF), for comparison. Reading `.h5` files needs `pip install h5py`.

---

### Speed limit (velocity aliasing)

A radar reads speed from how far the echo's phase turns between two looks
spaced T seconds apart (phase step = 4π v T / λ). A phase is only known within
one turn, so the largest speed it can tell apart is **v_max = λ / (4T)**. A
faster target turns the phase by more than half a circle and looks like a
slower one: it *wraps around* to the other side of the velocity axis (the
wagon-wheel effect in films). Coffee-can ranging mode looks once per 40 ms
ramp, so v_max = 0.122 / (4 × 0.04) ≈ 0.77 m/s, and a person walking at 2 m/s
reads +0.47 m/s.

Studio shows a yellow **Speed limit** banner above the maps (and a `NOTE` in
batch mode) whenever v_max is below 3 m/s, or when a detection sits near the
edge of the velocity axis where wrapped targets land. Hover over it for the
explanation. To measure faster targets, look more often (shorter T) or use a
mode made for speed, such as the coffee-can radar's Doppler mode.

---

## 7. SAR imaging

**What SAR is (first principles).** A small antenna cannot separate two
objects at the same distance: its beam is wide. Synthetic aperture radar moves
the radar along a line (a rail, a car) and records an echo at every position.
For a point at (x, y) the distance from rail position x_p is
√((x − x_p)² + y²), and its echo phase there is −4π·distance/λ. Undoing that
expected phase and adding all positions makes a real reflector add up in phase
only at its own pixel. The rail then acts like one long antenna:
cross-range resolution ≈ λR / (2L) for a rail of length L at range R, while
range resolution stays c / (2B).

Pick **SAR imaging** in the Source box, then a simulated **SAR scene** (point
reflectors at known positions, so the images are scored) or **Open SAR
recording** for a coffee-can SAR-mode WAV (no truth: compare by eye and time).
Each chain then chooses how the image is formed:

| Control | What it changes |
|---|---|
| Image former | `backprojection` (exact, pixel by pixel, any rail shape) or `omega_k` (the same physics with FFTs; fast; needs a straight, evenly spaced rail); `sar_image` plug-ins appear here too |
| Range window | taper before the range FFT: rect = sharpest range peak but −13 dB sidelobes; Hann ≈ −31 dB sidelobes, peak ~1.6× wider |
| Aperture window | the same trade-off along the rail (cross-range); a Hann taper can merge two reflectors that rect resolves |
| Upsample | finer interpolation grid for the range profile (accuracy, not true resolution) |
| Autofocus | estimates and removes phase errors from imperfect rail positions |

Views: the two images (dB below each image's own peak; cyan crosses = truth),
cuts through one reflector along cross-range and range (the dashed cyan lines
are the theoretical −3 dB width), and an image-quality table: reflectors
found, peak position errors, measured −3 dB resolution against theory, peak and
integrated sidelobe ratios (`pslr_db` is the worse of the two cuts) and time.
A SAR image is of a stationary scene, so there is no velocity row: something
that moves appears displaced along the rail instead.

Batch mode: `radarbench-studio --batch --sar-scene coffee_can_close_pair --a aperture_window=rect --b aperture_window=hann`
(keys: `sar_image`, `window`, `aperture_window`, `upsample`, `autofocus`;
`--sar-file X.wav` for a recording). The gate fails (exit 3) if B finds
fewer reflectors, places them worse, has coarser resolution beyond the margin,
or sidelobes more than 1 dB higher. That example fails on purpose: the Hann
taper merges the close pair into one peak.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| "needs PySide6 and pyqtgraph" | `pip install "radarbench[studio]"` (or `pip install PySide6 pyqtgraph`) |
| My plugin is not in the dropdown | Check the red box and the log: did it load? Is `kind` right? Save again (auto-reload) or press **Reload**. |
| Batch mode exits with code 3 | Chain B regressed beyond `--max-regression`; the `FAIL` lines say on which metric. |
| A target reads a speed that is far too low | It probably exceeds the speed limit and wraps around: see the yellow banner and "Speed limit" above. |
| Everything moves the wrong way in a recording | Set **Doppler sign** to −1 (see section 6). |
| "no cfar stage called ..." in batch mode | pass the file with `--plugin`, or put it in `~/.radarbench/plugins` |
| `os` CFAR: first run is slow | it calibrates its threshold once per process (Monte Carlo); later runs are fast |
| A recording shows nothing sensible | the waveform values are probably wrong: check a target at a known distance first |
