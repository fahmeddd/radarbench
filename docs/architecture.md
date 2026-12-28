# How the code is organised

For anyone who wants to change something: what each part does, where new code goes, and how a part earns the label *stable*.

## The folders

| folder | what is in it | do I need it? |
|---|---|---|
| `radarbench/` | the library: what `pip install radarbench` gives people | almost every change goes here |
| `tests/` | the tests, one or more files per module | every change comes with one |
| `docs/`, `notebooks/`, `examples/` | explanations and things to run | to explain something better |
| `validation/` | scores the library on real recordings | only to check a claim about real data |
| `benchmarks/` | one-off timing runs and comparisons | rarely |
| `packaging/`, `scripts/` | the Studio installers, small helper scripts | rarely |

The library never imports `validation/`, `tests/` or `benchmarks/`, so you can ignore them until you need them.

## The main path

A radar sends a signal, and the echo comes back as numbers. Everything in the middle of the library turns those numbers into answers, one step after another:

| step | question it answers | module |
|---|---|---|
| waveform | what was sent, so what does a delay or a phase mean? | `waveforms` |
| range and Doppler FFTs | how far, and how fast? | `processing` |
| CFAR | which cells hold more than noise? | `cfar` |
| detection | where exactly inside the cell, and how sure? | `detection` |
| angle | from which direction? | `angle` |
| point cloud | which points belong to one object? | `pointcloud` |
| tracking | which object is the same as a moment ago? | `tracking_gnn` (default), `tracking` |

`pipeline` runs these steps in one call. `registry` lets you swap any of them for your own function, by name, without touching the library.

**A step only knows the steps before it.** `processing` does not import `tracking`; `angle` does not know which radar the data came from. That keeps each file readable on its own. Please keep it that way.

## The rest, by purpose

| purpose | modules |
|---|---|
| more ways to find a direction | `angle_doatools`, `angle_cleansc`, `angle_srp` (ports of other libraries), `beamforming` |
| other processing chains | `ti_style` (as TI documents it), `points3d` (3-D points while the radar moves), `sar` (images) |
| what is it? | `roadusers` (from points), `microdoppler` (from fine motion), `dronebird` (drone or not), `twoviews` (points and range-Doppler picture together), `ml` (making training data) |
| a radar that moves | `platform` (where it is), `egomotion` (its own speed from echoes), `scanning` (turning beams) |
| the world, simulated | `simulate`, `shapes3d` and `shapes3d_vehicles` (echoes from 3-D models), `antenna`, `phasenoise`, `clutter`, `multipath`, `interference`, `inject` (made-up targets in real data) |
| theory and planning | `budget`, `detection_theory`, `ambiguity` |
| filters and trackers from elsewhere | `filters_filterpy`, `tracking_stonesoup` |
| applications | `vitals`, `coffeecan` |
| getting data in | `devices` (one file per radar family), `datasets`, `live`, `aeris10`, `calibration` |
| judging results | `metrics`, `bench`, `maturity` |
| speed | `accel` |
| looking at it | `view` (the `radarbench view` command), `plotting`, `studio` (the desktop app) |

### Inside Studio

`radarbench/studio/` keeps what it computes apart from what it shows, so everything but the window runs and is tested without a screen.

| to change | file |
|---|---|
| what a chain can be set to | `chain.py`; its box in the window: `chain_panel.py` |
| opening scenarios and recordings | `sources.py`; the dialog: `open_dialog.py` |
| running A and B | `run.py` (no window), `worker.py` (in the background of the window) |
| the metrics table, who wins, the quality gate | `scores.py`; for tracks: `tracks.py` |
| loading plug-ins and explaining their errors | `plugins.py` |
| SAR mode | `sar_images.py` |
| the plots | `views.py`, and `geometry.py` for the numbers they draw |
| the window itself | `app.py`; cards and sizes: `layout.py`; colours: `theme.py`; Present mode: `present.py` |
| help texts, and Blip | `help.py`, `blip.py` |

`core.py` only gathers the names from the files without a window.

## Where does my change go?

| you want to | put it in | and test it in |
|---|---|---|
| read another radar's files | a new file in `radarbench/devices/` ([guide](devices.md#4-tutorial-add-your-own-radar-about-50-lines)) | `tests/test_devices_<family>.py` |
| add a CFAR, window or angle method | the module of that step | the matching `tests/test_<step>*.py`, on noise and on a target you placed |
| port a method from another library | its own module, `<step>_<library>.py`, with the licence in `THIRD_PARTY_LICENSES` | against stored outputs of the original (`golden.json`) |
| score something on real recordings | `validation/<dataset>.py` | `tests/test_validation_<topic>.py`, marked `realdata` |
| explain something better | `docs/` | `mkdocs build --strict` |

A new top-level module also needs an entry in `radarbench/maturity.py`, a line in the module table of [What's inside](inside.md) and a place on this page. Tests check all three, so you cannot forget.

## Rules every module follows

* **Signs.** Positive velocity means moving away. x is to the right, y straight ahead, z up. Azimuth is positive to the right.
* **Units** are SI: metres, seconds, m/s, Hz. Angles in names end in `_deg` when they are degrees.
* **Only NumPy is required.** Anything else (SciPy, LightGBM, PyTorch) is imported inside the function that needs it, and named in an extra in `pyproject.toml`.
* **The module's docstring starts from first principles**: what the quantity is, why the method works, what goes wrong.
* **Lines** are at most 120 characters, 130 at the very most; imports are sorted. `ruff check .` tells you, and `ruff check --fix .` repairs most of it.

## How a part becomes *stable*

*Alpha* means it runs. *Beta* means it matches theory. *Stable* means it was proven on real recordings. The path from beta to stable is always the same:

1. **Tune** on some recordings. Look at them as much as you like.
2. **Write the bar**: which numbers count as passing, and which new recordings will decide. Commit it **before** opening them (`tests/evidence/<topic>/bar.json`).
3. **Held-out step**: score the new recordings once.
4. **Final exam**: only if every rule was met, score a last set, once.
5. **A separate check** works the headline numbers out again with different code.

If a rule is missed, that is the result. It is written down, and the part stays beta. A bar is never edited; a better one is a new file, and needs new recordings. The files are explained in
[tests/evidence](https://github.com/fahmeddd/radarbench/blob/main/tests/evidence/README.md), all labels are listed under [what's proven](maturity.md), and the tests on real recordings are described [here](validation.md).

This is strict on purpose. More than once a method that looked right in simulation failed on the first real recording.
