# Tutorial 8: writing a Studio plug-in to test a new algorithm

!!! warning "Beta"
    Checked so far: On all 15 built-in scenes, the points, the range-Doppler map, its axes and the score table in the window equal the library's own answer to the last digit shown. Runs and lays out correctly on Windows, Mac and Linux at screen sizes from 1024 px to 4K (automated tests). Not yet proven: Use by real people on their own computers and recordings. The SAR and tracking views have not been compared number by number. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/08_studio_plugin.ipynb)

**What you will learn:** how to turn an idea for a better processing stage
into a small Python file (a *plug-in*); how to score it against the stock
stage on the same data, objectively, with numbers for detection, false alarms,
range **and velocity** error; and how to look at the result in RadarBench
Studio.

**Before this:** [Tutorial 2](02_range_doppler_cfar.md) (CFAR and masking).

![RadarBench Studio comparing two CFAR detectors](../img/studio_ab.png)

---

## 1. The idea: an A/B test

You think you have improved a stage — say, the CFAR detector. How do you
*know*? Looking at one picture can fool you. A fair test needs:

1. **the same input** fed to two chains that differ only in your change
   (chain A = baseline, chain B = your candidate);
2. **truth**: simulated scenes where every target's position and speed are
   known, so each chain can be scored;
3. **numbers**: fraction of targets found (`Pd`), false alarms per frame,
   range error, velocity error (Doppler vs truth), angle error, time per frame;
4. **many frames**, because one frame can be luck.

`radarbench.bench` does exactly this, and Studio is a window around it.

!!! tip blip "Blip's key idea"
    Ping! One pretty picture is an anecdote. The same frames through two chains,
    scored against truth over many frames, is evidence. Scope only believes numbers.

## 2. The problem we will attack

In tutorial 2, a strong car hid a weak child in its CFAR training cells
(**masking**). The built-in scenario `crowded_street_77ghz` is full of such
pairs:

```python
import numpy as np
import radarbench as rb
from radarbench import bench, registry

scene = bench.SCENARIOS["crowded_street_77ghz"]
print(scene.description)
```

```text
Busy street, 11 movers: two pedestrians 0.6 m apart at almost the same speed, two cars 1.2 m apart, a faint child on a bike beside them, a walker next to a big bus, a jogger, a scooter, plus parked cars and a lamp post. Close pairs sit in each other's CFAR training cells, so a strong neighbour can hide a weak target (masking).
```

## 3. The candidate: smallest-of CFAR

Cell-averaging CFAR averages training cells on **both** sides of the cell
under test. If a strong target sits on one side, the average jumps.

The **smallest-of** (SO) CFAR, a textbook variant, averages the *leading*
cells (closer in range) and the *lagging* cells (farther) separately and uses
the **smaller** of the two as the noise estimate. A strong neighbour on one
side only lifts one of the two averages, and SO ignores it.

Taking the smaller of two noisy averages gives an estimate that is biased
low, so the threshold factor `α` must be larger to keep the false-alarm rate
at `Pfa`. The library's `cfar_1d(method="so")` computes that `α` for you, by
numerically integrating the exact noise tail probability over the
distribution of the smaller-of-two estimate.

The known weakness, to look for in the results: at the edge of a region of
clutter, the smaller side is the quiet one, so SO makes **more false alarms**
there; and it does not help when interferers sit on both sides.

### The plug-in

A plug-in is an ordinary Python file. Save the next block as `so_cfar.py` (in
`~/.radarbench/plugins`, or anywhere and load it with **Open plugin...** in
Studio). Running the block here registers the stage just the same.

```python
# so_cfar.py -- smallest-of CFAR along range (a RadarBench Studio plug-in)
import numpy as np

from radarbench.cfar import CFARResult, cfar_1d
from radarbench.registry import register


@register("cfar", "so_range", replace=True,
          description="Smallest-of CFAR along range: noise = the quieter of the leading/lagging windows")
def so_range(power, ctx):
    """power: (n_doppler, n_range) map of noise + echoes. ctx: settings and radar details."""
    guard, train = ctx.guard[1], ctx.train[1]          # range cells on EACH side
    rows = [cfar_1d(row, guard=guard, train=train, pfa=ctx.settings.pfa,
                    method="so", n_integrated=ctx.n_integrated)   # n_integrated: receivers summed
            for row in power]                           # one Doppler row at a time
    return CFARResult(mask=np.array([r.mask for r in rows]),
                      threshold=np.array([r.threshold for r in rows]),   # lets Studio draw it
                      noise=np.array([r.noise for r in rows]),
                      alpha=rows[0].alpha, n_train=2 * train)
```

The contract, in short:

- `@register(kind, name, description=...)`; `kind` is `"clutter"`, `"cfar"`,
  `"angle"` or `"detections"`. `name` appears in Studio's drop-down;
  `description` is its tooltip.
- A `cfar` stage receives the power map `(n_doppler, n_range)` and a context
  `ctx` (`ctx.settings.pfa`, `ctx.guard`, `ctx.train`, `ctx.n_integrated`,
  `ctx.range_axis`, `ctx.velocity_axis`, `ctx.wf` = the radar, ...).
- **Leave out `ctx.exclude`** when you measure the noise (a true/false map, or `None`): clutter removal has emptied those
  cells, so counting them makes the noise look too quiet and the false alarms too many. Then check your stage on noise
  alone: at `pfa=1e-3`, about one cell in a thousand should fire.
- It returns a `CFARResult` (mask + threshold + noise) or just a boolean mask.

The full guide is in [Studio, section 4](../studio.md#4-writing-your-own-stage-a-plugin).

```python
print("CFAR stages now available:", [name for name, _ in registry.available("cfar")])
```

```text
CFAR stages now available: ['ca', 'os', 'log', 'so_range']
```

## 4. Score it: A/B on the same frames

`bench.compare` feeds every frame to both chains and scores each against the
truth. A target counts as found when a detection lies within about 3 range
bins and 2 velocity bins of it.

```python
result = bench.compare(scene, "cfar=ca", "cfar=so_range")
print(result["table"])
```

```text
metric                                             A           B  better
------------------------------------------------------------------------
Pd (fraction of targets found)                 0.818       1.000  B
false alarms / frame                            0.12        0.12  
range RMSE (m)                                 0.003       0.005  A
velocity RMSE, Doppler vs truth (m/s)          0.004       0.008  A
angle RMSE (deg)                                0.12        0.21  A
time / frame (ms)                               27.4        41.0  A
  Pd pedestrian A                               1.00        1.00  
  Pd pedestrian B                               1.00        1.00  
  Pd car A                                      1.00        1.00  
  Pd car B                                      1.00        1.00  
  Pd bus                                        1.00        1.00  
  Pd walker by bus                              0.00        1.00  B
  Pd cyclist                                    1.00        1.00  
  Pd jogger                                     1.00        1.00  
  Pd child on bike                              0.00        1.00  B
  Pd scooter                                    1.00        1.00  
  Pd motorbike                                  1.00        1.00  
frames                                             8           8
```

How to read it:

- **Pd** rose from 0.82 to 1.00: SO found the *walker by the bus* and the
  *child on the bike*, the two targets CA lost to masking.
- **False alarms per frame** are unchanged: SO's larger `α` kept `Pfa`.
- **Velocity and range RMSE** look slightly worse for B. That is not a
  regression: the RMSE averages only over targets that were *found*, and B
  now includes the two weak, masked targets whose estimates are naturally a bit
  noisier. Always read errors together with Pd.
- **Time per frame depends on your machine.** It changes with the computer
  and with whatever else it is doing, so your `time / frame` row (and its
  `better` mark) will not match the numbers printed here, which come from one
  run on one machine. The table only marks a winner on a > 20 % difference.

!!! tip blip "Blip's warning"
    Range and velocity errors are averaged only over targets that were *found*. A
    detector that finds harder targets can show slightly larger errors while being
    better, so never read RMSE without Pd beside it.

<!-- notebook-code
# Picture it: which targets each chain found (fraction of frames)
import matplotlib.pyplot as plt
names = list(result["a"]["pd_per_target"])
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(x - 0.2, [result["a"]["pd_per_target"][n] for n in names], 0.4, label="A: ca")
ax.bar(x + 0.2, [result["b"]["pd_per_target"][n] for n in names], 0.4, label="B: so_range")
ax.set_xticks(x, names, rotation=30, ha="right")
ax.set(ylabel="Pd (fraction of frames found)", ylim=(0, 1.1)); ax.legend(); plt.tight_layout(); plt.show()
-->

![Bars per target: chain B also finds the two targets that chain A misses](../img/tutorials/08_1.png)

Let's confirm the claims with numbers rather than eyes:

```python
a, b = result["a"], result["b"]
radar = scene.waveform
assert b["pd"] >= a["pd"]                                        # finds at least as much
assert b["false_per_frame"] <= a["false_per_frame"] + 0.25       # no flood of false alarms
assert b["velocity_rmse"] < 0.25 * radar.velocity_resolution     # Doppler vs truth still sub-bin
print(f"B velocity RMSE {b['velocity_rmse'] * 100:.1f} cm/s = "
      f"{b['velocity_rmse'] / radar.velocity_resolution:.2f} of a Doppler bin; "
      f"range RMSE {b['range_rmse'] * 100:.1f} cm = {b['range_rmse'] / radar.range_resolution:.2f} of a range bin")
```

```text
B velocity RMSE 0.8 cm/s = 0.03 of a Doppler bin; range RMSE 0.5 cm = 0.02 of a range bin
```

### Is it really better? Test where it should be weak

A fair evaluation also looks for the downside. Compare against the
ordered-statistic CFAR (`os`, the stock fix for masking), and on the plain
`street_77ghz` scene:

```python
print(bench.compare(scene, "cfar=os", "cfar=so_range", labels=("OS", "SO"))["table"].split("  Pd ")[0])
plain = bench.compare(bench.SCENARIOS["street_77ghz"], "cfar=ca", "cfar=so_range")
print(plain["table"].split("  Pd ")[0])
```

```text
metric                                            OS          SO  better
------------------------------------------------------------------------
Pd (fraction of targets found)                 1.000       1.000  
false alarms / frame                            0.12        0.12  
range RMSE (m)                                 0.005       0.005  
velocity RMSE, Doppler vs truth (m/s)          0.008       0.008  
angle RMSE (deg)                                0.21        0.21  
time / frame (ms)                              114.5        44.2  SO

metric                                             A           B  better
------------------------------------------------------------------------
Pd (fraction of targets found)                 1.000       1.000  
false alarms / frame                            0.00        0.25  A
range RMSE (m)                                 0.003       0.003  
velocity RMSE, Doppler vs truth (m/s)          0.004       0.004  
angle RMSE (deg)                                0.10        0.10  
time / frame (ms)                               22.8        32.2  A
```

On the crowded street SO matches OS and is quicker: OS has to sort every
training window, while SO only averages two halves of it. (The times are
machine-dependent, as above; the ratio is what carries over.)
On the plain street, where CA already finds everything, SO **adds false
alarms** (0.25 per frame against none). They are isolated noise cells far from
any target, so this is *not* SO's textbook weakness (that is clutter edges and
interferers on both sides, which this scene does not have). In uniform noise
a correctly calibrated SO keeps `Pfa`, because `α` already allows for taking
the minimum.

!!! tip blip "Blip's key idea"
    A false alarm! The horror. Instead of raising the threshold a smidge, find the
    cause: the Hann window correlates neighbouring bins, so the training cells hold
    fewer independent noise samples than `α` assumes.

The cause is the one you met in tutorial 2, section 3: the Hann window makes
neighbouring range bins partly correlated, so 8 training cells per side carry
fewer *independent* noise samples than the formula for `α` assumes. CA,
averaging 16 range × 8 Doppler cells, barely notices (tutorial 2 measured
1.13 × 10⁻³ for 10⁻³ requested); SO uses only 8 cells per side and then takes
the smaller one, which makes it much more sensitive to an over-optimistic
noise estimate. You can check this yourself: run the plug-in on noise only
with `range_window="rect"` (no correlation) and the false-alarm rate comes
back to the requested `Pfa`.

So the honest verdict is "better under masking, but its false-alarm rate is
not yet under control with a windowed FFT", not "better". Its real
weaknesses, clutter edges and interferers on both sides, are the next tests,
along with real recordings.

This is what *improving the algorithm* looks like in practice: the next
version would compute `α` for the *effective* number of independent training
cells that the window leaves, and might use SO only where the two windows
disagree strongly (a sign of an interferer on one side) and CA elsewhere —
and you would score it the same way.

!!! tip blip "Blip's challenge"
    Try taking the *larger* of the two halves in your plug-in (the textbook
    greatest-of CFAR) and score it the same way. Expect fewer false alarms at
    clutter edges but more weak targets lost to masking; let the numbers decide.

## 5. See it in Studio

```bash
pip install "radarbench[studio]"
radarbench-studio --scenario crowded_street_77ghz --plugin so_cfar.py --b cfar=so_range
```

Click **Run A vs B**. The **CFAR cut** view shows the power along velocity at
one range bin with both thresholds: near a strong target, chain A's threshold
jumps up (masking) while chain B's stays low. The picture at the top of this
page is the same comparison with the trimmed-mean CFAR from
`examples/plugins/trimmed_mean_cfar.py`, another fix for the same problem.

No window (for scripts or CI):

```bash
radarbench-studio --batch --scenario crowded_street_77ghz --plugin so_cfar.py --b cfar=so_range
```

Edit the file and press **Reload**: the new version replaces the old one
without restarting, and a mistake shows up in the log with its line number
instead of crashing the app.

## What you did

- Wrote a new CFAR as a 15-line plug-in.
- Scored it against the stock detector on identical frames: Pd 0.82 → 1.00 with
  no extra false alarms, velocity error still a fraction of a Doppler bin.
- Looked for problems instead of stopping at the good news, found extra
  false alarms in a quiet scene, and traced them to their physical cause
  (window-correlated training cells), not to a guess.

!!! tip blip "Blip's recap"
    Same frames, two chains, scored against truth: Pd rose from 0.82 to 1.00 and the
    velocity error stayed a few hundredths of a Doppler bin. Then you hunted for the
    downside too. *happy beeping*

**Next:** [Tutorial 9](09_sar.md) — synthetic aperture radar: sharp images
from a moving radar.

**Also:** the [theory notes](../theory.md) derive every formula used in
these tutorials; [Supported radars](../devices.md) lists the devices you can
load; [references](../references.md) lists the sources.
