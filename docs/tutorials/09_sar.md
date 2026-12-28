# Tutorial 9: synthetic aperture radar (SAR)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/09_sar.ipynb)

**What you will learn:** why moving a small antenna lets it see as sharply as a
big one; how to form a SAR image with backprojection and with omega-k and check
that they agree; how to check an image against theory (resolution, sidelobes,
positions); why a moving target appears in the wrong place and how that tells
you its velocity; and how autofocus repairs an image blurred by a wobbly path.

**Before you start:** [Tutorial 6](06_coffee_can.md) (the coffee-can radar) helps,
and the [SAR guide](../sar.md) explains every idea used here from scratch. Every
block runs as written; the text under each block is its real output.

## 1. The radar and the rail

A coffee-can radar has antennas a few centimetres wide, so its beam is tens of
degrees wide: on its own it can say *how far* things are but hardly *where
across* the scene. Push it along a rail, stopping every 2 inches, and record one
ramp at each stop. The rail is the "synthetic aperture".

```python
import numpy as np
import radarbench as rb
from radarbench import coffeecan as cc
from radarbench import sar

radar = cc.coffee_can_fmcw()               # 2.402-2.495 GHz sweep in 20 ms, sound-card ADC
lam = radar.wavelength                      # wavelength at the centre of the sweep
step = 0.0508                               # 2 inches between rail stops
rail = sar.Track.rail((np.arange(48) - 23.5) * step)   # 48 stops: an 8 ft rail
print(f"wavelength            : {lam * 100:.2f} cm")
print(f"lambda/4 (ideal step) : {lam / 4 * 100:.2f} cm,  our step: {step * 100:.2f} cm = lambda/{lam / step:.1f}")
print(f"aperture length L     : {rail.length:.2f} m")
print(f"range resolution c/2B : {rb.C / (2 * radar.sampled_bandwidth):.2f} m")
print(f"cross-range lambda*R/2L at 30 m: {sar.cross_range_resolution(lam, 30.0, rail.length):.2f} m")
print("grating lobes at sin(theta) =", sar.grating_lobe_offsets(lam, step), "(none in view)")
```

```text
wavelength            : 12.24 cm
lambda/4 (ideal step) : 3.06 cm,  our step: 5.08 cm = lambda/2.4
aperture length L     : 2.44 m
range resolution c/2B : 1.61 m
cross-range lambda*R/2L at 30 m: 0.75 m
grating lobes at sin(theta) = [] (none in view)
```

Two numbers to understand. **Range resolution** `c/2B` comes from the sweep's
bandwidth B, exactly as in tutorial 6. **Cross-range resolution** `lambda R / 2L`
comes from the rail: a rail of length L acts like an antenna of length 2L,
because the echo path changes twice as fast as the antenna moves (out *and*
back). Rail stops should be at most a quarter wavelength apart for a wide beam;
2 inches is lambda/2.4, which only matters for targets more than about 37
degrees off to the side (the guide explains why).

!!! tip blip "Blip's key idea"
    Ping! Push a small antenna along a rail, record at every stop, and add the stops
    back together with their phases undone: you get the sharpness of an antenna 2L
    long. A 2.44 m rail at 30 m gives `λR/2L` ≈ 0.75 m cross-range.

## 2. An image, two ways, against theory

Three corner reflectors. Backprojection reads every ramp at the exact distance
of every pixel and adds them with their phases undone; omega-k does the same job
with Fourier transforms, which is much faster on a straight, evenly spaced rail.
`window="rect"` means no taper, so the theory is the textbook sinc:
-3 dB width `0.886 x c/2B` in range, `0.886 x lambda R/2L` in cross-range, and
peak sidelobes at -13.3 dB.

```python
truth = [(-3.0, 25.0, 5.0), (4.0, 40.0, 5.0), (0.0, 30.0, 5.0)]   # (x, y, SNR per sample in dB)
raw = sar.simulate_sar(radar, rail, truth, rng=1)                  # one dechirped ramp per stop
print("raw data:", raw.shape, "(rail stops x samples per ramp)")

x_grid = np.arange(-8, 8, 0.05)
y_grid = np.arange(20, 45, 0.1)
img_bp = sar.backproject(raw, radar, rail, x_grid, y_grid, window="rect")
img_wk = sar.omega_k(raw, radar, rail, x_grid, y_grid, window="rect")

truth_xy = [(x, y, "") for x, y, _ in truth]
print(f"{'':16}{'range res':>10}{'theory':>8}{'x-range res':>12}{'theory':>8}{'PSLR':>7}{'pos err':>9}")
for name, img in (("backprojection", img_bp), ("omega-k", img_wk)):
    m = sar.point_target_metrics(img, x_grid, y_grid, truth_xy, radar, rail.length, window="rect")
    err = np.hypot(m["range_error_m"], m["cross_range_error_m"])
    print(f"{name:16}{m['range_res_m']:9.2f}m{m['range_res_theory_m']:7.2f}m{m['cross_range_res_m']:11.2f}m"
          f"{m['cross_range_res_theory_m']:7.2f}m{m['pslr_db']:6.1f}dB{err * 100:7.1f}cm")
    assert m["n_found"] == 3 and err < 0.05
    assert abs(m["cross_range_res_m"] / m["cross_range_res_theory_m"] - 1) < 0.05
```

```text
raw data: (48, 882) (rail stops x samples per ramp)
                 range res  theory x-range res  theory   PSLR  pos err
backprojection       1.40m   1.43m       0.71m   0.71m -13.2dB    0.4cm
omega-k              1.43m   1.43m       0.72m   0.71m -13.1dB    1.1cm
```

Both algorithms put every reflector within about a centimetre of the truth
(a resolution cell is about a metre), at the theoretical resolution, with the
textbook sidelobe level. That agreement is the evidence that both are right.

## 3. Velocity: a moving target lands in the wrong place

Now a 77 GHz automotive radar on a car driving past at about 70 km/h, looking
sideways. One object is parked; a person 22 m away walks *away* at 0.5 m/s.
Walking away adds `v_r t` to their distance over the aperture, which is exactly
the range change a parked object *further along the road* would show. So SAR
draws the walker shifted along the road by `-R v_r / V`. Here V is the
platform's velocity along +x *with its sign*: positive when the car drives
towards +x (left to right), negative when it drives the other way, and then the
shift flips too. Measuring the shift gives the walker's radial velocity, and the
platform velocity comes from the track's own positions and timestamps
(`Track.velocity_x`).

```python
from radarbench.simulate import CartesianTarget

car_radar = rb.FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6,
                    sample_rate=10e6, n_samples=400, n_chirps=1)
v_true = car_radar.wavelength / 4 / car_radar.pri          # lambda/4 per chirp
car = sar.Track.linear([-0.195, 0, 0], [v_true, 0, 0], 400, car_radar.pri)   # 39 cm of road, centred on x = 0
scene = [CartesianTarget(x=0.0, y=20.0, snr_db=0),          # parked: stationary
         CartesianTarget(x=0.3, y=22.0, vy=0.5, snr_db=0)]  # walking away at 0.5 m/s
raw77 = sar.simulate_sar(car_radar, car, scene, rng=2)

v_used = car.velocity_x                                     # signed, from the track's positions and timestamps
shift_pred = sar.moving_target_shift(22.0, 0.5, v_used)      # -R v_r / V
xg, yg = np.arange(-1, 1, 0.005), np.arange(21.5, 22.5, 0.01)
img77 = sar.backproject(raw77, car_radar, car, xg, yg)
seen = sar.impulse_response(img77, xg, yg, near=(0.3 + shift_pred, 22.0), radius=(0.3, 0.3))
shift = seen["x"] - 0.3
vr_est = sar.radial_velocity_from_shift(shift, 22.0, v_used)
print(f"platform velocity   : {v_used:+.3f} m/s  (truth {v_true:+.3f} m/s)")
print(f"cross-range shift   : {shift * 100:.1f} cm   (predicted -R*v_r/V = {shift_pred * 100:.1f} cm)")
print(f"radial velocity     : {vr_est:.3f} m/s  (truth 0.500 m/s)")
print(f"range               : {seen['y']:.3f} m   (truth 22.000 m)")
assert abs(v_used - v_true) / v_true < 1e-3                 # platform velocity vs truth
assert abs(vr_est - 0.5) < 0.01                             # target radial velocity vs truth
assert abs(seen["y"] - 22.0) < 0.02                         # and range vs truth
```

```text
platform velocity   : +19.467 m/s  (truth +19.467 m/s)
cross-range shift   : -56.5 cm   (predicted -R*v_r/V = -56.5 cm)
radial velocity     : 0.500 m/s  (truth 0.500 m/s)
range               : 22.006 m   (truth 22.000 m)
```

The image says the walker moves away at 0.500 m/s, exactly the truth, and the
platform velocity used matches the true velocity. Note the direction: receding
targets shift *backwards* (against the direction of travel), approaching ones
forwards. (This simple formula is for a target near broadside, as here.)

!!! tip blip "Blip's key idea"
    A moving target lands in the wrong place, shifted along the track by `−R·v_r/V`,
    and that shift *is* the velocity measurement. Range is half the story. What did
    the velocity say?

## 4. Autofocus: repairing a wobbly path

SAR needs the path to a fraction of a wavelength. Here a 24 GHz radar was meant
to fly straight, but actually bowed 1.9 cm off line (1.5 wavelengths) and
vibrated a little. Imaging with the *planned* path smears every point. Phase
gradient autofocus (PGA) measures the error from the image itself, using the
fact that every point is smeared by the same pattern, and removes it. The image
former here is polar format, the classic spotlight algorithm.

```python
wf24 = rb.FMCW(fc=24.0e9, bandwidth=250e6, chirp_duration=256e-6, sample_rate=1e6,
               n_samples=256, n_chirps=1)
n, d = 256, wf24.wavelength / 4
planned = sar.Track.linear([-(n - 1) * d / 2, 0, 0], [d / 1e-3, 0, 0], n, 1e-3)
flown = planned.perturbed(quadratic_m=1.5 * wf24.wavelength, sigma_m=wf24.wavelength / 40,
                          corr_pulses=3, rng=4)            # a bow of 1.9 cm plus vibration
spots = [(-3, 46, 10), (0, 48, 10), (2.5, 50, 10), (-1.5, 52, 10), (1, 54, 10), (3, 47, 10)]
raw24 = sar.simulate_sar(wf24, flown, spots, rng=6)

def quality(img, X, Y):
    im, xa, ya = img.T[::-1], X[:, 0], Y[0, ::-1]          # polar-format grid -> (y, x), ascending
    m = sar.point_target_metrics(im, xa, ya, spots, wf24, planned.length, window="rect")
    return f"x-range res {m['cross_range_res_m']:.2f} m, PSLR {m['pslr_db']:6.1f} dB, entropy {sar.image_entropy(img):.2f}"

ideal, X, Y = sar.polar_format(raw24, wf24, flown, (0, 50, 0), window="rect", upsample=4)
blurred, _, _ = sar.polar_format(raw24, wf24, planned, (0, 50, 0), window="rect", upsample=4)
fixed, phase = sar.pga(blurred, axis=0)
print("true track known :", quality(ideal, X, Y))
print("planned track    :", quality(blurred, X, Y))
print("planned + PGA    :", quality(fixed, X, Y))
print(f"theory           : x-range res {sar.cross_range_resolution_theory(wf24.wavelength, 50, planned.length):.2f} m, PSLR -13.3 dB")
```

```text
true track known : x-range res 0.36 m, PSLR  -12.1 dB, entropy 6.38
planned track    : x-range res 1.06 m, PSLR    1.4 dB, entropy 8.71
planned + PGA    : x-range res 0.36 m, PSLR  -12.0 dB, entropy 6.40
theory           : x-range res 0.35 m, PSLR -13.3 dB
```

With the planned path, the sidelobes are higher than the peak (PSLR above
0 dB) and points are three times too wide. After PGA, resolution, sidelobes and
image entropy (a sharpness score; lower is sharper) are back to what the
true path gives, and resolution is at the theory value.

!!! tip blip "Blip's challenge"
    Try a bigger bow, `quadratic_m=4 * wf24.wavelength`, and see whether PGA still
    brings the resolution back to theory. Even Scope isn't sure here, so measure it.

<!-- notebook-code
# Picture it: the coffee-can SAR image from section 2, true positions circled
from radarbench.plotting import plot_sar
import matplotlib.pyplot as plt
ax = plot_sar(img_bp, x_grid, y_grid)
ax.plot([t[0] for t in truth], [t[1] for t in truth], "ro", mfc="none", ms=14, label="truth")
ax.legend(); plt.show()
-->

![SAR image: three bright spots at the circled true positions](../img/tutorials/09_1.png)

## 5. Real data (optional): MIT's warehouse recording

MIT's course recorded a SAR run outside a warehouse with the coffee-can radar
(MIT OpenCourseWare, *Build a Small Radar System Capable of Sensing Range,
Doppler, and Synthetic Aperture Radar Imaging*, G. L. Charvat, 2011, CC BY-NC-SA).
The recording is not bundled with RadarBench (its licence is non-commercial);
download it from MIT OCW, then:

```py
scene = sar.load_coffeecan_sar("towardswarehouse.wav", preset="mit_example", rail_direction="-x",
                               x_grid=np.arange(-25, 25, 0.1), y_grid=np.arange(5, 107, 0.05))
image = sar.form_image(scene, "backprojection", window="hann")   # or "omega_k"
```

`preset="mit_example"` sets MIT's sweep (2260-2590 MHz), inverted channels and
the first 0.25 s of each stop; RadarBench finds the same 55 rail positions as
MIT's own script. What to expect is in the [SAR guide](../sar.md#real-data-mits-warehouse).

**Which way did the cart go?** A WAV file only stores the stops in the order
they were recorded; it does not say whether you pushed the cart left to right
or right to left. RadarBench needs that to give each stop its position:
`rail_direction="+x"` (the default) means the first stop was at the left end,
`"-x"` means it was at the right end. A target is focused where the radar was
closest to it, so the wrong choice gives a perfect left-right mirror image that
still looks sharp. Use the direction you actually pushed the cart. To make the
picture line up with MIT's published figure, use `"-x"`: MIT's script plots its
cross-range axis the other way round (details in the
[SAR guide](../sar.md#which-way-is-left-the-rail-direction)).

!!! tip blip "Blip's warning"
    A WAV file does not remember which way the cart went. The wrong `rail_direction`
    gives a perfectly sharp, perfectly mirrored image, the sneakiest kind of wrong.
    *bleep*

!!! tip blip "Blip's recap"
    Backprojection and omega-k agreed with each other and with theory, a moving
    target's shift gave its radial velocity, and PGA repaired a wobbly path from the
    image itself. ...echo received.

## What you learned

* A moving antenna synthesises an aperture of length L; cross-range resolution
  is `lambda R / 2L`, range resolution `c / 2B`.
* Backprojection (any path) and omega-k (straight rails) agree with each other
  and with theory.
* A radially moving target is displaced by `-R v_r / V` (V signed: the shift
  flips if the platform travels the other way); the displacement gives its
  velocity.
* A recording does not know which way the rail went; tell the loader
  (`rail_direction`) or the image comes out mirrored left-right.
* Path errors of a fraction of a wavelength blur the image; PGA estimates and
  removes them from the image itself.
