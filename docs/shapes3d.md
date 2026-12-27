# 3-D shapes: cars, drones and corners instead of dots

!!! warning "Beta"
    Checked so far: Matches published measurements of a real corner reflector (0.3 dB), ball, dihedral and plate, and the average echo of a real crossover car (1.3 dB), with pass marks written first. Missed: fading over a road beyond 80 m, and edge echoes with the electric field across the edge. Not yet proven: Compare raw recordings of a real car or drone of known shape with their simulated echo. See [what's proven, and what's not yet](maturity.md).

**In one sentence:** give RadarBench a 3-D model, and it works out what your radar would hear from it: which
parts reflect, which are hidden, how waves bounce between surfaces, and how spinning parts spread the Doppler.

![A car and a drone, each as one point and as a 3-D shape: range on the side, velocity on the bottom](img/shapes3d.png)

A point target puts one spot on the range-Doppler map. The 3-D car shows its front, wheels and tail as separate echoes. The
drone's body is one bright line, and its blades spread across tens of metres per second.

## 1. Try it

```python
import radarbench as rb
from radarbench.budget import RadarHardware
from radarbench.shapes3d import Shapes, car

radar = rb.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=12.8e6,
                n_samples=512, n_chirps=128, idle_time=10e-6, n_rx=4)
hardware = RadarHardware(tx_power_w=0.05, tx_gain_db=15, rx_gain_db=15, noise_figure_db=10)

# 16 m ahead, 2.5 m to the right, coming closer at 8 m/s, turned by 25 degrees; the radar is 0.5 m above the road
scene = Shapes(car(position=(2.5, 16, -0.5), velocity=(0, -8, 0), yaw_deg=25))
raw = rb.simulate_frame(radar, [], hardware=hardware, effects=[scene], rng=0)
result = rb.RadarPipeline(radar).process(raw)
```

`Shapes` is an *effect*, so it mixes with point targets, clutter and interference, and works with every waveform and antenna
array. Axes are RadarBench's: x right, y straight ahead, z up, with the radar at (0, 0, 0).

| You want | Use |
|---|---|
| your own model | `Shape(load_mesh("model.stl"), position=(0, 20, 0))`; `.obj` too, others with `trimesh` installed |
| ready-made shapes | `car`, `quadcopter`, `plate`, `box`, `cylinder`, `sphere`, `corner`, `dihedral` |
| spinning blades or wheels | `Shape(..., spin_rpm=5000, spin_axis=(0, 0, 1))` |
| any other movement | `Shape(..., motion=lambda t: position_at_time_t)` |
| glass, concrete | `Shape(..., permittivity=5 - 0.3j)`; metal is the default |
| thin plastic that radar sees through | add `thickness=0.003` |
| waves that bounce off the road | `Shapes(..., ground=Ground(height=-0.5))` for a radar 0.5 m above it |
| an antenna pattern | `simulate_frame(..., antenna=rb.Antenna(...))` |
| the oscillator's phase noise | `simulate_frame(..., phase_noise=rb.PhaseNoise(...))`, for FMCW and TDM-MIMO radars |
| only the size of the echo | `rcs(mesh, frequency, azimuth_deg)` in m², or `rcs(car(), ...)`; also for a receiver elsewhere, and crossed polarisation |
| what a laser scanner would see | `lidar(shapes, azimuths, elevations)` |

**The car** has the published dimensions of a Tesla Model Y, **the drone** those of a typical 1.2 kg folding camera drone. They are
simplified stand-ins with the right size and layout, not copies of the makers' designs, and there is no connection with them. What is
not published, such as what stands behind a bumper or the drone's inner electronics, is estimated or left out; `shapes3d_vehicles.py`
marks which.

## 2. How it works

**Why a real object is not a dot.** Every bit of a surface sends back a small wave. The radar hears the sum. Where the waves arrive in
step they add up to a bright glint; out of step, they cancel. At 77 GHz the wavelength is 3.9 mm, so turning a car by a fraction of a
degree changes which parts agree.

**Step 1: the first bounce, exactly.** The surface is cut into triangles. The wave drives a current in each, and that current sends
out a new wave. This is called *physical optics*. Across a small flat triangle the wave's phase changes evenly, and that sum has an
exact formula, so a triangle can be many wavelengths wide. A line back to the radar decides whether each one is in shadow.

**Step 2: later bounces, with rays.** A corner sends a wave back only after two or three reflections. The object is covered with a grid
of thin *ray tubes*. Each is followed from mirror to mirror, and at every surface after the first it adds its echo. The method is
called *shooting and bouncing rays* (Ling, Chou and Lee, 1989).

**Step 3: the edges.** The surface sum of step 1 lets the current in the metal simply stop at an edge. Real current cannot: it piles up
there and flows round, and this extra current sends out a wave of its own (*diffraction*). In a glint you never notice it. Where no
surface faces the radar, it is all there is.

How strong is it? For one straight, endless edge between two flat faces, the full answer has been known exactly since Sommerfeld (1896).
Part of that answer is already in the surface sum. So the edge's own wave is what is left:

$$\text{edge wave} = \text{exact answer for the wedge} - \text{what the surfaces already gave}$$

A real edge is then a line of small sources, each this strong per metre. For a thin metal sheet seen exactly edge-on, with the electric
field along an edge of length $L$, it gives an echo of $\sigma = L^2/\pi$, whatever the wavelength. The surface sum alone gives zero there.
The method is Ufimtsev's *physical theory of diffraction*. `edges=False` switches it off.

**Step 4: range, velocity and direction.** Every path has its own length, its own rate of change and its own direction of arrival. They
are gathered on a fine grid, with weights that keep the recording the same to about 0.05 %, and handed to the simulator.

**The ground** works like a mirror. Four paths reach each surface: out and back, each either straight or by the ground.

## 3. How well it matches

Against real, published measurements. Each pass mark was written down before the first run, and nothing was adjusted afterwards.

![Measured and simulated echoes of a car and of a corner reflector](img/shapes3d_measured.png)

| Real object | What was measured | Result |
|---|---|---|
| metal corner reflector, 4.3 cm | echo while it turns, 76.5 GHz | **within 0.3 dB** (rms, ±30°) |
| metal ball, 30 cm | listener moved round it, 6 GHz | within 1.1 dB up to 90° |
| dihedral, 14 x 20 cm | crossed polarisation, 77 GHz | lobes within 1.5 dB |
| metal plate | 7 and 10 GHz, up to 20° off | within 2 dB |
| crossover car (another make, similar size) | all round, 77 GHz, 30 m | average within 1.3 dB; 7 of 9 directions within 6 dB |
| corner reflector 1 m above a road | seems twice as high at 10-50 m | 1.98 m: **the doubling is there** |
| the same at 80-160 m | seems 1.2 m high | **missed**: ours still says 2.0 m |
| spinning propeller, 3.7 GHz | Doppler lines beyond the blade tip | missed without edges (9.5 dB too weak); with them within 6 dB, on a second look and with a guessed blade shape |

**Edges, against a brute-force solution** of the wave equations (method of moments) for a metal strip and a square bar, 4 wavelengths wide.
Average error over all angles:

| | surfaces only | with edges |
|---|---|---|
| strip, electric field along its edges | 17.7 dB | **0.1 dB** |
| square bar, field along its edges | 4.5 dB | **0.1 dB** |
| strip, field across its edges | 16.7 dB | 4.2 dB (mark: 1.5, **missed**) |
| square bar, field across its edges | 4.0 dB | 1.5 dB (mark: 1.5, **just missed**) |

Against theory: flat plate within 0.05 dB, corners within 0.4 dB, ball and cylinder within 0.7 dB, a slanted plate and a spinning blade
within about 1 % of a brute-force sum. `tests/test_shapes3d.py` and `tests/test_radar_effects.py` re-run these. Sources are in the
[references](references.md).

## 4. How long it takes

On 2 cores of a 2.3 GHz server, with `radarbench.accel.set_backend("numba")` (install with `pip install "radarbench[fast]"`):

| Scene | Time |
|---|---|
| the car (33,000 triangles) at 150 m, 77 GHz, 100 MHz, 512 chirps | 0.4 s |
| the same over a road | 0.9 s |
| the car at 16 m with a 1 GHz sweep, 128 chirps, 4 receivers | 4 s |

Without Numba, detailed scenes take many times longer. Scenes with spinning parts are traced again for every few chirps, so they take longest.

`rays_across` trades detail for time in the later bounces. By default it is 200, or for a shape of a few flat faces
as many as its smallest face needs. For a car, compare with 400 before trusting single angles.

## 5. What it leaves out

- **Waves that travel from one edge to another.** With the electric field square to an edge, the edge's wave runs along the metal and
  meets the next edge. Across a face of 4 wavelengths, leaving that out costs 1.5 to 4 dB between the glints; with the field along the edge,
  under 0.1 dB.
- **Edges of plastic and glass,** and of surfaces that meet at less than 30°, which count as one curved surface.
- **Small parts.** Trust it for surfaces wider than about 3 wavelengths.
- **Curves made of flat pieces.** Keep the gap to the true curve under 1/64 of a wavelength for 0.5 dB: 0.06 mm at 77 GHz.
  Low-detail game models are too coarse for curved parts.
- **The inside of solid plastic or glass,** where waves bend and bounce.
- **Rough surfaces, and the ground's own echo.** Add [clutter](clutter.md) for that.
- **Exact broadside of the drone.** Its camera and battery are perfectly flat boxes here, so straight on they glint far brighter than a
  real drone would. Average over some degrees.
- **What a thin sheet takes** from the wave passing through it: about 2 dB there and back for a 3 mm bumper.
- **Very fast shaking.** A `motion` that repeats more than about 1000 times per frame can be missed; set `Shapes(updates=...)` yourself.
- **Small gaps in the car.** Its bumpers have low openings in the middle, front and rear, that a real car does not (about 0.2 dB).
- **Sheets drawn as two surfaces in the same place** count twice (6 dB too strong) unless both have the same triangles. Draw a sheet once.
- **The shadow side** when the receiver stands behind the object.

[RadarSimPy](radarsimpy.md) is a mature alternative, with GPU support, that RadarBench can read.
