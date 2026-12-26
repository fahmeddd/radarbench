# Performance: making RadarBench faster without changing a single result

This page explains where the library spends its time, what was done to make it
faster, and **why** each speed-up works, starting from how a computer actually runs
code. Nothing here changes an answer. Every accelerated path is tested against the
plain NumPy reference: CFAR noise estimates, masks and detections are identical
bit for bit, and SAR images agree to within 10⁻⁹ of the peak.

## TL;DR

```python
import radarbench as rb
rb.accel.set_backend("numba")   # or "numpy" (default), "cupy", "auto"
rb.accel.backend_info()         # what was asked for, what runs, and why
```

or set `RADARBENCH_BACKEND=numba` in your environment. Install the optional
compiler with `pip install "radarbench[fast]"` (that installs Numba). If the backend
you ask for is not installed, the library quietly uses NumPy: speed depends on the
backend, results never do.

| backend | needs | good for |
|---|---|---|
| `numpy` (default) | nothing extra | always works; the reference answer |
| `numba` | `pip install "radarbench[fast]"` | OS-CFAR, SAR backprojection on the CPU, all cores |
| `cupy` | an NVIDIA GPU and `pip install cupy-cuda12x` (match your CUDA) | big SAR images / many CFAR maps |
| `auto` | — | picks cupy, then numba, then numpy |

## First principles: what makes code slow

A processor does three kinds of work, and they cost very different amounts:

1. **Arithmetic.** An add or multiply takes about 1 ns or less, and modern
   processors do 4–8 of them at once with one *SIMD* (single instruction, multiple
   data) instruction.
2. **Moving data.** Reading a number from main memory (RAM) takes ~100 ns if it is
   not already in the processor's small, fast *caches* (L1 ≈ 32 KB at ~1 ns, L2/L3
   up to a few MB). Memory delivers maybe 10–20 GB/s, so a loop that streams a
   100 MB temporary array spends ~10 ms just moving it, however simple the maths.
3. **Deciding what to do.** In plain Python, every `a + b` makes the interpreter
   look up types, allocate a result object and dispatch a function: ~50–100 ns.
   That is 100× the cost of the addition itself.

NumPy fixes (3) by handing a whole array to one compiled C loop. But it pays in
(2): `np.sqrt(x*x + y*y)` writes `x*x`, then `y*y`, then their sum, then the root,
each a full-size temporary array going out to memory and back. And some algorithms
cannot be written as whole-array operations at all, so they end up as Python loops
over rows or calls on many small arrays.

Two more ideas complete the picture:

* **JIT compilation.** Numba reads a Python function the first time it is called
  and translates it to machine code ("just in time"), much as a C compiler would.
  After that a loop iteration costs a few instructions, temporaries disappear
  (values stay in processor registers), and loops can be split across CPU cores.
  The price is compile time: a few seconds the first time. The result is cached on
  disk, so later sessions start in well under a second.
* **GPU parallelism.** A GPU has thousands of simple cores that run the same
  instruction on different data. Work where every output is independent (each SAR
  pixel, each CFAR cell) maps onto it naturally. Data must first cross the PCIe bus
  (~10–25 GB/s), so the GPU wins only when there is a lot of arithmetic per byte
  moved.

## Where the time went (profiling)

Measured with `python benchmarks/profile_hotspots.py` (cProfile, steady state) on
the realistic workloads:

| workload | before | where the time went |
|---|---:|---|
| street_77ghz, OS-CFAR, per frame (128×256 map, 8 Rx) | 80 ms | ~70 ms OS-CFAR: a full `np.sort` of every row's training windows, because the clutter notch excludes cells |
| first OS-CFAR frame | 2.3 s | 1.5 s Pfa calibration: 22 evaluations of an incomplete-gamma series on a 12 000-point grid, with 40 MB temporaries each |
| street / crowded, CA-CFAR, per frame | 17–22 ms | spread out: FFTs ~3 ms, clutter removal ~1.5 ms, CA-CFAR ~2 ms (already cumulative sums), angle scans, and a median-of-Gamma bisection repeated every frame (80 small calls) |
| 2-D OS-CFAR, 256×1024 | 0.58 s | `np.partition` of 248 training cells for each of 262 144 cells |
| 2-D CA-CFAR, 256×1024 | 7.6 ms | already O(1) per cell (separable running sums) |
| SAR backprojection, 500 positions × 400×400 px | 8.7 s | pulses × pixels = 80 M terms, each needing a square root, an interpolation and a sine/cosine, through several full-size temporaries per chunk |
| MUSIC: 200 scans × 1201 angles | 0.12 s | steering-vector rebuild and `eigh` on every call; not a bottleneck for the pipeline (~2 ms/frame) |
| tracker: 40 targets × 50 frames | 0.95 s | Python loop over every (track, detection) pair with a 3×3 solve each; handed to the tracking owner, who rebuilt the gate as one batched solve per track |
| spectrogram, 400 000 samples | 86 ms | one FFT of 12 500 frames: already FFT-bound |

So the big targets were OS-CFAR, its one-off calibration, and SAR backprojection.
CA-CFAR and the FFT-based stages were already close to the limit set by memory
traffic.

## What was changed, and why each change works

### 1. OS-CFAR in NumPy: select instead of sort where possible (a small win)

OS-CFAR needs the *k*-th smallest value in each cell's training ring. When some
cells are excluded from training (the zero-velocity notch rows), the old code
**sorted** every ring. A sort costs O(N log N) per cell, with N = 248. But only
the rows whose windows actually touch an excluded cell need a sort, and that is
about a dozen rows around the notch. Every other row shares one *k*, and
`np.partition` puts just the *k*-th value in place, in O(N) average time. The
*k*-th smallest value of a set is unique, so the answer is bit-identical.

Honest result: this saves only about 10-15 %. NumPy's `sort` and `partition`
already run in SIMD-vectorised C, so neither one is far from the cost of just
copying the 248 values of every ring. Pure NumPy cannot do much better. The real
gain needs a different algorithm, below.

### 2. OS-CFAR: reuse the neighbour's work (Numba)

Sliding the window one range cell to the right changes only its edges: 18 cells
leave and 18 enter, out of 248. The Numba kernel keeps a short **sorted list of
the values ranked around k** (k ± 24) and updates it with those 36 cells. A cell
leaving below the list shifts every rank down by one; a cell inside the list's
value range is removed or inserted there; a cell above changes nothing. The
answer is read straight from the list. Only when the wanted rank drifts outside
the list (about 1 cell in 80) is it rebuilt by selection. This is an *algorithmic*
change that NumPy cannot express, because it carries state from one cell to the
next. Rows run in parallel on all cores, and each row is written by one thread
only, so the result does not depend on the thread count.

### 3. Pfa calibration: skip terms that are exactly zero

The OS threshold multiplier comes from an integral over the exact
order-statistic density. Each evaluation builds a table of a series, (4K + 400)
terms × 12 000 grid points, and exponentiates every entry. Most grid points are
tiny values of z. For those, the series terms fall off so fast that all but the
first few are more than e⁻⁷⁵⁰ below the largest term. That is below the smallest
number a double can hold, so `exp` returns exactly 0.0 for them, and adding 0.0
changes no sum. The code now finds the rows that can matter (a cheap comparison)
and exponentiates only those. It also works in cache-sized blocks of 512 grid
points. The numbers are bit-identical (tested), and each evaluation is about 2×
faster.

### 4. Small repeated work

`noise_floor` ran an 80-step bisection for the median of a Gamma(K) distribution
on **every frame**. It depends only on K, so it is now cached. The integer-map
check (`is_integer_map`) used to scan the whole map three times; it now looks at
the first 64 values, which is enough to reject an ordinary float map. The running
box sums use slices (views) instead of index arrays (copies).

### 5. SAR backprojection: no temporaries, all cores (Numba)

For each pixel the kernel walks the pulses: distance, linear interpolation of the
range profile, phase, and multiply-accumulate. All of it stays in registers, with
no 2 M-element temporaries per step, and pixels are spread across cores. The
remaining cost is the sine/cosine of a large phase (~5·10⁴ rad at 77 GHz), which
exact backprojection cannot avoid. The NumPy backend runs exactly the original
chunked loop, which bounds memory to about `chunk_elems` complex numbers per
temporary. The Numba result differs only in summation order and the platform's
sin/cos: about 10⁻¹⁶ of the image peak.

### 6. CuPy (GPU), behind the same interface

`radarbench/accel/_cupy.py` mirrors the NumPy reference line by line with CuPy
arrays (`xp.partition`, `xp.sort`, the backprojection chunk loop), copying the
result back to the host. It cannot be timed on the CI machines (no GPU), so the
tests run it on a NumPy stand-in to check the logic. Expect a gain only for large
images or batches, where the arithmetic outweighs the PCIe transfer.

## Before / after

`python benchmarks/bench_accel.py --markdown` prints this table. "Before" is the
pre-change code, kept in `benchmarks/reference.py` and swapped in for the
measurement. The script asserts that every accelerated result equals "before".
Times are the minimum of several runs. The machine here is a shared 2-core cloud
VM with other jobs running, so absolute times are noisy; the ratios are the
meaningful part.

BENCH_TABLE

What this means in practice: an OS-CFAR pipeline frame is several times faster,
the first OS frame no longer stalls for seconds, and a 400×400 backprojection on
the CPU is several times faster with all cores busy. CA-CFAR pipelines were
already FFT-bound and stay at about the same speed.

## Correctness: how "nothing changed" is checked

`tests/test_accel.py` runs on every backend (NumPy, Numba if installed, and CuPy
code on a NumPy stand-in):

* OS-CFAR noise is **bit-exact** against the original loops across seeds, window
  shapes, wrap modes, ties (integer maps), ±∞, NaN, and excluded cells, including
  cells left with no training cells, which must stay ∞ so they fall back to the
  full ring.
* On 256×1024 noise-only maps the false-alarm count is identical on every backend
  and within 25 % of the design Pfa (a physics prediction: 262 expected at
  Pfa = 10⁻³).
* On `street_77ghz` and `crowded_street_77ghz`, with CA and OS CFAR, every
  detection's range, **Doppler velocity** and angle is identical, and so are the
  range and velocity errors against truth.
* The blocked incomplete-gamma series is bit-identical to the unblocked one.
* SAR: the NumPy backend reproduces `radarbench.sar.backproject` exactly, every
  backend agrees within 10⁻⁹ of the peak, the point target focuses at its true
  position, and samples outside the range profile contribute nothing.

The whole suite also runs with `RADARBENCH_BACKEND=numba` (a CI job does this).

## Using the backends well

* Numba compiles each kernel the first time it runs in a fresh environment (a few
  seconds) and caches it in `__pycache__`. Set `NUMBA_CACHE_DIR` if the package
  folder is read-only. `NUMBA_NUM_THREADS` limits the number of cores it uses.
* Maps containing NaN take the NumPy path automatically. Selection by comparison
  needs every pair of values to be orderable, and NaN is not.
* Precision: everything stays in float64. Dropping to float32 would roughly halve
  memory traffic, but it would change thresholds in the last digits and could flip
  a detection sitting exactly at threshold, so it was deliberately not done.
