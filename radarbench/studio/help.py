"""Plain-language, first-principles help text used for tooltips and the Help window.

Kept in one GUI-free module so it can be tested and reused (README, docs).
Assume the reader has never processed radar data before.
"""

from __future__ import annotations

# CFAR's stable claim covers ONE combination of settings; Studio's tooltip line (core.maturity_note,
# from core.CFAR_STABLE_SCOPE and radarbench.maturity) says whether the chain is it. No help text states
# the claim's contents itself, so it cannot drift from the registry.
CFAR_CLAIM_NOTE = (
    "How far to trust it: CFAR's stable claim covers one whole combination (which CFAR, Pfa, equalise, looks, "
    "neighbours and signal gate together); the Maturity line below says whether this chain is it and, "
    "if not, what differs."
)

STAGE_HELP = {
    "clutter": (
        "Clutter removal - runs first, on the raw echoes.\n\n"
        "Walls, the ground and parked cars reflect strongly but do not move, so their echo is the "
        "same in every chirp/pulse. Subtracting what all repetitions have in common removes them and "
        "leaves moving targets.\n"
        "- none: keep everything (use for stationary targets).\n"
        "- notch: subtract the (window-weighted) average over the dwell; empties the zero-velocity rows.\n"
        "- mti1 / mti2: 'moving target indicator' - subtract each repetition from the next "
        "(once or twice); cheaper but also weakens slow targets."
    ),
    "cfar": (
        "CFAR detector - decides 'target' or 'noise' for every range-velocity cell.\n\n"
        "CFAR = Constant False Alarm Rate. For each cell it estimates the local noise level from "
        "neighbouring 'training' cells, multiplies it by a factor alpha and calls the cell a target "
        "if its power is above that threshold. alpha is chosen so that pure noise crosses the "
        "threshold with probability Pfa.\n"
        "- ca: cell-averaging - noise = mean of training cells (best in plain noise; a nearby strong "
        "target can hide a weak one).\n"
        "- os: ordered-statistic - noise = a sorted percentile of training cells (robust to nearby "
        "targets, slightly less sensitive).\n"
        "- log: cell-averaging on log power (a geometric mean; resists strong interferers).\n"
        "Plugins (e.g. trimmed_mean) appear here after Reload. Equalise and looks (below) tune the built-in three."
    ),
    "angle": (
        "Angle estimator - finds the direction of each detection.\n\n"
        "An echo from angle theta reaches neighbouring antennas with a phase step 2*pi*d*sin(theta)/lambda. "
        "Each method tests candidate angles and picks the one whose phase pattern fits the data best.\n"
        "- bartlett: classic beamforming (steer and sum); robust, beamwidth-limited.\n"
        "- mvdr: adaptive (Capon) beamformer; sharper, needs good data.\n"
        "- music: subspace method for one source; very sharp, sensitive to errors.\n"
        "- fft: one FFT across antennas; fastest."
    ),
    "detections": (
        "Detection filter - last stage, works on the list of detections.\n\n"
        "Use it to drop or merge detections after the fact (e.g. remove anything below a minimum SNR). "
        "Plugins can add their own filters.\n"
        "- none: pass every detection through unchanged.\n"
        "- sidelobes: drop detections that a stronger target's range or Doppler sidelobes can explain (an FFT "
        "spreads every strong echo into weaker copies beside it; those copies are not real objects)."
    ),
    "pfa": (
        "Pfa - probability of false alarm per cell.\n\n"
        "The chance that a cell holding only noise is (wrongly) called a target. A range-Doppler map "
        "has tens of thousands of cells, so Pfa = 1e-6 means roughly one false alarm every few dozen "
        "frames. Larger Pfa (e.g. 1e-4) lowers the threshold: weaker targets are found but more false "
        "alarms appear. Enter as e.g. 1e-6.\n" + CFAR_CLAIM_NOTE
    ),
    "guard": (
        "Guard cells (velocity, range) on each side of the cell under test.\n\n"
        "A real target spreads into its neighbours (window sidelobes, range migration). Guard cells are "
        "skipped so this leakage does not count as 'noise' and raise the threshold."
    ),
    "train": (
        "Training cells (velocity, range) on each side, beyond the guard cells.\n\n"
        "These cells are averaged to estimate the local noise. More cells = steadier estimate, but the "
        "window then reaches further and is more likely to include other targets or clutter edges."
    ),
    "range_window": (
        "Range window - a taper applied to each chirp before the range FFT.\n\n"
        "An FFT of an abruptly cut signal leaks energy into far-away bins (sidelobes), which can bury "
        "weak targets next to strong ones. Tapering the ends (Hann, Blackman, ...) lowers the sidelobes "
        "but widens the main peak a little. 'default' uses the radar type's usual choice."
    ),
    "doppler_window": (
        "Doppler window - a taper across chirps before the velocity FFT.\n\n"
        "Same trade-off as the range window, but along velocity: lower sidelobes (a fast car does not "
        "smear over a slow pedestrian) versus slightly coarser velocity resolution."
    ),
    "angle_method": (
        "Angle method (ported) - swap the angle estimator for one ported from a published library.\n\n"
        "Each of these was checked to give its library's own answers (doatools.py, Acoular's CLEAN-SC, "
        "pyroomacoustics' SRP-PHAT). They need antennas evenly spaced on one horizontal line, and use the "
        "detected cell plus its 3x3 neighbours as snapshots (several looks at the same echo).\n"
        "- default: keep the Angle estimator above (nothing changes).\n"
        "- any other name: that method, through radarbench.angle.estimate_angles(method=...). If it finds no "
        "angle for one detection (an optimiser that did not converge), that detection uses the Angle "
        "estimator above instead.\n"
        "How accurate each is on real data is reported, not claimed: on the TI AWR1843 recordings none beat "
        "estimate_angles' default, root-MUSIC (the Maturity line below gives the level)."
    ),
    "equalise": (
        "CFAR equalise - flatten the noise floor across range before CFAR.\n\n"
        "On a real radar the noise is not equally strong at every range (filters roll off, strong "
        "reflectors leak, phase noise draws stripes). CFAR's training ring then mixes quiet and loud "
        "columns and runs hot. Equalise divides each range column by its own noise level first (and "
        "raises the factor alpha a little for the error of that estimate). Simulated noise is already flat, "
        "so here it mostly costs a little sensitivity.\n" + CFAR_CLAIM_NOTE
    ),
    "real_data": (
        "Real radar - leave out what a real radar hears of itself.\n\n"
        "A radar sends and listens at the same time, so its own signal leaks straight into the receivers. That looks like "
        "objects at 0 m, and its slow noise like movement. This flattens the noise across range, removes the receivers' constant "
        "offset, and drops points closer than 0.5 m (less for a short radar) and in the last range step, the neighbour of 0 m. "
        "Studio turns it on when you open a raw recording and off for simulated scenes, which have no leakage. An object "
        "really closer than 0.5 m is hidden too: switch this off to see it."
    ),
    "looks": (
        "CFAR looks - how many independent 'looks' the noise in each range column really has.\n\n"
        "The power map adds K channels' powers. If the K channels carry equal, independent noise, the sum "
        "follows a known curve (Gamma(K)) and CFAR sets its threshold from it. Where one channel carries extra "
        "noise, the sum behaves like fewer looks, its tail is heavier, and CFAR raises false alarms there.\n"
        "- channels (default): assume K = the number of channels everywhere, as always.\n"
        "- measured: measure each column's looks from the channels (Satterthwaite: tr(R)^2 / tr(R^2)) and raise "
        "the threshold where they are fewer. Used alone it under-corrects unequal channels.\n"
        "- balanced: first give every channel the same noise level in the flagged columns, then measure again.\n"
        "Only the built-in CFARs (ca, os, log) use it; recordings with ready-made maps have no channels to measure.\n"
        + CFAR_CLAIM_NOTE
    ),
    "neighbours": (
        "Balance neighbours - with looks=balanced, also balance this many range columns on each side.\n\n"
        "The range window spreads anything in one range bin over its main lobe (Hann: the bin and two on each "
        "side), so one channel's extra noise leaks next door, too weakly to be flagged. 2 matches a Hann window. "
        "0 = only the flagged columns (default).\n" + CFAR_CLAIM_NOTE
    ),
    "uncertainty": (
        "Detection error bars - how far off each detection's range, Doppler and angle may be.\n\n"
        "extended (default): the precision of the spectral peak plus a floor (0.35 m, 0.8 m/s, 2.2 deg) for "
        "the wander of a real object's echo between its parts from frame to frame, fitted on real camera-"
        "truth data (docs/validation.md section 13). crb: the peak's precision alone (the old default): right "
        "for a simulated point target, far too small for real people and cars. The trackers use these error "
        "bars as their measurement noise."
    ),
    "signal_gate": (
        "Signal gate - with looks=measured or balanced, do not lower the looks for a real echo.\n\n"
        "A real echo spread along a column (a wheel's micro-Doppler, a fan) is seen by every channel alike, "
        "which also looks like 'fewer looks' and would raise the threshold right where a target is. The gate "
        "keeps K in a flagged column when no channel holds more than this fraction of its strongest noise "
        "direction (a coherent echo is spread over all channels; extra receiver noise sits on one). "
        "off = no gate (default); 0.5 is a typical value.\n" + CFAR_CLAIM_NOTE
    ),
    "os_k": (
        "OS-CFAR rank (fraction).\n\n"
        "Only used by the 'os' CFAR: the training cells are sorted and the one at this fraction is used "
        "as the noise estimate (0.75 = 75th percentile). Higher = more robust to nearby targets."
    ),
}

MATURITY_HELP = (
    "Maturity - how far you can trust an option's numbers (from radarbench.maturity, docs/maturity.md).\n"
    "- stable: proven on real radar data within a stated scope (or, for maths, against published results).\n"
    "- stable, re-audit pending: stable, but some evidence boxes are still open.\n"
    "- beta: matches theory and simulations with known truth; not yet proven on real data.\n"
    "- alpha: runs and is tested for basic cases; do not trust its numbers yet.\n"
    "Studio itself is alpha: check important results with the library directly."
)

TRACKER_FILTER_NOTE = (
    "\n\nFilters: the RadarBench tracker's own EKF and IMM steps are shown equal to the verified FilterPy port "
    "(radarbench.filters_filterpy: Kalman, EKF, UKF, IMM, alpha-beta; stable as a verified port) where the maths "
    "is the same. That port is a separate module for your own scripts; the trackers here do not use it."
)

SAR_HELP_UI = {
    "method": (
        "Image former - how the echoes from all rail positions are combined into one picture.\n\n"
        "For a point at (x, y) the distance from rail position x_p is sqrt((x - x_p)^2 + y^2); its echo "
        "phase there is -4*pi*distance/wavelength. Adding every position's echo after undoing that phase "
        "makes the point add up in phase only at its own pixel.\n"
        "- backprojection: does exactly that, pixel by pixel; exact for any rail shape, slower.\n"
        "- omega_k: the same physics done with FFTs (range migration + Stolt interpolation); fast, "
        "assumes a straight, evenly spaced rail.\nPlugins of kind 'sar_image' appear here too."
    ),
    "window": (
        "Range window - taper on each echo before the range FFT.\n\n"
        "No taper (rect) gives the sharpest peak (resolution c / 2B) but sidelobes only 13 dB down, so a "
        "bright reflector can hide a faint one beside it. Hann pushes sidelobes to about -31 dB at the cost "
        "of a peak about 1.6x wider. It acts along RANGE only: compare range_res_m and the range cut. (The "
        "table's pslr_db is the worse of range and cross-range, and cross-range sidelobes are not tapered.)"
    ),
    "aperture": (
        "Aperture window - taper across the rail positions (cross-range).\n\n"
        "The rail acts like one long antenna; cutting it off sharply at both ends gives cross-range "
        "sidelobes only 13 dB below a bright reflector. A Hann taper weights the ends down: sidelobes drop "
        "to about -31 dB, but the peak becomes about 1.6x wider, so two reflectors close together in "
        "cross-range can merge into one. rect = no taper."
    ),
    "upsample": (
        "Upsample - zero-padding factor of the range FFT.\n\n"
        "Each pixel needs the echo at its exact distance, which usually falls between range bins. "
        "Padding the FFT gives a finer grid to interpolate on (sharper, more accurate image) at the cost "
        "of time. It does not improve true resolution, which is set by the bandwidth."
    ),
    "autofocus": (
        "Autofocus - estimate and remove phase errors from imperfect rail positions.\n\n"
        "If the radar's true position differs from the assumed one by a fraction of a wavelength, the "
        "phases no longer line up and the image blurs. Autofocus measures that residual phase from "
        "bright points in the image and corrects it."
    ),
}

# One entry per taper name in core.WINDOWS. Numbers measured on radarbench.processing.get_window
# (256 points): highest sidelobe relative to the peak, and -3 dB peak width relative to rect.
WINDOW_HELP = {
    "default": "default: the waveform's own usual taper - Hann for FMCW chirps, rect (none) for pulsed radars.",
    "rect": (
        "rect: no taper at all. Sharpest peak (narrowest -3 dB width), but the highest sidelobe is only "
        "13 dB below the peak, so a strong echo can hide a weak one a few bins away."
    ),
    "hann": "hann: sidelobes about 31 dB down; the peak is about 1.6x wider than with rect.",
    "hamming": (
        "hamming: nearest sidelobe about 43 dB down, peak about 1.45x wider than rect; the far sidelobes "
        "fall off more slowly than Hann's."
    ),
    "blackman": "blackman: sidelobes about 58 dB down, but the peak is about 1.8x wider than rect.",
    "blackmanharris": (
        "blackmanharris: 4-term window, highest sidelobe about 92 dB down; the peak is about 2.0 bins "
        "wide. Use when a weak target sits next to a very strong one."
    ),
    "nuttall": "nuttall: 4-term window, highest sidelobe about 98 dB down; the peak is about 2.0 bins wide.",
    "taylor": (
        "taylor: sidelobes held near 35 dB down (nbar 4) with only about 1.3x peak widening - a good "
        "compromise, popular in radar."
    ),
    "chebyshev": "chebyshev: every sidelobe exactly 60 dB down (equal ripple); the peak is about 1.6x wider than rect.",
    "kaiser": "kaiser (beta 8.6): sidelobes about 63 dB down; the peak is about 1.8x wider than rect.",
}

VIEW_HELP = {
    "sar_image": (
        "SAR image: brightness = echo strength (dB below this image's own peak) at each point in front of the rail. "
        "x = position along the rail (cross-range), y = distance in front of it (range). Cyan crosses = true "
        "reflector positions (simulated scenes only). A sharp, round spot with dark surroundings is a good image; "
        "smearing along x means poor cross-range focus, along y poor range resolution; faint copies around a bright "
        "spot are sidelobes."
    ),
    "sar_cut": (
        "Cuts through the chosen reflector: brightness along x (left) and along y (right) for both chains, in dB "
        "below each image's own peak. Where a curve crosses the dotted -3 dB line gives its resolution; the dashed "
        "cyan lines show the theoretical -3 dB width. The bumps beside the main peak are sidelobes: rect windows give "
        "-13 dB, Hann about -31 dB but a wider peak."
    ),
    "sar_metrics": (
        "Image quality over all reflectors: how many were found, peak position errors, measured -3 dB resolution "
        "(range and cross-range, vs theory below the table), peak and integrated sidelobe ratios, and run time. "
        "A SAR image is of a stationary scene, so there is no velocity row. Green = better beyond noise."
    ),
    "rd": (
        "Range-Doppler map: along the bottom = radial velocity (m/s, + = moving away), up the side = range "
        "(distance, m). Colour = echo power in dB. Circles = detections of this chain; white crosses = true "
        "target positions (only for simulated scenarios)."
    ),
    "cut": (
        "CFAR cut: power along velocity at one range bin (choose it with the spin box). The dashed lines "
        "are the thresholds of chain A and chain B. Wherever the power crosses a threshold, that chain "
        "declares a detection - so you can see exactly why one chain found a target and the other did not."
    ),
    "topdown": (
        "Top-down view: the radar sits at (0, 0) looking up the y axis. Points are detections placed at "
        "their measured range and angle; white crosses are the true targets, grey crosses real but unscored "
        "objects (e.g. parked cars). For detection-only recordings: '+' = radarbench tracker output per chain, "
        "magenta diamonds = tracks reported by the radar itself, grey dots = the radar's raw detections. "
        "Tracks: trail of past positions, arrow = where the object will be in 1 s, dotted ellipse = 2-sigma "
        "position uncertainty, #n = track number. The view fits the scene, so x and y may have different scales: "
        "read distances from the axes."
    ),
    "metrics": (
        "Metrics over all processed frames.\n"
        "pd = fraction of true targets detected; false_per_frame = detections not matching any true target; "
        "range_rmse / velocity_rmse / angle_rmse = typical error (root-mean-square) of matched detections "
        "against truth - velocity is the Doppler measurement vs the true radial speed; mean_ms = processing "
        "time per frame. Green marks the better chain for each row (only when the difference is bigger than "
        "noise: any change in pd or false alarms, >5 % and >1/20 of a resolution bin for errors, >20 % for time).\n"
        "If the two chains found different targets, their error RMSEs are not like for like: the text below the "
        "table then also compares the errors on the targets BOTH chains found.\n"
        "Recordings have no truth: the truth-based rows read n/a, and only detection counts and time are shown."
    ),
    "perframe": (
        "Per-frame plot: number of detections (solid) and false alarms (dashed) in each frame for both "
        "chains. A good chain keeps detections at the number of true targets and false alarms near zero. "
        "For recordings (no truth) only the detection counts are drawn: false alarms are unknown there."
    ),
}

ABOUT_HTML = """
<h2>RadarBench Studio</h2>
<p>A workbench for testing changes to a radar signal-processing chain.</p>

<h3>What is A/B testing?</h3>
<p>You run the <b>same data</b> through two processing chains: <b>A</b> (the baseline, usually the
stock settings) and <b>B</b> (the candidate, e.g. your new CFAR plugin). Because the input is
identical, any difference in the results comes from the processing change alone.</p>
<p>With a simulated <b>scenario</b> the true target positions and speeds are known, so each chain is
scored objectively:</p>
<ul>
<li><b>pd</b> - probability of detection: of all true targets in all frames, what fraction was found.</li>
<li><b>false_per_frame</b> - detections that do not match any real target, per frame.</li>
<li><b>range_rmse</b>, <b>velocity_rmse</b>, <b>angle_rmse</b> - how far the measured range,
radial velocity (Doppler) and angle are from the truth (root-mean-square).</li>
<li><b>mean_ms</b> - processing time per frame.</li>
</ul>
<p>Better is: higher pd, fewer false alarms, smaller errors - and not much slower. One frame can be
luck; look at the totals over many frames.</p>
<p>A <b>recording</b> has no truth: nobody knows where the real targets were, so pd, false alarms and
errors cannot be measured - only detection counts and time. More detections is not automatically better.</p>
<p>If the chains found different targets, their errors are averaged over different sets; Studio then also
compares the errors on the targets <b>both</b> found (like for like).</p>

<h3>The processing chain (first principles)</h3>
<ol>
<li><b>Clutter removal</b> - subtract the part of the echo that is the same in every chirp (things that
do not move).</li>
<li><b>Range FFT</b> - each chirp's echo becomes a profile of power versus distance.</li>
<li><b>Doppler FFT</b> - the phase change of each range cell from chirp to chirp gives velocity.</li>
<li><b>CFAR</b> - decide which cells are targets by comparing with a local noise estimate.</li>
<li><b>Angle</b> - compare the phase across antennas to find direction.</li>
<li><b>Detection filter</b> - optional clean-up of the detection list.</li>
</ol>

<h3>How far to trust each option (maturity)</h3>
<p>Hover over any setting: the last line of its tooltip says how well that choice is proven, from
<code>radarbench.maturity</code> (the page <code>docs/maturity.md</code>):</p>
<ul>
<li><b>stable</b> - proven on real radar data within a stated scope (or, for maths, against published results).</li>
<li><b>stable, re-audit pending</b> - stable, but some evidence boxes are still open.</li>
<li><b>beta</b> - matches theory and simulations with known truth; not yet proven on real data.</li>
<li><b>alpha</b> - runs and is tested for basic cases; do not trust its numbers yet.</li>
<li><b>... but not this combination</b> - the part is stable, but your settings as a whole are not what was
proven; the line lists what differs (for CFAR, e.g. "Pfa 1e-6: reported, not validated").</li>
</ul>
<p>Studio itself is <b>alpha</b>: for an important result, re-run it with the library directly.</p>

<h3>Writing your own stage</h3>
<p>Write a Python file with a function decorated by
<code>@register("cfar", "my_name", description="...")</code>, put it in your plugins folder
(<code>~/.radarbench/plugins</code>) or use <i>Open plugin...</i>, then press <b>Reload</b> (with <i>Auto-reload</i>
ticked, simply saving the file reloads it). Errors are explained in plain words in the log panel (file, line, what
the error usually means) and summarised in a red box; the app keeps running. See
<code>examples/plugins/my_first_plugin.py</code> and <code>docs/studio.md</code>.</p> """
