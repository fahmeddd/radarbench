"""What is proven in RadarBench, and what is still beta.

The rule
--------
A part is **stable** when its results have been checked against real recorded data with a known
truth or a published reference (the evidence is on the "RadarBench on real data" page,
``docs/validation.md``), or when it is pure mathematics checked against published closed-form
results (a formula is either right or wrong; there is no real-world behaviour left to prove).

Everything else is **beta**: it has been checked against theory and against RadarBench's own
simulator, with range *and* velocity compared to the truth, but nobody has yet run it on a real
radar's recording and compared it with an independent truth. Beta does not mean "probably wrong";
it means "not yet proven outside simulation". Each beta entry says what would prove it.

Every device reader is beta until a real file from that radar has been read and a known target has
come out at the right range *and* velocity (``hardware_verified`` on the adapter class).

Use :func:`status` to look one up, :func:`table` for the full list (the docs page
``docs/maturity.md`` is generated from it: ``python -m radarbench.maturity > docs/maturity.md``).
"""
from __future__ import annotations

from dataclasses import dataclass

STABLE = "stable"
BETA = "beta"


@dataclass(frozen=True)
class Maturity:
    """One part of RadarBench, its status, and the evidence (or what is missing)."""

    name: str        # what a user would call it
    where: str       # module, class or page
    status: str      # "stable" or "beta"
    evidence: str    # stable: what proves it; beta: what has been checked so far
    to_prove: str = ""  # beta only: what would move it to stable


_ENTRIES = [
    # ------------------------------------------------------------------ proven on real data
    Maturity("FMCW waveform model", "radarbench.waveforms.FMCW", STABLE,
             "Real FMCW recordings at 77 GHz (KTH/SAAB), 5.8 GHz (Glasgow) and 2.4 GHz (MIT coffee-can): a fixed "
             "reflector's Doppler is unbiased to 3 mm/s (1/50 of a velocity bin)."),
    Maturity("CW Doppler waveform model", "radarbench.waveforms.CWDoppler", STABLE,
             "Clinical 24 GHz CW recordings (vital signs vs ECG) and the MIT coffee-can radar's Doppler mode."),
    Maturity("Signal processing (windows, FFTs, static-clutter removal)", "radarbench.processing", STABLE,
             "Used on every real recording above; fixed-reflector Doppler bias 3 mm/s (KTH/SAAB)."),
    Maturity("Micro-Doppler spectrograms, features and classifiers", "radarbench.microdoppler", STABLE,
             "KTH/SAAB people/birds/multirotors/reflector: balanced accuracy 0.85 per 15 ms, 0.96 per second; "
             "Glasgow activities 0.62 (people the classifier never saw)."),
    Maturity("Machine-learning datasets and classifiers", "radarbench.ml", STABLE,
             "Classifiers scored on KTH/SAAB, Glasgow and RadarScenes (road users, balanced accuracy 0.73)."),
    Maturity("Ego-motion (the radar's own speed)", "radarbench.egomotion", STABLE,
             "RadarScenes: median error 1-2 cm/s per scan; four radars combined, no scan off by more than 0.5 m/s; "
             "stationary/moving per detection agrees with the dataset in 97-99 %."),
    Maturity("Vital signs (breathing, heart rate)", "radarbench.vitals", STABLE,
             "Clinical 24 GHz radar vs ECG: 91 % of 20 s windows within 5 beats/min, no double-rate errors. "
             "Research and education only, not a medical device."),
    Maturity("MIT coffee-can radar (WAV reader and processing)", "radarbench.coffeecan", STABLE,
             "MIT's own ranging, Doppler and SAR recordings reproduce MIT's published figures."),
    Maturity("SAR imaging (rail SAR)", "radarbench.sar", STABLE,
             "MIT's coffee-can SAR recording reproduces MIT's published image (7 of 8 bright spots within 2 ft)."),
    Maturity("Real-data validation", "radarbench.validation", STABLE,
             "This is the evidence: every number on the real-data page comes from it."),
    # ------------------------------------------------------------------ pure maths, checked against theory
    Maturity("Detection theory (Swerling, ROC, required SNR)", "radarbench.detection_theory", STABLE,
             "Pure maths: matches published closed-form results and Monte-Carlo simulation."),
    Maturity("Radar equation and link budget", "radarbench.budget", STABLE,
             "Pure maths: matches the radar equation and published Albersheim/Shnidman results."),
    Maturity("Ambiguity function and staggered-PRF unwrapping", "radarbench.ambiguity", STABLE,
             "Pure maths: matches closed-form ambiguity functions and the Chinese-remainder unwrapping."),
    Maturity("Pulse-compression codes", "radarbench.waveforms.codes", STABLE,
             "Pure maths: sidelobe levels match the published values for each code family."),
    Maturity("Truth matching and scores", "radarbench.metrics / radarbench.bench", STABLE,
             "Pure bookkeeping, checked by hand-worked examples."),
    Maturity("Simulator (point targets)", "radarbench.simulate", STABLE,
             "Echo delay, Doppler and phase match closed-form physics for every waveform; it is the reference "
             "the other parts are tested against."),
    Maturity("Plugin registry, plotting, RadarBench's own file format", "radarbench.registry / plotting / "
             "devices.native", STABLE, "Tooling with no physical claim; round-trip tested."),
    Maturity("This stable / beta registry", "radarbench.maturity", STABLE,
             "Bookkeeping; tests keep it consistent with the code, the docs banners and the README."),
    Maturity("Speed-ups: NumPy reference and Numba engine", "radarbench.accel", STABLE,
             "Same results as the plain-NumPy reference (bit-exact selections, ~1e-9 relative sums), checked in CI "
             "with Numba installed."),
    # ------------------------------------------------------------------ beta: theory and simulation only
    Maturity("Processing chain (raw frame to detections)", "radarbench.pipeline", STABLE,
             "Real raw ADC from a TI AWR1843 car radar (Gao et al.), default settings, against camera-derived truth: "
             "a pedestrian found in 100 % of frames and a held-out cyclist in 79 % (chance 22 % and 0.4 %); range "
             "within ~0.4 m (camera depth is coarse), angle within 1-3.5 deg, Doppler within 0.04 m/s of the "
             "labelled range rate with the right sign in 94-97 % of moving frames."),
    Maturity("CFAR detectors", "radarbench.cfar", BETA,
             "False-alarm rates match exact theory (CA, OS, GO/SO, log-CFAR) in simulation. On real 77 GHz radar maps "
             "(CARRADA, 8 sequences, 36 million scored cells outside the labelled objects), CA, OS and log-CFAR "
             "false-alarm at 0.82-1.06x their design rate of 1e-2 when told the maps' noise averaging, measured from "
             "the same maps (estimate_n_integrated: 23-24 looks; 3 looks off moves CA to 0.65x or 1.11x), and find "
             "99-100 % of labelled objects (chance 44-54 %). At design rates of 1e-3 and 1e-4 they read 2-4x and "
             "14-27x: real unlabelled echoes (sidelobes, micro-Doppler, ghosts) put a floor near 1-3e-3 under the "
             "rate. The default CA-CFAR also finds real people and cyclists in raw TI AWR1843 data.",
             "False-alarm rate at strict settings (1e-4 down to the default 1e-6) on real noise-only data, such as "
             "a recording pointed at open sky or an absorber, with the noise averaging known in advance."),
    Maturity("Peak grouping and sub-bin interpolation", "radarbench.detection", STABLE,
             "Part of the chain checked on real raw TI AWR1843 data (see the processing-chain entry): range, angle and "
             "Doppler of real people and cyclists agree with camera-derived truth."),
    Maturity("Angle finding (beamscan, MVDR, MUSIC, ESPRIT, ...)", "radarbench.angle", STABLE,
             "All nine methods (Bartlett, FFT, beamscan, MVDR, MUSIC, IAA, root-MUSIC, ESPRIT, unitary ESPRIT) run on "
             "the same real detections from raw TI AWR1843 data (8-element array) agree with camera-derived angles: "
             "100 % of pedestrian frames within 8 deg with median error -1.8 to -2.9 deg, cyclist 77-78 % "
             "(chance 16 % and 2 %). ESPRIT's extra ~1 deg came from the board's uncalibrated receivers and goes "
             "away with channel calibration. Each scene holds one object: separating close objects is a separate "
             "(beta) entry."),
    Maturity("Angle: separating objects closer than a beamwidth", "radarbench.angle.estimate_angles", BETA,
             "MUSIC, root-MUSIC, ESPRIT, IAA and maximum-likelihood refinement resolve close sources and approach the "
             "Cramer-Rao bound in simulation.",
             "A real recording of two reflectors (or people) closer than one beamwidth, at measured angles."),
    Maturity("Beamforming (adaptive nulling, arrays, beam squint)", "radarbench.beamforming", BETA,
             "Nulls, gains and the Reed-Mallett-Brennan rule match theory in simulation.",
             "A real array recording with a known interferer or target directions."),
    Maturity("Point clouds from raw data", "radarbench.pointcloud", BETA,
             "Positions and velocities match the truth in simulation (classifying real point clouds is stable, "
             "see the ML entry).",
             "Point clouds from a real raw recording compared with measured target positions."),
    Maturity("Tracking (EKF, IMM, adaptive, alpha-beta)", "radarbench.tracking", BETA,
             "On raw TI AWR1843 data the tracker follows a pedestrian (99 %) and a cyclist with radial velocity within "
             "0.06 m/s of the labelled range rate. Grouping each object's detections first (cluster_detections) cuts "
             "tracks per person from 7.7 to 1.5. On CARRADA (8 sequences, range-Doppler only, every mover labelled), "
             "grouping takes tracks per object from 1.2-4.4 to 0.8-2.0 and tracks on no labelled object from 0.3-7.9 "
             "to 0.3-2.6 per frame, tracking 71-95 % of objects.",
             "One track per object for extended objects too (cars still get about two), objects crossing at near-zero "
             "radial speed (hidden by the static-scene notch), and tracking with angle on a fully labelled recording."),
    Maturity("Channel calibration", "radarbench.calibration", STABLE,
             "Recovers known gain and phase errors in simulation. On real raw TI AWR1843 data a phase calibration "
             "fitted on one recording (a walking person, camera angle as reference) and applied unchanged to another "
             "(a cyclist) brings ESPRIT into line with the other eight angle methods (median gap to Bartlett 0.73 deg "
             "to 0.10 deg)."),
    Maturity("Clutter models (ground, sea, rain)", "radarbench.clutter", BETA,
             "Strength and statistics match published models; realism against real clutter not checked.",
             "Compare simulated clutter statistics with a real clutter recording."),
    Maturity("Multipath (two-ray)", "radarbench.multipath", BETA,
             "Fade pattern matches the textbook two-ray model.",
             "A real low-elevation target over water or ground showing the predicted fades."),
    Maturity("Interference from other radars, and its removal", "radarbench.interference", BETA,
             "Burst timing and ghost positions match theory; removal measured in simulation.",
             "A real recording with a second radar nearby."),
    Maturity("Moving and scanning radars", "radarbench.platform / radarbench.scanning", BETA,
             "Geometry and Doppler of a moving or rotating radar match theory in simulation.",
             "A real moving-radar recording with ground truth (e.g. vehicle odometry)."),
    Maturity("Synthetic target injection", "radarbench.inject", BETA,
             "Injected targets come out at the injected range and velocity in simulation.",
             "Inject into a real recording and compare with a real target of the same kind."),
    Maturity("TDM-MIMO FMCW waveform model", "radarbench.waveforms.TDMMIMO", STABLE,
             "Real raw data from a TI AWR1843 (2 transmitters x 4 receivers): angles within 1-3.5 deg and Doppler "
             "within 0.04 m/s of camera-derived truth, including the transmitters' time-division phase correction."),
    Maturity("Pulsed, stepped-frequency and PMCW waveforms", "radarbench.waveforms", BETA,
             "Checked against theory and the simulator; no real recording from these radar types yet.",
             "A real recording from each radar type with a known target."),
    Maturity("Raw-file readers and live DCA1000 capture", "radarbench.datasets / radarbench.live / "
             "radarbench.aeris10", BETA,
             "Tested on files and network packets built byte for byte from the vendors' documents.",
             "Read a real file (or stream) and find a known target at the right range and velocity."),
    Maturity("RadarSimPy bridge", "radarbench.devices.radarsimpy", BETA,
             "Tested on arrays built in RadarSimPy's documented layout; RadarSimPy itself is never imported.",
             "Run check_convention() with a real RadarSimPy install."),
    Maturity("GPU speed-up (CuPy engine)", "radarbench.accel._cupy", BETA,
             "Written to match the NumPy reference; never run on a real NVIDIA GPU in CI.",
             "Run the backend tests on a machine with an NVIDIA GPU and CuPy installed."),
    Maturity("RadarBench Studio (desktop app)", "radarbench.studio", BETA,
             "Automated tests on Windows, Mac and Linux; layout checked at screen sizes from 1024 px to 4K.",
             "Use by real people on their own computers; report what breaks."),
]

ENTRIES: tuple[Maturity, ...] = tuple(_ENTRIES)

#: Docs pages whose main subject is a beta part: each carries a "Beta" banner (checked by the tests).
BETA_PAGES = {
    "beamforming.md": "radarbench.beamforming", "tutorials/02_range_doppler_cfar.md": "radarbench.cfar",
    "clutter.md": "radarbench.clutter", "multipath.md": "radarbench.multipath",
    "interference.md": "radarbench.interference", "platform.md": "radarbench.platform",
    "scanning.md": "radarbench.scanning", "injection.md": "radarbench.inject",
    "tracking.md": "radarbench.tracking", "radarsimpy.md": "radarbench.devices.radarsimpy",
    "studio.md": "radarbench.studio", "devices.md": "radarbench.devices",
    "tutorials/03_angle_point_clouds.md": "radarbench.pointcloud", "tutorials/04_tracking.md": "radarbench.tracking",
    "tutorials/07_real_recordings.md": "radarbench.devices", "tutorials/08_studio_plugin.md": "radarbench.studio",
    "tutorials/10_injection.md": "radarbench.inject", "tutorials/11_clutter_multipath.md": "radarbench.clutter",
    "tutorials/12_beamforming.md": "radarbench.beamforming",
}

BANNER_START = '!!! warning "Beta"'


def _entry_for(where: str) -> Maturity:
    for x in ENTRIES:
        if where in [w.strip() if w.strip().startswith("radarbench") else "radarbench." + w.strip()
                     for w in x.where.split("/")]:
            return x
    raise KeyError(where)


def banner(where: str, prefix: str = "") -> str:
    """The Markdown "Beta" banner for a docs page about ``where`` (``prefix`` = path back to docs/)."""
    if where == "radarbench.devices":
        devs = device_entries()
        n = sum(e.status == BETA for e in devs)
        text = (f"{n} of {len(devs)} device readers have not yet read a real file from their radar (so far only "
                "the MIT coffee-can readers have). Check range *and* velocity, including its sign, on a known "
                "target before trusting one.")
    else:
        e = _entry_for(where)
        text = f"Checked so far: {e.evidence} Not yet proven: {e.to_prove}"
    return f"{BANNER_START}\n    {text} See [what's proven, and what's beta]({prefix}maturity.md).\n"


_VERIFIED_EVIDENCE = {
    "coffeecan-ranging": "MIT's own recording: identical ramps to the proven coffee-can decoder (whose results "
                         "match MIT's published figures), including the inverted sync MIT describes.",
    "coffeecan-doppler": "MIT's own recording: identical samples to the proven decoder; the pipeline's median "
                         "traffic speed (9.25 m/s) agrees with the coffee-can speed tracker (9.08 m/s).",
}


def device_entries() -> list[Maturity]:
    """One entry per registered device reader: beta until ``hardware_verified`` is True."""
    from .devices import list_devices, get_device
    out = []
    for item in list_devices():
        name = item[0] if isinstance(item, tuple) else item
        if name == "radarbench":  # RadarBench's own file format: no hardware to verify (see the tooling entry)
            continue
        dev = get_device(name)
        ok = bool(getattr(dev, "hardware_verified", False))
        cls_name = dev.__name__ if isinstance(dev, type) else type(dev).__name__
        out.append(Maturity(
            f"Device reader: {name}", f"radarbench.devices ({cls_name})",
            STABLE if ok else BETA,
            _VERIFIED_EVIDENCE.get(name, "Checked on a real file from this radar.") if ok else
            "Tested on files built byte for byte from the documented format; never on a real file.",
            "" if ok else "Read a real file from this radar and find a known target at the right range and "
                          "velocity (including the velocity's sign)."))
    return out


def all_entries() -> list[Maturity]:
    return list(ENTRIES) + device_entries()


def status(name: str) -> str:
    """``"stable"`` or ``"beta"`` for a module, class or device name (e.g. ``"tracking"``,
    ``"radarbench.cfar"``, ``"FMCW"``, ``"ti-dca1000"``). Unknown names raise ``KeyError``."""
    key = name.lower().removeprefix("radarbench.")
    for e in all_entries():
        wheres = [w.strip().lower().removeprefix("radarbench.") for w in e.where.replace("(", "/").split("/")]
        last = [w.split(".")[-1] for w in wheres]
        if key in wheres or key in last or key == e.name.lower() or e.name.lower() == f"device reader: {key}":
            return e.status
    raise KeyError(f"no maturity entry for {name!r}; see radarbench.maturity.table()")


def is_beta(name: str) -> bool:
    return status(name) == BETA


def table() -> str:
    """The Markdown page ``docs/maturity.md``."""
    lines = [
        "# What's proven, and what's beta",
        "",
        "RadarBench marks every part as **stable** or **beta**:",
        "",
        "- **Stable**: checked against real recorded data with a known truth or a published reference (see",
        "  [RadarBench on real data](validation.md)), or pure mathematics checked against published",
        "  closed-form results.",
        "- **Beta**: checked against theory and RadarBench's simulator, with range *and* velocity compared",
        "  to the truth, but not yet run on a real radar's recording and compared with an independent",
        "  truth. Beta does not mean \"probably wrong\"; it means \"not yet proven outside simulation\".",
        "",
        "Each beta part says what would prove it. If you have the hardware or data to do that check,",
        "please [open an issue](https://github.com/fahmeddd/radarbench/issues/new/choose): that is the",
        "most valuable contribution there is.",
        "",
        "In Python: `radarbench.maturity.status(\"tracking\")` returns `\"stable\"` or `\"beta\"`.",
        "This page is generated from `radarbench/maturity.py`.",
        "",
    ]
    for title, st in (("Stable", STABLE), ("Beta", BETA)):
        rows = [e for e in all_entries() if e.status == st]
        lines += [f"## {title} ({len(rows)})", ""]
        if st == STABLE:
            lines += ["| Part | Where | Evidence |", "|---|---|---|"]
            lines += [f"| {e.name} | `{e.where}` | {e.evidence} |" for e in rows]
        else:
            lines += ["| Part | Where | Checked so far | What would prove it |", "|---|---|---|---|"]
            lines += [f"| {e.name} | `{e.where}` | {e.evidence} | {e.to_prove} |" for e in rows]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":  # python -m radarbench.maturity > docs/maturity.md
    print(table())
