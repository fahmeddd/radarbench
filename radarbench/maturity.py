"""What is proven in RadarBench, what is not yet, and the evidence for each part.

The ladder
----------
Every part of RadarBench sits on one of three levels, and each level is earned by evidence anyone
can check:

* **alpha** -- "exists and runs; don't trust its numbers yet". There is code, and tests that it runs
  and handles basic cases, but no claim that it matches theory or reality.
* **beta** -- "matches theory; not yet proven on real data". Quantitative tests against theory, or
  against a simulation whose truth is known, each with a stated tolerance, pass in CI. Any real-data
  results so far are reported, even when they miss the bar.
* **stable** -- "proven on real radar data, within a stated scope". Everything beta needs, plus all
  ten of the boxes in :data:`STABLE_BOXES` (a bar written before the results, real data with an
  independent truth, chance levels, held-out scoring, an untouched final-exam dataset, confidence
  intervals, velocity against truth, a test that re-runs the evidence, a separate check, and a
  stated scope).

Pure mathematics and bookkeeping (detection theory, the radar equation, ambiguity functions, codes,
metrics, the registry and other tooling) have no real-world behaviour left to prove: they earn
stable against closed-form or published results instead of boxes 2-7, and say so with
``evidence_type="maths"``.

A stable entry whose boxes have not all been ticked yet carries ``pending_reaudit=True`` and lists
the boxes still open in ``unmet``; the docs page shows it as "Stable -- re-audit pending", never as
plain stable. The flag is temporary: each such entry is either re-audited (and the boxes ticked) or
moved down a level.

Use :func:`status` to look one up, :func:`table` for the full list (the docs page
``docs/maturity.md`` is generated from it: ``python -m radarbench.maturity > docs/maturity.md``).
"""

from __future__ import annotations

from dataclasses import dataclass

ALPHA = "alpha"
BETA = "beta"
STABLE = "stable"
LEVELS = (ALPHA, BETA, STABLE)

MATHS = "maths"  # closed-form or published results; boxes 2-7 do not apply
REAL_DATA = "real data"  # recorded radar data with an independent truth
SIMULATION = "simulation"

#: The ten boxes a non-maths part must tick to be stable (numbered as in ``unmet``).
STABLE_BOXES = {
    1: "A written bar (what counts as passing), set before the results were seen.",
    2: "Real recorded data, with a truth that does not come from the radar itself (camera, ECG, GPS, "
    "measured geometry), or a published reference result.",
    3: "A chance level printed beside every score (what guessing would get).",
    4: "Held-out scoring for anything that was tuned: settings chosen on one set of recordings, scored on others.",
    5: "At least one untouched final-exam dataset, used only once, for the final score.",
    6: "Sample counts and 95 % confidence intervals, counted over truly independent samples.",
    7: "Speed (velocity) compared with the truth wherever the data has it.",
    8: "A test that re-runs the evidence whenever the data is present.",
    9: "A separate check, made after the part was written, that re-derived the headline numbers.",
    10: "A stated scope, plus what is not covered.",
}
MATHS_BOXES = (1, 8, 9, 10)  # the boxes a maths entry still needs


@dataclass(frozen=True)
class Maturity:
    """One part of RadarBench, its level, and the evidence (or what is missing).

    ``status`` is the level (``"alpha"``, ``"beta"`` or ``"stable"``; also readable as ``level``).
    """

    name: str  # what a user would call it
    where: str  # module, class or page
    status: str  # "alpha", "beta" or "stable"
    evidence: str  # what has been checked so far (stable: what proves it)
    to_prove: str = ""  # alpha/beta: what would move it up a level
    scope: str = ""  # what the claim covers (radar types, conditions)
    bar: str = ""  # the pass mark, in words
    datasets: tuple = ()  # recordings (or references) the evidence comes from
    evidence_test: str = ""  # test file or node id that re-runs the evidence
    final_exam: str = ""  # the untouched dataset used only for the final score
    reviewed: str | None = None  # how the headline numbers were re-derived, and when
    not_covered: str = ""  # what the claim does not cover
    evidence_type: str = ""  # "real data", "maths" or "simulation"
    pending_reaudit: bool = False  # stable, but some boxes not yet ticked (shown on the docs page)
    unmet: tuple = ()  # the box numbers (STABLE_BOXES) still open

    @property
    def level(self) -> str:
        return self.status


#: Boxes assumed open for a part labelled stable before the ladder existed, until someone checks them.
DEFAULT_UNMET = (1, 3, 4, 5, 6, 7, 9)


def _stable_pending(
    name, where, evidence, *, scope, datasets, test, not_covered, bar="", unmet=DEFAULT_UNMET, evidence_type=REAL_DATA
):
    """A part labelled stable before the ten-box ladder existed: kept stable for now, shown as
    "re-audit pending" with the boxes that are not (yet) ticked."""
    return Maturity(
        name,
        where,
        STABLE,
        evidence,
        scope=scope,
        bar=bar,
        datasets=tuple(datasets),
        evidence_test=test,
        not_covered=not_covered,
        evidence_type=evidence_type,
        pending_reaudit=True,
        unmet=tuple(unmet),
    )


def _maths(name, where, evidence, *, scope, test, not_covered, bar="", unmet=(1, 9)):
    """Pure maths or tooling: stable against closed-form or published results (boxes 2-7 do not
    apply). ``unmet`` lists the remaining boxes (1, 8, 9, 10) not yet ticked."""
    return Maturity(
        name,
        where,
        STABLE,
        evidence,
        scope=scope,
        bar=bar,
        evidence_test=test,
        not_covered=not_covered,
        evidence_type=MATHS,
        pending_reaudit=bool(unmet),
        unmet=tuple(unmet),
    )


_ENTRIES = [
    # ------------------------------------------------------------------ proven on real data
    _stable_pending(
        "FMCW waveform model",
        "radarbench.waveforms.FMCW",
        "Real FMCW recordings at 77 GHz (KTH/SAAB), 5.8 GHz (Glasgow) and 2.4 GHz (MIT coffee-can): a fixed "
        "reflector's Doppler is unbiased to 3 mm/s (1/50 of a velocity bin).",
        scope="Sawtooth FMCW chirps at 2.4-77 GHz; range and Doppler of fixed and moving reflectors.",
        datasets=("KTH/SAAB 77 GHz", "Glasgow 5.8 GHz", "MIT coffee-can 2.4 GHz"),
        test="tests/test_validation_real.py::test_kth_doppler_sign_and_velocity",
        not_covered="Triangle and stepped chirps on real hardware; chirp non-linearity; very long ranges.",
    ),
    _stable_pending(
        "CW Doppler waveform model",
        "radarbench.waveforms.CWDoppler",
        "Clinical 24 GHz CW recordings (vital signs vs ECG) and the MIT coffee-can radar's Doppler mode.",
        scope="Continuous-wave Doppler radars (24 GHz clinical, 2.4 GHz coffee-can): Doppler and phase.",
        datasets=("Clinical 24 GHz CW vital-signs recordings", "MIT coffee-can 2.4 GHz"),
        test="tests/test_vitals.py::test_real_all_recordings_pooled",
        not_covered="Range (a CW radar measures none); fast targets far from the recorded speeds.",
    ),
    _stable_pending(
        "Signal processing (windows, FFTs, static-clutter removal)",
        "radarbench.processing",
        "Used on every real recording above; fixed-reflector Doppler bias 3 mm/s (KTH/SAAB).",
        scope="Windows, range and Doppler FFTs and static-clutter removal as used in the real-data checks.",
        datasets=("KTH/SAAB 77 GHz", "TI AWR1843 raw ADC (Gao et al.)"),
        test="tests/test_validation_real.py::test_kth_doppler_sign_and_velocity",
        not_covered="Settings far from the defaults (e.g. no window, extreme zero-padding) on real data.",
    ),
    Maturity(
        "Micro-Doppler spectrograms, features and classifiers",
        "radarbench.microdoppler",
        BETA,
        "Stable until 22 Dec 2026, when the re-audit found too little evidence for the label (the scores themselves "
        "reproduced). KTH/SAAB people/birds/multirotors/reflector, recordings kept apart: balanced accuracy 0.85 per "
        "15 ms, 0.96 per second (chance 0.25); body speed within 3 mm/s on fixed reflectors. Glasgow activities, "
        "person numbers kept apart: 0.62 (chance 0.17). The spectrogram equals SciPy's.",
        to_prove="A pass rule committed before the scores; confidence intervals by recording or person; a test on "
        "untouched recordings and people (all of KTH/SAAB and Glasgow has been used); aircraft types the "
        "classifier has not seen (all six occur in training); limb speeds checked against truth; why speeds "
        "on Glasgow read about 0.8 of the range rate (their direction was reversed until 22 Dec 2026); an exact reference for every feature.",
        scope="Spectrogram features and the shipped classifiers on the two datasets named.",
        datasets=("KTH/SAAB 77 GHz", "Glasgow 5.8 GHz"),
        evidence_test="tests/test_validation_real.py::test_kth_classification_recording_disjoint",
        not_covered="Other radars, ranges and classes; sit vs stand on Glasgow is near chance.",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Naming objects from points and range-Doppler picture together",
        "radarbench.twoviews",
        BETA,
        "Raw TI AWR1843 recordings (22, four days), people, cyclists and cars, whole days held out: 80.2 % right with both views, 74.8 % with the points and 73.9 % with the range-Doppler picture alone "
        "(chance 33 %); gain over the points 5.4 percentage points [0.8, 11.0]. A comparison without pass marks, on recordings used before (docs/validation.md section 24). "
        "ROS 2 messages checked byte for byte against an independent library.",
        to_prove="Pass marks set beforehand and untouched recordings; another radar; an answer for things of no known class; the live ROS 2 node on a ROS 2 system with a real driver; drones and birds from a radar with several antennas.",
        scope="People, cyclists and cars that move, one AWR1843 standing still, after training on recordings of the same radar.",
        datasets=("TI AWR1843 raw ADC (Gao et al.)",),
        evidence_test="tests/test_twoviews.py",
        not_covered="Clutter that gets a name, objects standing still, motorbikes, bags from real radar drivers.",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Drone or not, from the Doppler picture",
        "radarbench.dronebird",
        BETA,
        "St Andrews 24 GHz, 64 exam recordings, 23 Dec 2026, 19 of 19 rules met (tests/evidence/dronebird; docs/validation.md section 23): drones found and others left alone "
        "98.1 % on average [94.6, 100.0] (chance 50 %); hovering drones 100 %, moving 96.2 %; called a drone: birds 3.8 %, scenery 0 %, noise 0 %, other objects 3.5 %. "
        "5 to 25 dB weaker: 100 %, 91.8 % and the same false alarms. Training and exam share the site, the days and some flights: without the shared flying session moving drones are found "
        "85 % of the time, and 42 % when 5 to 25 dB weaker. With faded blades in training and whole flights held out (not an exam): 91 % and 60 %. A drone model kept out of training: 93 to 100 %. "
        "Known fault: visible background noise is taken for a drone. With 6 to 10 dB of it added, 76 to 97 % of birds, all scenery and 71 to 98 % of empty air are called drones.",
        to_prove="Background noise that no longer decides the answer; recordings from another site, with drones and birds on the same days, divided by flying session; faint drones in motion found without having their flight in training; many more moving drones, of several models; an exam whose pass marks are in this repository before it is "
        "scored; body speed against a distance track; objects found automatically, not cut out by hand; birds in flight in larger numbers; machines with rotating parts.",
        scope="One object at a time, already cut out, 24 GHz (and 94 GHz in cross-validation), after training on recordings of the same radar.",
        datasets=("St Andrews 24 GHz and 94 GHz Doppler pictures",),
        evidence_test="tests/test_dronebird.py",
        not_covered="Pictures with visible background noise; a radar it was not trained on (trained on 94 GHz alone it finds 64 % of the moving drones at 24 GHz), other places, several objects in one cell, finding the object.",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Machine-learning datasets and classifiers",
        "radarbench.ml",
        BETA,
        "Stable until 22 Dec 2026, when the re-audit found too little evidence for the label. Classifiers scored on "
        "KTH/SAAB, Glasgow and RadarScenes. RadarScenes road users, objects kept apart: balanced accuracy 0.73 "
        '(chance 0.20), but plain accuracy 74 %, below the 80 % of always answering "car", and two-wheeler precision '
        "0.11. Its clusters were made by hand, which a radar in use does not have. The dataset generator is checked in "
        "simulation only.",
        to_prove="A pass rule committed before the scores; a test on untouched recordings with clusters made "
        "automatically; plain accuracy above the most common class; at least 20 objects of every class; "
        "intervals by object; a comparison with standard classifiers; cluster speed checked against truth.",
        scope="The shipped feature sets and classifiers, with recording-, person-number- or object-disjoint splits.",
        datasets=("KTH/SAAB 77 GHz", "Glasgow 5.8 GHz", "RadarScenes 77 GHz"),
        evidence_test="tests/test_validation_real.py::test_radarscenes_cluster_classification_beats_chance",
        not_covered="Deep-learning models; rare classes on RadarScenes (10 two-wheelers, 14 pedestrian groups).",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Ego-motion (the radar's own speed)",
        "radarbench.egomotion",
        STABLE,
        "Re-audited against a bar committed 22 Dec 2026 before its recordings were downloaded (tests/evidence/moving_radar/egomotion_bar.json; docs/validation.md section 22): 20 of 20 rules on held-out and in "
        "the final exam. Exam: speed from one scan of one car radar within 0.032 m/s [0.021, 0.049] (median; chance 4.8), 0.03 % of scans off by more than 0.5 m/s, 94 % of stationary and "
        "99.9 % of moving points recognised (6 RadarScenes recordings of a driving car; 3 more were parked); 3-D velocity of a hand-carried radar within 0.10, 0.11 and 0.13 m/s forward, sideways and up (root mean square; "
        "chance 0.77, 0.50, 0.31; 6 ColoRadar recordings).",
        scope="Stationary surroundings in view: car-mounted 77 GHz radars in traffic above 1 m/s (2-D), and a TI AWR1843 carried at walking pace (3-D).",
        bar="tests/evidence/moving_radar/egomotion_bar.json: car median error at most 0.05 m/s (upper interval end), usable in 90 % of scans, at most 1 % off by 0.5 m/s, 85 % of stationary and 95 % of moving points "
        "recognised; rig per axis no worse than published for the same radar and rig (0.135, 0.159, 0.249 m/s).",
        datasets=(
            "RadarScenes 77 GHz (3 tuning, 6 held-out, 9 exam recordings)",
            "ColoRadar AWR1843 (4 tuning, 5 held-out, 6 exam recordings)",
        ),
        final_exam="Nine RadarScenes and six ColoRadar recordings chosen by number beforehand, scored once on 22 Dec 2026.",
        reviewed="Separate check 22 Dec 2026: six car and six rig exam recordings re-derived with separate code, order of events confirmed; corrections to code and wording were asked for and made.",
        not_covered="Scenes with few stationary reflectors, aircraft and boats, a car's pitch and roll. Several radars combined and tracking over time were checked before (section 3) but not in this exam.",
        evidence_test="tests/test_moving_radar.py",
        evidence_type=REAL_DATA,
    ),
    _stable_pending(
        "Vital signs (breathing, heart rate)",
        "radarbench.vitals",
        "Clinical 24 GHz radar vs ECG: 91 % of 20 s windows within 5 beats/min, no double-rate errors. "
        "Research and education only, not a medical device.",
        scope="Resting adults at close range, 24 GHz CW, heart rate against ECG.",
        datasets=("Clinical 24 GHz CW vital-signs recordings (ECG truth)",),
        test="tests/test_vitals.py::test_real_all_recordings_pooled",
        not_covered="Moving people, other frequencies, breathing rate (only a reference estimate exists), "
        "any medical use.",
    ),
    _stable_pending(
        "MIT coffee-can radar (WAV reader and processing)",
        "radarbench.coffeecan",
        "MIT's own ranging, Doppler and SAR recordings reproduce MIT's published figures.",
        scope="WAV recordings from MIT's coffee-can radar course kit.",
        datasets=("MIT coffee-can course recordings (published figures as reference)",),
        test="tests/test_coffeecan.py::test_mit_ranging_example",
        not_covered="Home-built kits that differ from MIT's (other ramp shapes, sample rates are simulated only).",
    ),
    _stable_pending(
        "SAR imaging (rail SAR)",
        "radarbench.sar",
        "MIT's coffee-can SAR recording reproduces MIT's published image (7 of 8 bright spots within 2 ft).",
        scope="Rail (straight-line) SAR at 2.4 GHz from the MIT recording; other geometries in simulation.",
        datasets=("MIT coffee-can SAR recording (published image as reference)",),
        test="tests/test_coffeecan.py::test_mit_sar_example_stops",
        not_covered="Airborne or spaceborne SAR, autofocus (PGA) on real data, moving-target imaging.",
    ),
    _maths(
        "Real-data validation",
        "validation",
        "This is the evidence: every number on the real-data page comes from it. Its scoring helpers "
        "(confidence intervals, chance levels, matching) are bookkeeping checked by hand-worked examples.",
        scope="Loading the public datasets and scoring RadarBench against their truth.",
        test="tests/test_validation_tools.py",
        not_covered="Whether a given dataset's own truth is right (each section of docs/validation.md says "
        "how good its truth is).",
    ),
    # ------------------------------------------------------------------ pure maths, checked against theory
    _maths(
        "Detection theory (Swerling, ROC, required SNR)",
        "radarbench.detection_theory",
        "Pure maths: matches published closed-form results and Monte-Carlo simulation.",
        scope="Swerling 0-4 detection probabilities, ROC curves and required SNR.",
        test="tests/test_detection_theory.py",
        not_covered="Real targets whose fluctuation follows none of the Swerling models.",
    ),
    _maths(
        "Radar equation and link budget",
        "radarbench.budget",
        "Pure maths: matches the radar equation and published Albersheim/Shnidman results.",
        scope="Monostatic radar equation, losses, Albersheim and Shnidman approximations.",
        test="tests/test_detection_theory.py",
        not_covered="Whether a real radar's losses match the numbers you put in.",
    ),
    _maths(
        "Ambiguity function and staggered-PRF unwrapping",
        "radarbench.ambiguity",
        "Pure maths: matches closed-form ambiguity functions and the Chinese-remainder unwrapping.",
        scope="Ambiguity functions of the shipped waveforms; range/velocity unwrapping with staggered PRFs.",
        test="tests/test_waveforms_v2.py",
        not_covered="Hardware effects (phase noise, non-linear chirps) on the ambiguity function.",
    ),
    _maths(
        "Pulse-compression codes",
        "radarbench.waveforms.codes",
        "Pure maths: sidelobe levels match the published values for each code family.",
        scope="Barker, polyphase and other shipped code families: autocorrelation and sidelobes.",
        test="tests/test_radars.py",
        not_covered="Transmitter distortion of the code on real hardware.",
    ),
    _maths(
        "Truth matching and scores",
        "radarbench.metrics / radarbench.bench",
        "Pure bookkeeping, checked by hand-worked examples.",
        scope="Matching detections and tracks to truth, and the scores computed from the matches.",
        test="tests/test_metrics_report.py",
        not_covered="Whether a chosen gate size suits a given radar (the user picks it).",
    ),
    _maths(
        "Simulator (point targets)",
        "radarbench.simulate",
        "Echo delay, Doppler and phase match closed-form physics for every waveform; it is the reference "
        "the other parts are tested against.",
        scope="Point targets: delay, Doppler, phase, array response and receiver noise.",
        test="tests/test_simulate_timing.py",
        not_covered="Extended objects, real clutter and hardware imperfections (separate beta parts).",
    ),
    _maths(
        "Plugin registry, plotting, RadarBench's own file format",
        "radarbench.registry / plotting / devices.native",
        "Tooling with no physical claim; round-trip tested.",
        scope="Registering stages, drawing figures, writing and reading RadarBench's own files.",
        test="tests/test_plotting_truth.py",
        not_covered="Nothing physical: these parts make no claim about radar data.",
    ),
    _maths(
        "This alpha / beta / stable registry",
        "radarbench.maturity",
        "Bookkeeping; tests keep it consistent with the code, the docs banners and the module map.",
        scope="The level, evidence and missing boxes of every part, and the pages generated from them.",
        test="tests/test_maturity.py",
        not_covered="Whether each entry's evidence is right: that is the separate check's job (box 9).",
    ),
    _maths(
        "Speed-ups: NumPy reference and Numba engine",
        "radarbench.accel",
        "Same results as the plain-NumPy reference (bit-exact selections, ~1e-9 relative sums), checked in CI "
        "with Numba installed.",
        scope="The Numba engine against the NumPy reference on the same inputs.",
        test="tests/test_accel.py",
        not_covered="The GPU (CuPy) engine, which is alpha.",
    ),
    # ------------------------------------------------------------------ the processing chain
    _stable_pending(
        "Processing chain (raw frame to detections)",
        "radarbench.pipeline",
        "Real raw ADC from a TI AWR1843 car radar (Gao et al.), default settings, against camera-derived truth: "
        "a pedestrian found in 100 % of frames and a held-out cyclist in 79 % (chance 22 % and 0.4 %); range "
        "within ~0.4 m (camera depth is coarse), angle within 1-3.5 deg, Doppler within 0.04 m/s of the "
        "labelled range rate with the right sign in 94-97 % of moving frames. A bug that gave TDM-MIMO "
        "detections a range uncertainty of up to ~1e12 m was fixed in December 2026 (CHANGELOG, Fixed).",
        scope="77 GHz TDM-MIMO FMCW (TI AWR1843), default settings, people and cyclists within 25 m.",
        datasets=("TI AWR1843 raw ADC, Gao et al. (camera truth)",),
        test="tests/test_validation_raw_adc.py::test_cyclist_held_out_accuracy",
        not_covered="Other radars' raw data; cars (only 55 moving frames); crowded scenes; the false-alarm "
        "rate of its default (plain) CFAR on real noise, which runs 7-34x hot on raw TI AWR1843 "
        "noise at 1e-4 to 1e-6 (PipelineSettings(cfar_equalise=True) fixes most of it; CFAR is "
        "stable (re-audit pending) only with equalise=True on the TI AWR1843 at 1e-3 to 1e-5); "
        "the per-detection error bars (range_std, velocity_std, angle_std_deg): since 17 Dec 2026 "
        "the per-peak value plus a floor fitted on TI camera truth, calibrated on held-out recordings "
        "(docs/validation.md section 13) but not part of this claim; the detections themselves are "
        "unchanged.",
        # checked (docs/validation.md section 5): chance levels beside every score (3), conventions fitted on
        # the pedestrian and the cyclist held out (4), Doppler against the camera's range rate (7)
        unmet=(1, 5, 6, 9),
    ),
    Maturity(
        "CFAR detectors",
        "radarbench.cfar",
        STABLE,
        "Stable, re-audit pending (box 1 open): promoted on 16 Dec 2026 by the owner as the single "
        "exception to the frozen re-audit list, after the separate check recommended it. On one radar, with "
        "a bar set after the results: on 16 Dec 2026, after the exams, the owner moved "
        "the bar to 1e-3, 1e-4 and 1e-5 (1e-6 reported only) and dropped the second radar (box 1 open until a new "
        "untouched exam is scored against this bar). All of this evidence comes from one radar, the TI AWR1843 "
        "(77 GHz, Gao et al. recordings). Under it the TI AWR1843 second exam (scored once, 32.3 "
        "million cells) passes: CA / OS / log 1.05-1.07x at 1e-3, 1.18-1.19x at 1e-4 and 1.23 / 1.28 / 1.24x at "
        "1e-5 (upper limits at most 1.41x), but only with the radar's own mover checks: from the labels alone it "
        "reads 3.43 / 5.01 / 4.86x at 1e-5. The third exam (neighbours=2) agrees at 1e-3 and 1e-4 and is undecided at 1e-5 (1.56x, 0.72-2.97x). "
        "At 1e-6: reported, not validated (second exam 2.10x). "
        "False-alarm rates match exact theory (CA, OS, GO/SO, log-CFAR) in simulation, also through the full TI "
        "AWR1843 chain (white noise, 18.4 million cells: 0.89-0.98x at 1e-4 and 1e-5, 0.60-0.82x at 1e-6 from 11-15 "
        "alarms where 18.4 were expected; slightly conservative). On real raw AWR1843 noise (8 looks from the "
        "channel count, equalise=True) with the channels balanced in the columns that have too few looks "
        "(cfar.effective_looks, cfar.balance_channels, looks=; the cause there is one channel carrying extra noise) "
        "and a noise-only rule that keeps every cell a labelled or radar-seen mover could reach (December 2026, round "
        "2): eight tuning recordings (34.7 million cells, the same for every method) read 1.05-1.07x at 1e-4 and "
        "1.53-1.56x at 1e-6 (8 looks everywhere: 1.17-1.19x and 2.05-2.14x); the second, untouched final exam (12 "
        "recordings chosen from labels only, scored once: 33.1 million cells) reads CA / OS / log 1.18 / 1.19 / "
        "1.18x at 1e-4, upper 95 % limits 1.21-1.23x, and 2.12 / 2.15 / 2.12x at 1e-6, upper limits 2.63-2.71x; "
        "re-analysed with one fixed detector for the movers (32.3 million cells) 1.18x and 2.10x, and from the "
        "labels alone (40.8 million cells, unlabelled movers kept in) 1.42x and 22x. Round 3 traced the excess at 1e-6 "
        "to two places: a few cells at a fixed range and speed that hold a steady signal from one direction (not "
        "noise; 41 % of the excess) and the columns next to the strong reflectors (38 %); balancing those neighbours "
        "too (balance_channels(neighbours=2)) brings the tuning data to CA 1.41x, OS and log 1.33x at 1e-6 (upper "
        "limits 1.77-1.87x, the larger of the two intervals' limits) with the same detections; the third exam (the last 2 unused recordings, 0.58 million "
        "cells, scored once) reads 1.06-1.11x at 1e-4 (upper limits 1.48-1.56x) and is too small to test 1e-6 (1 "
        "alarm, 0.6 expected). The radar's own mover checks "
        "remove cells that hold many alarms, so they are not independent of the count. Measured looks are a "
        "second-moment approximation (balance the channels too) and can hide a target inside a coherent "
        "echo's column (signal_gate is the opt-in guard). The first exam (round 1) failed on a "
        "car that the old noise-only rule let in. No second radar qualifies: Glasgow 5.8 GHz and Rad-R (cascaded "
        "77 GHz) carry persistent Doppler lines, KTH/SAAB has too few cells (CA 1.53x and log 0.83x at 1e-4), "
        "RaDICaL and ColoRadar are unreachable, RADIal (moving, Doppler-multiplexed) has no rule-defined noise "
        "cells; of a dozen more checked in round 3, RT-Pose measures too slow a speed range to leave noise-only "
        "cells and RaDelft, K-Radar and HuPR need an access request. On CARRADA maps CA, OS and log land at 0.82-1.06x at 1e-2 and find 99-100 % of labelled objects "
        "(chance 44-54 %).",
        to_prove="Box 1: a new untouched exam (this radar or another), scored once against the bar as changed on "
        "16 Dec 2026. Wider scope: another radar's raw noise (multi-channel, still platform, no "
        "persistent spurs, 10-30 million noise-only cells) would extend the scope; RaDelft, K-Radar and "
        "HuPR need an access request.",
        scope="False-alarm control at 1e-3 to 1e-5 on the TI AWR1843 (77 GHz, Gao et al. recordings) for CA, OS and"
        " log-CFAR with equalise=True, measured looks and balanced channels, neighbours=0 (the round-2 "
        "configuration scored on the second exam), with noise-only cells defined by the camera labels plus "
        "the radar's own mover checks. Not covered: balance_channels(neighbours=2) is opt-in and not covered "
        "by the stable claim (tested only on the 0.58-million-cell third exam, undecided at 1e-5); on labels "
        "alone 1e-5 fails (CA / OS / log 3.43 / 5.01 / 4.86x); other radars not validated; 1e-6 reported, not"
        " validated. (KTH/SAAB: seen, not validated; CARRADA's archived maps: seen at 1e-2 only.)",
        datasets=(
            "TI AWR1843 raw ADC (Gao et al.)",
            "KTH/SAAB 77 GHz",
            "CARRADA 77 GHz maps",
            "Glasgow 5.8 GHz and Rad-R 77 GHz (tried, unusable for this test)",
        ),
        bar="Measured false-alarm rate within 2x of the design rate at 1e-3, 1e-4 and 1e-5, upper 95 % limit (the "
        "larger of exact and block-bootstrap) included, on raw receiver noise, method fixed on tuning "
        "recordings and scored once on an untouched final exam; 1e-6 reported, not required. (Changed twice "
        "on 16 Dec 2026 by the owner, after the exams: the bar first written was 1e-4 and 1e-6 on two "
        "different radars; the second-radar requirement was then dropped.)",
        evidence_test="tests/test_validation_cfar_noise.py",
        reviewed="Separate checks of 16 Dec 2026: round 3 approved (defaults bit-identical, no exam leakage, "
        "arithmetic recomputed); the 1e-3 to 1e-5 bar change checked and merged; the one-radar scope "
        "checked (every exam-2 upper limit recomputed, at most 1.41x) and recommended for stable, "
        "re-audit pending.",
        pending_reaudit=True,
        unmet=(1,),  # box 1: the bar was set after the results (owner, 16 Dec 2026)
        final_exam="TI AWR1843: first exam (5 recordings, round 1, failed, now tuning data); second exam "
        "GAO_EXAM2_SEQUENCES (12 recordings, scored once in round 2: passes at 1e-3, 1e-4 and 1e-5, fails "
        "at 1e-6); "
        "third exam GAO_EXAM3_SEQUENCES (2 recordings, scored once in round 3: passes at 1e-3 and 1e-4, "
        "undecided at 1e-5, too small to test 1e-6)",
        not_covered="Other radars not validated (all evidence is from the TI AWR1843; another receiver's noise "
        "and spurs may differ: measure the rate on its noise-only cells first); "
        "1e-6 within 2x on any radar (reported only); 1e-5 without the radar's own mover checks "
        "(labels alone: CA / OS / log 3.43 / 5.01 / 4.86x); balance_channels(neighbours=2) (opt-in, "
        "undecided at 1e-5 on the small third exam); KTH/SAAB (seen, not validated); the persistent fixed-cell signals that remain (a noise-only "
        "rule question); anything but the TI AWR1843 for equalise, measured looks and "
        "balancing; detection probability with balancing on real targets; movers that are never "
        "labelled and never seen by the radar's own checks; GO/SO-CFAR on real data; CARRADA's "
        "archived maps below 1e-2 (real unlabelled echoes set a floor).",
        evidence_type=REAL_DATA,
    ),
    _stable_pending(
        "Peak grouping and sub-bin interpolation",
        "radarbench.detection",
        "Part of the chain checked on real raw TI AWR1843 data (see the processing-chain entry): range, angle and "
        "Doppler of real people and cyclists agree with camera-derived truth.",
        scope="As the processing chain: TI AWR1843, people and cyclists.",
        datasets=("TI AWR1843 raw ADC, Gao et al. (camera truth)",),
        test="tests/test_validation_raw_adc.py::test_pedestrian_conventions_and_accuracy",
        not_covered="The per-detection error bars on real data: the per-peak value matches a point target's "
        "scatter in simulation only; on real objects it was tens to thousands of times too small, and "
        "since 17 Dec 2026 a floor is added (0.35 m, 0.8 m/s, 2.2 deg; PipelineSettings."
        "uncertainty_model), calibrated against TI camera truth on held-out recordings (RMS of "
        "error / error bar 1.00 range, 1.32 Doppler; docs/validation.md section 13), reported and not "
        "part of this claim (one floor for every object: people over-covered, cars under-covered); "
        "extended objects, where one object gives several peaks.",
    ),
    _stable_pending(
        "Angle finding (beamscan, MVDR, MUSIC, ESPRIT, ...)",
        "radarbench.angle",
        "All nine methods (Bartlett, FFT, beamscan, MVDR, MUSIC, IAA, root-MUSIC, ESPRIT, unitary ESPRIT) run on "
        "the same real detections from raw TI AWR1843 data (8-element array) agree with camera-derived angles: "
        "100 % of pedestrian frames within 8 deg with median error +1.8 to +2.9 deg, cyclist 77-78 % "
        "(chance 16 % and 2 %). ESPRIT's extra ~1 deg came from the board's uncalibrated receivers and goes "
        "away with channel calibration. Each scene holds one object: separating close objects is a separate "
        "(beta) entry.",
        scope="One object per range-Doppler cell, 8-element virtual array (TI AWR1843).",
        datasets=("TI AWR1843 raw ADC, Gao et al. (camera truth)",),
        test="tests/test_validation_raw_adc.py::test_every_angle_method_matches_the_camera",
        not_covered="Two or more objects in one cell (beta entry below); elevation; other arrays.",
    ),
    Maturity(
        "Angle: separating objects closer than a beamwidth (real-data performance)",
        "radarbench.angle.estimate_angles",
        BETA,
        "Simulation: root-MUSIC, ESPRIT, WSF, AML, CML and IAA + ML resolve two equal sources at 1.2-1.3 deg "
        "(50 % point, 20 dB, 27 snapshots), 1.2-1.4x Smith's statistical resolution limit; beamscan only from 12.9 deg "
        "(theory 12.0); RMSE within 1.38x the Cramer-Rao bound wherever resolved. Real raw TI AWR1843 recordings "
        "with several people and cyclists (camera truth): 246 pairs in 234 frames from 18 object pairs (a29ca90 "
        "set), median 5.5 deg apart (beam 14.3 deg). Both angles within 3 deg: the default (root-MUSIC, no "
        "smoothing) 0.76 (95 % CI over object pairs 0.49-0.91; chance 0.09), ESPRIT 0.78, IAA + ML 0.64, every "
        "ported method 0.01-0.76 (none better than the default). Per-object speed from the separated beams: "
        "median |error| 0.24 m/s against the labelled range rate, worse than the pair's labelled mean speed (an oracle) "
        "(0.03 m/s). Needs the channel phase calibration (uncalibrated: 0.52) and 27-cell snapshots.",
        to_prove="An untouched recording with close pairs (none of the 16 unused Gao recordings has any: checked "
        "from labels before scoring), many more independent object pairs (18 now), a per-object speed "
        "estimate better than the pair's labelled mean speed, and a truth better than the camera.",
        scope="Two objects in one range-Doppler neighbourhood, 2-14 deg apart, 8-element array (TI AWR1843).",
        datasets=("TI AWR1843 raw ADC multi-object recordings, Gao et al. (camera truth)",),
        evidence_test="tests/test_validation_angle_ports.py",
        not_covered="Counting the objects (MDL over-counts people); three or more objects; other arrays; "
        "per-object velocity (reported: worse than the labelled mean speed).",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Angle: verified ports of published methods (doatools, Acoular, pyroomacoustics)",
        "radarbench.angle_doatools / radarbench.angle_cleansc / radarbench.angle_srp",
        STABLE,
        "Bar committed 16 Dec 2026 17:32:56 CST before any comparison (tests/evidence/beamforming/bar.json). Equivalence: 0 "
        "mismatches in 406 comparisons on 12 seeded scenarios (4-10 elements, 1-3 sources, 1-100 snapshots, "
        "coherent and not) and 8,364 comparisons on all 246 real TI pair snapshots; doatools spectra, angles, "
        "smoothing, MDL/AIC, CML/AML/WSF and the three CRBs bit-identical, pyroomacoustics SRP-PHAT 2e-15 and MUSIC "
        "1e-12 relative, Acoular CLEAN-SC the same components within 1.4e-7 (Acoular's 32-bit map). One "
        "deliberate fix: doatools' row-weighted ESPRIT weights in-place views of one matrix, so the two "
        "sub-arrays end up with different row weights and shift invariance breaks (shown in a test). Theory "
        "(simulation, 8 elements, 27 snapshots): every listed estimator within 1.38x the stochastic CRB wherever "
        "it resolves 95 % of trials; WSF and AML resolve two sources at 1.30-1.35x Smith's limit; beamscan within "
        "8 % of its asymptotic limit. RadarBench's own CRB equals doatools' to 1e-9. Real data (TI AWR1843, "
        "camera): no port beats the default on held-out single objects (default 1.42 deg median error [1.15, "
        "2.20], 72 objects, chance 15.8 deg) or on the pairs, so the default is unchanged (the pre-registered "
        "rule). Final exam (7 untouched recordings, scored once): default 1.41 deg [1.18, 1.69], 64 objects; "
        "speed against the labelled range rate +0.03 m/s [-0.01, 0.07]. The real-data scores were computed again on 22 "
        "Dec 2026 with the corrected antenna order: the default is unchanged, some ports moved, and the stored numbers "
        "were replaced after that pass rule was missed (docs/validation.md section 18).",
        scope="Stable as verified ports of doatools.py (commit 9469db2), Acoular 26.08 CLEAN-SC and pyroomacoustics 0.11.0 "
        "SRP-PHAT, narrowband, uniform linear arrays; at the CRB in simulation; real-data accuracy on the "
        "TI AWR1843 reported, not claimed.",
        bar="Port correctness (spectra 1e-9 relative, angles 1e-6 deg, CRB 1e-9, Acoular CLEAN-SC 1e-6 for its "
        "32-bit map); RMSE at most 1.5x the stochastic CRB above threshold; beamscan resolution within 15 % "
        "of theory, WSF/AML within 0.5-2x Smith's limit; real data reported with the default-switch rule.",
        datasets=(
            "doatools.py, Acoular, pyroomacoustics (reference output)",
            "TI AWR1843 raw ADC, Gao et al. (camera truth)",
        ),
        evidence_test="tests/test_angle_ports.py",
        final_exam="Untouched test for the port claim = the separate check's fresh lockstep (3 new "
        "6-element ULA scenarios: close pair, mixed SNR, coherent, T=7; plus a non-uniform "
        "[0,1,4,6,9,10] layout; 0 mismatches); no untouched real pair data exists. Single-object "
        "accuracy: final exam of 7 untouched recordings, scored once after the decision.",
        reviewed="Separate check 16 Dec 2026: ports read line by line, fresh lockstep, ESPRIT bug "
        "reproduced, real-data numbers recomputed, CRB and resolution re-derived, wheel licence "
        "checked (verdict: approve, after the golden test was made cross-platform).",
        not_covered="doatools' 2-D, coarray, sparse and near-field estimators; Acoular's other beamformers and "
        "its wideband use; pyroomacoustics' wideband methods (CSSM, WAVES, TOPS, FRIDA); non-uniform "
        "arrays; doatools' row-weighted ESPRIT as written (fixed here); the glue in "
        "estimate_angles(method=...) (element ordering, grid, the root-MUSIC start of CML/AML/WSF, "
        "CLEAN-SC component picking, SRP-PHAT peak picking) is sanity-tested, not checked against the "
        "libraries; real-data performance (reported only; see the separation entry).",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Beamforming (adaptive nulling, arrays, beam squint)",
        "radarbench.beamforming",
        BETA,
        "Nulls, gains and the Reed-Mallett-Brennan rule match theory in simulation. December 2026 search for a "
        "reference: doatools.py, Acoular and pyroomacoustics have no adaptive nulling to compare with on radar "
        "data (CLEAN-SC, now ported, is source mapping, not nulling), and no public array recording with a known "
        "interferer was found.",
        to_prove="A real array recording with a known interferer or target directions, or a published reference "
        "implementation of the adaptive beamformers to compare against.",
        evidence_test="tests/test_beamforming.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Road-user classification (automatic clusters, tracks and trees)",
        "radarbench.roadusers",
        STABLE,
        "Bar committed 22 Dec 2026 before any exam recording was downloaded (tests/evidence/roadusers/bar.json; docs/validation.md section 20). "
        "RadarScenes, 28 untouched recordings, scored once, 23 of 23 rules met (15 test the classifier; 5 count objects and 3 check the input speeds). Per point, F1 averaged over five moving classes 0.774 "
        "[0.725, 0.797] (everything that moves is a car: 0.10; logistic regression: 0.45); published methods on this dataset 0.49 to 0.78, "
        "the best one above RadarBench. Objects named correctly 81 % [77, 84] of 935 (always car: 57 %), averaged over classes 71 % [63, 79] "
        "(chance 20 %). The dataset's Doppler speeds against position change: median difference 0.25 m/s [0.19, 0.33], same sign 98.7 %.",
        scope="Moving road users in five classes, seen by car-mounted 77 GHz radars with the car's own motion removed, after training on "
        "recordings from the same kind of radar.",
        bar="tests/evidence/roadusers/bar.json: macro F1 at least 0.70 on the published 22 recordings and lower interval end at least 0.62 on all 28, "
        "every class at least 0.45, better than a simple classifier, objects at least 10 points above the commonest class, at least "
        "20 objects and 50 % precision per class, speed within 0.35 m/s (median, upper end).",
        datasets=("RadarScenes 77 GHz (130 training, 28 exam recordings)",),
        final_exam="The dataset's 28 validation recordings, downloaded after the bar and the model were fixed, scored once on 22 Dec 2026.",
        reviewed="Separate check 22 Dec 2026: every headline number re-derived with separate scoring code, no leakage found; corrections to the "
        "published comparison and the wording were asked for and made.",
        not_covered="Parked or standing road users, animals, other radars, other regions, night and bad weather separately. Weak spots: 11 of 46 "
        "two-wheelers called cars, one pedestrian in five called background (slower than 0.3 m/s along the line of sight). The exam "
        "recordings come from the same drives as the training ones, so new roads may score lower. No trained model is shipped (the recordings are "
        "licensed for non-commercial use). Micro-Doppler classification is a separate, beta entry.",
        evidence_test="tests/test_roadusers.py",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "3-D point clouds from a moving radar",
        "radarbench.points3d",
        STABLE,
        "Third bar, committed 22 Dec 2026 before any of its recordings was downloaded (tests/evidence/points3d/bar3.json; docs/validation.md section 21); "
        "the first two tries were missed (sections 17 and 19), no limit was loosened since the second bar (which had replaced two height rules), three were tightened. ColoRadar, against a lidar and the TI board's "
        "own points: 124 of 124 rules on six held-out recordings and on a final exam of six others. Exam: a lidar surface at 0.75 [0.74, 0.77] of the points inside the lidar's view (board 0.71, "
        "chance 0.29); median speed error 0.050 m/s [0.046, 0.055] (board 0.067, chance 0.32); 1.13 [1.10, 1.17] times the board's surface cells, but 1.00 in frames "
        "where the board is not at its 160-point limit; "
        "Chamfer distance 0.91 [0.89, 0.93] times the board's; heights fit the speed better than mirrored ones for 0.83 of claims above and 0.77 below level (chance 0.5).",
        scope="points_3d with its default settings: static surroundings 1 to 12 m away, indoors and outdoors, a 77 GHz TI AWR1843 (3 x 4 antennas) on one rig, carried at "
        "walking pace, in the dataset's six places.",
        bar="tests/evidence/points3d/bar3.json (with the kept rules of bars 1 and 2): 124 rules, among them at least 0.90 of the TI board's surface cells in every "
        "recording, no higher share of unsupported points, Chamfer distance and F-score no worse, median range error within 0.15 m near a surface, speed within 0.10 m/s.",
        datasets=("ColoRadar single-chip AWR1843 (10 tuning, 6 held-out, 6 exam recordings)",),
        final_exam="Six ColoRadar recordings chosen by name before any was opened, downloaded after held-out had passed, scored once on 22 Dec 2026.",
        reviewed="Separate check 22 Dec 2026: the exam numbers re-derived on all six recordings with separate scoring code, order of events and frozen algorithm confirmed; "
        "corrections to the wording were asked for and made.",
        not_covered="Moving objects, other radars, other buildings (the new recordings are other runs in the same places), ranges beyond 12 m, faster motion, the absolute zero of "
        "azimuth and elevation. One point in four has no lidar surface there (in corridors four in ten).",
        evidence_test="tests/test_validation_point_cloud_coloradar.py",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Point clouds of moving objects from raw data",
        "radarbench.pointcloud / radarbench.ti_style",
        BETA,
        "Bar committed 21 Dec 2026 before any comparison (tests/evidence/point_cloud/bar.json; docs/validation.md section 15). "
        "Step by step beside OpenRadar, a third-party re-creation of TI's documented mmWave chain (its defects "
        "repaired and listed): antenna order, range, Doppler and angle FFTs, TDM correction and x, y, z agree within "
        "1e-6 or better, and match exact truth in simulation. The detected points do not agree on real data: "
        "17 % of RadarBench's points and 86 % of the TI-style ones have a partner (bar 90 %), because the detectors "
        "and clutter removal differ. Against the camera on held-out TI AWR1843 recordings (29 objects): range "
        "0.20 m, azimuth 1.5 deg, radial velocity 0.29 m/s (medians), no worse than the TI-style chain "
        "(0.22 m, 1.5 deg, 0.31 m/s). The accuracy limits (0.5 m, 3 deg, 0.5 m/s, upper interval end) pass pooled; people "
        "and cyclists together also pass; cars alone do not: 0.49 m [0.43, 0.58], 3.7 deg [3.1, 4.4] (chance 3.4), "
        "0.61 m/s [0.52, 0.73]. Those recordings have no height. "
        "3-D points of static surroundings (points3d) are a separate, stable entry; there ti_style_points with the board's settings gives back 89 to 92 % of the TI board's own "
        "points on ColoRadar recordings not used for tuning.",
        to_prove="A new bar on recordings not used before, with cars in it, whose accuracy is judged against the truth and not by agreement with another chain's points; "
        "the absolute zero of azimuth (a corner reflector at a measured place). A separate check.",
        scope="Range, azimuth and radial velocity of single moving people and cyclists, 77 GHz TDM-MIMO FMCW, two "
        "transmitters and a horizontal line of virtual antennas. Cars, trucks and buses are reported, not claimed.",
        bar="tests/evidence/point_cloud/bar.json: (a) every deterministic step within its tolerance (met); (b) 95 % of points "
        "partnered in simulation (met) and 90 % on real data (not met); (c) accuracy against the camera: no worse than "
        "the TI-style chain (met), and within 0.5 m, 3 deg and 0.5 m/s (passes pooled; people and cyclists together also "
        "pass; cars alone do not; the bar did not specify pooled or per class).",
        datasets=("Gao et al. TI AWR1843 raw ADC (20 recordings, all used before)", "OpenRadar commit 65bcd62"),
        not_covered="Cars, trucks and buses, which miss the accuracy limits. Other radars. The absolute zero of azimuth. Range "
        "bin 0: on the TI recordings the default chain reports about 5 points per frame at 0 m that cannot be "
        "targets, and 1.7 to 3.5 in the last range bin, most likely the same receiver noise. min_range = half a range "
        "bin drops only the first kind; the opt-in chirp_offset='mean' removes the cause but can leave ghosts of "
        "ordinary echoes in the last bin (docs/validation.md section 16). False "
        "points on real scenes (only an upper bound: unlabelled objects count). Per-point error bars: a "
        "point cloud's points are the chain's detections and carry their error bars, calibrated only for the "
        "single-object TI samples of docs/validation.md section 13.",
        evidence_test="tests/test_point_cloud_chain.py",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Multi-target tracker (RadarBench's own: EKF, IMM, adaptive, JPDA)",
        "radarbench.tracking",
        BETA,
        "Bar for stable (set 16 December 2026, before the results): parity with Stone Soup GNN on identical "
        "detections. Not met. Held out, the default tracker passes on TI AWR1843 but fails coverage on CARRADA "
        "(pedestrians 0.66 vs Stone Soup 0.89, cyclists 0.86 vs 0.94, cars 0.91 vs 0.93) and on all six "
        "RadarScenes classes (cars 0.68 vs 0.75, pedestrians 0.61 vs 0.80). A candidate frozen beforehand "
        "(carrada.PARITY_TRACKING: 3-of-5, confirmed_first, report_misses=1) passes 19 of 20 RadarScenes tests "
        "but fails pedestrian coverage there (0.73 vs 0.80) and on CARRADA (0.78 vs 0.89), and tracks per object "
        "on two TI recordings. RadarBench has fewer false tracks (CARRADA 0.12 vs 0.28 per frame, RadarScenes "
        "0.62 vs 0.94 per scan), fewer tracks per object and a lower GOSPA than Stone Soup everywhere. Neither "
        "meets the absolute bars (coverage 0.90, 0.1 false tracks). Velocity against the camera (TI, independent "
        "truth): pedestrian -0.02 m/s [-0.13, 0.09], cyclist +0.05 m/s [-0.13, 0.23]. Grouping on the ground "
        '(cluster_detections space="xy", opt-in) lifts the TI car from 0.30 to 0.67 coverage and lowers '
        "duplicates, false tracks and GOSPA on RadarScenes. Round 3 found, on 12 tuning sequences, that the "
        "people gap is a confirmation-timing effect (tracks on people not yet confirmed), not missing detections; "
        "a candidate confirming at 4 hits at any time (carrada.ANYWINDOW_TRACKING) raised people coverage on an "
        "untouched CARRADA exam set (pedestrians 0.73 to 0.81, cyclists 0.87 to 0.89 = Stone Soup) but still "
        "fails parity (pedestrians vs Stone Soup 0.88; RadarScenes pedestrians 0.67 vs 0.80). The RadarScenes "
        "final exam has not run (download blocked). Divergence guard (17 Dec 2026, docs/validation.md section 13): "
        "fed ungated single-object detections with the old per-peak error bars, the default filter's held-out "
        "median position error fell from 15.3 m to 1.19 m (FilterPy EKF 1.91 m; exam 35.9 m to 1.80 m, EKF 3.79 m); "
        "with the new error bars it ties the plain EKF (0.385 m, raw detections 0.414 m); fixed noise and "
        "simulation unchanged. Inside the tracker (gate on, TI held-out, 7 recordings), the old error bars did make "
        "the gate drop people's detections: with the new ones coverage rises or stays (e.g. cm1s000 0.56 to 0.65, "
        "pbms004 0.94 to 0.96), but confirmed tracks more than 2 m from every labelled object about double "
        "(1.3-3.2 to 2.8-6.6 per frame). The TI comparisons with Stone Soup above used the old error bars, which "
        "choked Stone Soup's gate: with the new ones it covers the TI cyclist 0.98 (was 0.34), RadarBench 0.91. "
        "Confirmation re-tune (21 Dec 2026, docs/validation.md section 14; bar committed before any result, candidate "
        "frozen before held-out): on tuning, most short-lived off-object tracks sat at 0 m (3.2-3.8 detections per "
        "frame there; on held-out 24 % of the moving and 34 % of the static ones). The cause is a near-zero-frequency "
        "level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type) receiver noise would. "
        "A constant offset is ruled out. Leakage is not supported as the main cause, but not excluded without a "
        "transmitter-off recording. Also, most duplicates looked like limbs' echoes (0.6 m away, "
        "19 dB weaker, 1.9 m/s different Doppler). Opt-in Wald test on the "
        "track score (confirm_score=13.7, delete_score=-2.3) plus a weak-part rule (part_range=1.0): TI held-out "
        "duplicates per object 0.333 to 0.191 (-43 %), off-object moving short-lived tracks 1.50 to 1.05 per frame "
        "(-30 %; the bar asked for -40 %: failed, so they stay opt-in), any-track coverage 0.805 to 0.802, "
        "radial velocity |error| 0.325 to 0.303 m/s and 2-D 0.612 to 0.604 m/s; exam -30 % / -41 % (-39 % with the "
        "corrected antenna order, a miss). "
        "The weak-part rule removes real people beside a stronger echo, which that coverage cannot see: objects with a "
        "labelled neighbour under 1 m away had their own track in 434 of 516 object-frames on tuning, 283 with the rule "
        "(433 with the score test alone; some lost tracks may have been limbs).",
        to_prove="Parity with Stone Soup GNN on coverage for pedestrians and cyclists (CARRADA, RadarScenes) "
        "without losing RadarBench's lead on false tracks, which needs a new tuning set with pedestrians "
        "near other movers; one track per bus or truck; objects crossing at near-zero radial speed; the "
        "untouched final-exam recordings (blocked download); a separate check. Open item (ROADMAP): "
        "fewer short-lived moving tracks away from labelled objects under the realistic error bars of 17 Dec "
        "2026: the opt-in score confirmation and weak-part rule (section 14) reached -30 % held-out against "
        "a -40 % bar; another round should judge the two rules separately, with one-to-one coverage and a "
        "close-pairs guard, on fresh labelled recordings, after the near-zero-range points are removed in the "
        "processing chain.",
        scope="The optional low-false-track tracker (make_tracker('radarbench') or radarbench.Tracker; the default "
        "is the GNN port, radarbench.tracking_gnn): range-Doppler(-angle) tracking of people, cyclists and "
        "cars from a fixed or car-mounted 77 GHz radar.",
        datasets=("CARRADA 77 GHz", "TI AWR1843 raw ADC, Gao et al. (camera truth)", "RadarScenes 77 GHz"),
        bar="Parity with Stone Soup GNN (set 16 December 2026, before the parity results; replaces the "
        "absolute coverage and false-track limits for tracking only, every other box still applies). On "
        "every held-out dataset (CARRADA held-out, TI AWR1843, RadarScenes sequences 10 and 100) and on "
        "the RadarScenes final exam, the default tracker (the settings frozen in "
        "tests/evidence/tracking/settings.json) against Stone Soup GNN on identical detections: "
        "coverage per class at least Stone Soup's minus 0.02; false tracks per frame/scan at most 1.10 x "
        "Stone Soup's; tracks per object at most Stone Soup's + 0.05; GOSPA at most 1.05 x Stone Soup's; "
        "velocity bias against the truth no worse than Stone Soup's by more than 0.05 m/s; coverage well "
        "above chance. Point values with 95 % cluster-bootstrap intervals. The absolute bars (coverage "
        "at least 0.90 where the detector saw the object, at most 0.1 false tracks per frame) stay "
        "reported and are not met; a stable status would say so in its scope.",
        evidence_test="tests/test_validation_tracking_parity.py",
        not_covered="Crossing objects hidden by the static-scene notch; large vehicles; crowded scenes. Its "
        "single-target filter steps are the next entry; there (docs/validation.md section 12) its "
        "default iterated, second-order update ran away when fed ungated single-object detections "
        "with the pipeline's old per-detection noise (far too optimistic for people); the guard of "
        "17 Dec 2026 stops that (section 13). Its off-object tracks under the new, realistic error bars "
        "(about twice as many on TI) were re-tuned against a bar on 21 Dec 2026 (section 14): the "
        "candidate rules missed the bar and are opt-in (confirm_score, delete_score, part_range), so the "
        "defaults still confirm by M-of-N alone; their score's scale rests on default pd and "
        "clutter_density, not fitted to any radar, its alpha and beta are design inputs, not measured error "
        "rates, and part_range can remove a real object beside a stronger one. The tracking records "
        "above (sections 10-11) use the old error bars and no guard (tracking_scores pins "
        "uncertainty_model='crb' and RECORD_TRACKER) so that they reproduce; the guard alone moves them "
        "by at most 0.02 in coverage (section 13).",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Single-target filters: verified port of FilterPy (Kalman, EKF, UKF, IMM, alpha-beta)",
        "radarbench.filters_filterpy",
        STABLE,
        "Bar committed 16 Dec 2026 19:15:50 CST before any comparison (tests/evidence/filters_filterpy/bar.json); real-data "
        "part amended 19:29:48 CST after the development results, before any held-out scoring (a fixed-noise "
        "comparison B added; a switch needs A and B; the development tie under B was on disk when it was written; confirmed by the owner on 16 Dec 2026, after the separate check). Equivalence with live FilterPy 2.0.0: 0 mismatches in 4,400 "
        "outputs (60,000 filter steps: Kalman, EKF, UKF, 2- and 3-model IMM, g-h, g-h-k, Q and gain helpers, "
        "log-likelihood, NEES); the linear Kalman and g-h filters bit-identical, the rest within 2e-11; on the real TI "
        "measurement sequences (28,098 steps) within 2.6e-10 with fixed noise, and within FilterPy's own one-ulp "
        "sensitivity with the per-detection noise. RadarBench's own filters equal FilterPy where the maths is the "
        "same (Tracker plain EKF 7e-15, IMM 3.6e-10, AlphaBetaFilter, _cv_q = Q_continuous_white_noise with "
        "spectral density sigma_a^2 dt, nees), with the intentional differences listed (second-order and iterated "
        "update, IMM prior weighting, missed frames, likelihood underflow). Theory: Kalata's alpha-beta gains "
        "within 4e-14; Kalman filter consistent (NEES 94 %, NIS 98 % of steps inside the 95 % bounds, 100 runs) "
        "and an overconfident one caught; a textbook IMM equals the port to 1e-12; IMM switching time met "
        "(1.1-1.2 s), switching levels not met (0.59 in the turn, 0.65-0.66 straight; bar 0.7; the same for the "
        "port and RadarBench). Real data (TI AWR1843, camera, 29 held-out objects, fixed noise): every filter "
        "0.38 m position, 0.27 m/s radial and 0.60 m/s 2-D velocity error (chance 8.2 m, 2.7 m/s, 3.1 m/s; raw "
        "detections 0.41 m, 0.28 m/s), intervals overlapping; default unchanged, meaning no evidence for a switch (B has little power to rank near-linear filters limited by a 0.38 m camera truth). Final exam (27 objects, once): "
        "0.45 m, 0.33 m/s, 0.69 m/s, bias +0.09 m/s.",
        scope="Stable as a verified port of FilterPy 2.0.0 (KalmanFilter, ExtendedKalmanFilter, "
        "UnscentedKalmanFilter with Merwe sigma points, IMMEstimator, GHFilter, GHKFilter, the Q and gain "
        "helpers, logpdf, NEES): it gives FilterPy's numbers on simulated and fixed-noise real sequences "
        "(<=1e-9 same machine). Under ill-conditioned noise (per-detection pipeline stds) it agrees with "
        "FilterPy only to within FilterPy's own one-ulp sensitivity. Kalata gains and Kalman NEES/NIS "
        "consistency verified in simulation. RadarBench's own plain EKF, IMM, alpha-beta, _cv_q and nees "
        "equal FilterPy where the maths is the same, with the intentional differences listed. Not covered: "
        "IMM mode-probability levels (the 'imm' preset's models cannot be told apart at sigma_a=2; bar 0.7 "
        "not met); real-data ranking of filters. On TI AWR1843 single objects, accuracy is reported, not "
        "claimed. The default-filter decision rests on bar amendment 1 (fixed-noise comparison B added "
        "after development results, before held-out scoring; confirmed by the owner on 16 Dec 2026, after the separate check) and means 'no "
        "evidence for a switch'.",
        bar="Port equivalence with live FilterPy 2.0.0 (states, covariances, log-likelihoods, IMM probabilities "
        "1e-9; g-h 1e-12; Q 1e-15; every step); theory: Kalata's gains 1e-9, Kalman NEES/NIS inside 95 % "
        "bounds for at least 90 % of steps, IMM switching (above 0.5 within 2 s, at least 0.7 in the turn "
        "and on the straight legs); real data reported with the default-switch rule (both comparisons).",
        datasets=("FilterPy 2.0.0 (reference output)", "TI AWR1843 raw ADC, Gao et al. (camera truth)"),
        evidence_test="tests/test_filters_filterpy.py",
        final_exam="Untouched test for the port claim = the separate check's fresh lockstep(918273) and "
        "lockstep(31337, 300) (0/88 mismatches each) plus its own CA6 fading-memory KF with misses, "
        "off-origin bearing/range UKF with wrapping, and a 2-model manoeuvring IMM (39 quantities, 0 "
        "over tolerance), and a textbook IMM from Bar-Shalom 11.6.6 (1e-12). Real data: 7 untouched TI "
        "recordings (27 objects), scored once after the decision.",
        reviewed="Separate check 16 Dec 2026: port read line by line against FilterPy 2.0.0; fresh "
        "locksteps; licence and wheel checked; defaults bit-identical over 4,340 track outputs; "
        "real-data medians recomputed (verdict: approve).",
        not_covered="FilterPy's other filters (information, square-root, ensemble, cubature, fading-memory "
        "options beyond alpha, smoothers, H-infinity); EKF.predict_update; FilterPy versions other "
        "than 2.0.0; real-data accuracy (reported, not claimed); association (the trackers' job); "
        "alpha-beta-gamma, constant-turn and constant-acceleration models on real data; IMM mode-probability levels "
        "(bar 0.7 not met: 0.59 in a turn, 0.65-0.66 straight); real-data ranking of filters; logpdf "
        "on near-singular covariances has a thin margin (the separate check saw 7.1e-10 against the 1e-9 "
        "bar).",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Stone Soup tracking backend (optional cross-check)",
        "radarbench.tracking_stonesoup",
        BETA,
        "In simulation, two moving targets among clutter each get one track (GNN and JPDA, with and without "
        "angle): range within 0.5 m, radial velocity within 0.3 m/s and angle within 2 deg of the truth; "
        "clutter alone confirms no track; ids do not depend on set order. RadarBench's GOSPA matches Stone "
        "Soup's own GOSPAMetric (tested here). (Its use as a real-data cross-check is reported under tracking.)",
        to_prove="Only a cross-check, not a replacement for radarbench.tracking: it would need its own real-data "
        "bar and evidence (it was not finished on RadarScenes, too slow here).",
        evidence_test="tests/test_tracking_stonesoup.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "GNN tracker (port of Stone Soup's GNN; the default tracker)",
        "radarbench.tracking_gnn",
        STABLE,
        "The default tracker since 16 December 2026 (bench, Studio, make_tracker), with the defaults verified "
        "below. Equivalence bar (set 16 December 2026 and committed before any comparison, "
        "tests/evidence/gnn_port/equivalence_bar.json): with identical detections, the same tracks, assignments, "
        "states (1e-6 m, m/s) and covariances (1e-6 relative) as real Stone Soup 1.9.1 every frame. Met with "
        "no mismatch at all, to the last bit: 21 CARRADA sequences (tuning, held-out, round-3 tuning and exam; "
        "8,304 frames), 3 TI AWR1843 recordings with two groupings (5,386 frames) and RadarScenes sequences 1, "
        "10 and 100 as in the parity runs (42,002 scans); 964,546 track states compared in all; every score "
        "therefore equals Stone Soup's exactly (the TI part was compared with the old, mirrored antenna order; docs/validation.md "
        "section 18). Real-data "
        "results (nothing tuned; Stone Soup comparison settings): CARRADA held-out coverage pedestrians 0.887 "
        "[0.880, 0.901], cyclists 0.935 [0.828, 1.000], cars 0.930 [0.901, 0.958] (chance 0.02-0.19), "
        "0.288 [0.184, 0.422] false tracks per frame, 1.57 tracks per car; round-3 exam 0.877 / 0.894 / 0.944, "
        "0.333 false tracks per frame; RadarScenes 10 and 100 cars 0.752, pedestrians 0.801, 0.938 false tracks per "
        "scan. TI pedestrian velocity against the camera -0.05 m/s [-0.14, 0.07] with ground-plane grouping "
        "(-0.03 [-0.14, 0.16] with the default grouping). "
        "Misses the absolute bars: false tracks about 3x the 0.1 limit on CARRADA, about 9x per scan on RadarScenes "
        "(0.94); coverage below 0.90 for people "
        "on CARRADA and on TI without ground-plane grouping. 18-37x faster than Stone Soup.",
        scope="Verified port of Stone Soup 1.9.1's GNN; real-data performance reported, absolute bars not all met "
        "(see numbers). The default tracker. Covers the configuration StoneSoupTracker(association='gnn', filter='ekf') "
        "builds: constant-velocity EKF with bearing, range and range rate (or range and range rate), "
        "Mahalanobis gating, GNNWith2DAssignment, MultiMeasurementInitiator, UpdateTimeStepsDeleter.",
        datasets=(
            "CARRADA 77 GHz",
            "TI AWR1843 raw ADC, Gao et al. (camera truth)",
            "RadarScenes 77 GHz",
            "Stone Soup 1.9.1 (reference output)",
        ),
        bar="Equivalence with Stone Soup 1.9.1 on identical detections (tests/evidence/gnn_port/equivalence_bar.json, set "
        "before any comparison): identical track count and assignments every frame, states within 1e-6 m "
        "and m/s, covariances within 1e-6 relative, on every CARRADA, TI and RadarScenes sequence of the "
        "parity runs; scores then equal to Stone Soup's. Real-data performance reported against the "
        "absolute tracking bars (coverage at least 0.90, at most 0.1 false tracks per frame), which are "
        "not all met.",
        evidence_test="tests/test_validation_tracking_gnn.py",
        final_exam="The untouched test for the port claim was the separate check's fresh synthetic lockstep "
        "(crossing targets, +-180 deg wrap, clutter, forced misses, an empty frame, mixed noise; 10 runs, "
        "bit-exact), plus the bar committed before any comparison. Real-data performance is not "
        "stable-claimed; the RadarScenes final exam is still blocked.",
        reviewed="Separate check 16 Dec 2026: re-ran equivalence on 2 CARRADA sequences and 1 TI recording, "
        "plus the synthetic lockstep; licence and sdist/wheel checked.",
        not_covered="Real-data tracking performance (reported, not claimed stable; the absolute bars are not met); "
        "JPDA, the unscented filter and other Stone Soup components; Stone Soup versions other than "
        "1.9.1; exact ties in the assignment (Stone Soup breaks them by the memory order of a "
        "Python set; none occurred in the data). Merging and sidelobe blanking are RadarBench "
        "tracker features, not part of this tracker. Its TI AWR1843 numbers above were measured with "
        "the chain's per-peak error bars of December 2026 (tracking_scores.ti_scores pins "
        "uncertainty_model='crb' to reproduce them); with today's default chain the GNN's TI picture "
        "is different (docs/validation.md section 13: held-out coverage 0.07-0.82 to 0.80-1.00, "
        "tracks more than 2 m from every labelled object 3.6-6.9 to 9.8-15.4 per frame), reported "
        "and not part of the separate check; section 14 found that on the TI tuning recordings half of its static and two "
        "thirds of its moving persistent off-object tracks sit within 1 m of the radar (near-zero-range "
        "points, not scenery). The opt-in confirm_score, delete_score and part_range options (21 Dec 2026, section "
        "14) are a RadarBench layer, not part of the port (part_range can remove a real object beside a stronger "
        "one): off by default, and with them off the port "
        "is unchanged (golden and Stone Soup lockstep tests pass unchanged).",
        evidence_type=REAL_DATA,
    ),
    _stable_pending(
        "Channel calibration",
        "radarbench.calibration",
        "Recovers known gain and phase errors in simulation. On real raw TI AWR1843 data a phase calibration "
        "fitted on one recording (a walking person, camera angle as reference) and applied unchanged to another "
        "(a cyclist) brings ESPRIT into line with the other eight angle methods (median gap to Bartlett 0.73 deg "
        "to 0.10 deg). Blind calibration (estimate_calibration_toeplitz, Paulraj & Kailath 1985; no camera, no "
        "known angle) fitted on the same recording finds the same receiver zigzag (every channel within 5.2 deg of the camera fit) "
        "and gives the same two-object separation (0.79 vs 0.76, intervals overlapping).",
        scope="Receiver phase calibration of a TI AWR1843 board from a recording with camera angles.",
        datasets=("TI AWR1843 raw ADC, Gao et al. (camera truth)",),
        test="tests/test_validation_raw_adc.py::test_calibration_fitted_on_one_recording_fixes_esprit_on_another",
        not_covered="Gain calibration on real data; other boards; drift over temperature or time. The blind "
        "Toeplitz method (estimate_calibration_toeplitz) is beta: reported, not covered by this "
        "claim.",
    ),
    Maturity(
        "Clutter models (ground, sea, rain)",
        "radarbench.clutter",
        BETA,
        "Strength and statistics match published models; realism against real clutter not checked.",
        to_prove="Compare simulated clutter statistics with a real clutter recording.",
        evidence_test="tests/test_clutter.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Multipath (two-ray)",
        "radarbench.multipath",
        BETA,
        "Fade pattern matches the textbook two-ray model.",
        to_prove="A real low-elevation target over water or ground showing the predicted fades.",
        evidence_test="tests/test_multipath.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "3-D shapes (echoes from meshes)",
        "radarbench.shapes3d / shapes3d_vehicles",
        BETA,
        "Matches published measurements of a real corner reflector (0.4 dB), ball, dihedral and plate, and the average echo of "
        "a real crossover car (1.3 dB), with pass marks written first. Missed: fading over a road beyond 80 m, and edge "
        "echoes with the electric field across the edge.",
        to_prove="Compare raw recordings of a real car or drone of known shape with their simulated echo.",
        not_covered="Waves going from edge to edge, rough surfaces, parts under about 3 wavelengths.",
        evidence_test="tests/test_shapes3d.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Antenna patterns, phase noise and Doppler-division MIMO in the simulator",
        "radarbench.antenna / phasenoise / waveforms.DDMMIMO",
        BETA,
        "Two-way gains, the phase-noise level with its range correlation, and DDM angles match their formulas.",
        to_prove="Compare with recordings from a radar whose pattern and phase noise were measured.",
        evidence_test="tests/test_radar_effects.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Interference from other radars, and its removal",
        "radarbench.interference",
        BETA,
        "Burst timing and ghost positions match theory; removal measured in simulation.",
        to_prove="A real recording with a second radar nearby.",
        evidence_test="tests/test_interference.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Moving radars (platform motion and geometry)",
        "radarbench.platform",
        STABLE,
        "Second bar, committed 22 Dec 2026 before its held-out and exam recordings were scored (tests/evidence/moving_radar/bar2.json; docs/validation.md section 22); the first was missed by one of 25 "
        "rules, whose fixed limit was replaced by one that grows with speed. Final exam, 26 of 26 rules: the apparent speed of stationary things, predicted from the logged motion, within "
        "0.051 m/s [0.039, 0.065] on a car (median; the dataset's own compensation 0.056, chance 2.6; 6 recordings, 3 more were parked; the first bar's fixed limit would have been missed, 0.065 against 0.060) and 0.053 [0.043, 0.070] on a hand-carried rig in 3-D (chance 0.37; 6 recordings). "
        "Without the mounting offset the car's error in turns is 11 times as large.",
        scope="Positions, directions and radial speeds of stationary things for a radar with logged motion: a car in traffic (2-D) and a radar carried at walking pace (3-D).",
        bar="tests/evidence/moving_radar/bar2.json: car, median error at most 0.03 m/s + speed x 0.3 deg (upper interval end) and no worse than the dataset's own compensation; rig at most 0.08 m/s; "
        "the mounting offset must matter; positions within 1 cm (car, median) and directions within 1.5 deg (rig, 99 %) of separate code.",
        datasets=(
            "RadarScenes 77 GHz (3 tuning, 6 + 6 held-out, 9 exam recordings)",
            "ColoRadar AWR1843 (4 tuning, 5 held-out, 6 exam recordings)",
        ),
        final_exam="Nine RadarScenes and six ColoRadar recordings chosen by number beforehand, scored once on 22 Dec 2026.",
        reviewed="Separate check 22 Dec 2026: six car and six rig exam recordings re-derived with separate code, order of events confirmed; corrections to code and wording were asked for and made.",
        not_covered="Aircraft and ships, a car's pitch and roll, moving targets seen from a moving radar, occlusion. Logs that jitter need smooth_s (a warning says so).",
        evidence_test="tests/test_moving_radar.py",
        evidence_type=REAL_DATA,
    ),
    Maturity(
        "Scanning radars (rotating or stepped beams)",
        "radarbench.scanning",
        BETA,
        "Beam pattern, hits per scan, beam-shape loss and azimuth from beam splitting match theory in simulation.",
        to_prove="A recording from a rotating radar with targets at known places.",
        evidence_test="tests/test_scanning.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Synthetic target injection",
        "radarbench.inject",
        BETA,
        "Injected targets come out at the injected range and velocity in simulation.",
        to_prove="Inject into a real recording and compare with a real target of the same kind.",
        evidence_test="tests/test_inject.py",
        evidence_type=SIMULATION,
    ),
    _stable_pending(
        "TDM-MIMO FMCW waveform model",
        "radarbench.waveforms.TDMMIMO",
        "Real raw data from a TI AWR1843 (2 transmitters x 4 receivers): angles within 1-3.5 deg and Doppler "
        "within 0.04 m/s of camera-derived truth, including the transmitters' time-division phase correction.",
        scope="2-transmitter TDM-MIMO on a TI AWR1843.",
        datasets=("TI AWR1843 raw ADC, Gao et al. (camera truth)",),
        test="tests/test_validation_raw_adc.py::test_pedestrian_conventions_and_accuracy",
        not_covered="Three or more transmitters on real data; Doppler-division or code-division MIMO.",
    ),
    Maturity(
        "Pulsed, stepped-frequency and PMCW waveforms",
        "radarbench.waveforms",
        BETA,
        "Checked against theory and the simulator; no real recording from these radar types yet.",
        to_prove="A real recording from each radar type with a known target.",
        evidence_test="tests/test_waveforms_v2.py",
        evidence_type=SIMULATION,
    ),
    # ------------------------------------------------------------------ alpha: runs, numbers not yet trusted
    Maturity(
        "Raw-file readers (flat binary, TI DCA1000 files, AERIS-10)",
        "radarbench.datasets / radarbench.aeris10",
        BETA,
        "Marks written first: 100 flat files in every sample type and order gave range, velocity (with its sign) and angle "
        "within half a cell and 2 degrees; 30 AERIS-10 captures built from the published design, range and velocity within one "
        "cell. TI files also on real recordings (see ti-dca1000).",
        to_prove="A real recording from an AERIS-10, and flat files from several real radars, with known targets.",
        evidence_test="tests/test_readers_raw_files.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Live DCA1000 capture",
        "radarbench.live",
        ALPHA,
        "Tested on network packets built byte for byte from TI's documents; never on a real capture board.",
        to_prove="Capture from a real DCA1000 board and find a known target at the right range and velocity.",
        evidence_test="tests/test_toolbox.py",
    ),
    Maturity(
        "RadarSimPy bridge",
        "radarbench.devices.radarsimpy",
        ALPHA,
        "Tested on arrays built in RadarSimPy's documented layout; RadarSimPy itself is never imported.",
        to_prove="Run check_convention() with a real RadarSimPy install, and compare a target's range and "
        "velocity with RadarBench's own simulator.",
        evidence_test="tests/test_radarsimpy_adapter.py",
    ),
    Maturity(
        "GPU speed-up (CuPy engine)",
        "radarbench.accel._cupy",
        ALPHA,
        "Written to match the NumPy reference; never run on a real NVIDIA GPU in CI.",
        to_prove="Run the backend tests on a machine with an NVIDIA GPU and CuPy installed.",
        evidence_test="tests/test_accel.py",
    ),
    Maturity(
        "RadarBench Studio (desktop app)",
        "radarbench.studio",
        BETA,
        "On all 15 built-in scenes, the points, the range-Doppler map, its axes and the score table in the window equal the "
        "library's own answer to the last digit shown. Runs and lays out correctly on Windows, Mac and Linux at screen sizes "
        "from 1024 px to 4K (automated tests).",
        to_prove="Use by real people on their own computers and recordings. The SAR and tracking views have not been compared "
        "number by number.",
        evidence_test="tests/test_studio_numbers.py",
        evidence_type=SIMULATION,
    ),
    Maturity(
        "Seeing a recording with one command (radarbench view), and settings for real recordings",
        "radarbench.view",
        BETA,
        "Distance and speed of simulated objects come out right, for every kind of file (tests). On ten public recordings of a "
        "TI IWR6843 with one person walking or running, points closer than 0.5 m went from 17.2 to 0.0 per frame.",
        to_prove="Pass marks written first, on new recordings from several radars, with the true number of people known. Indoors "
        "one person still shows up as 2 to 3 objects, by way of the walls (7 before likely wall echoes were marked).",
        evidence_test="tests/test_view.py",
        evidence_type=SIMULATION,
    ),
]

ENTRIES: tuple[Maturity, ...] = tuple(_ENTRIES)

#: The only parts allowed to be "stable, re-audit pending": those already called stable when the ladder
#: was introduced (December 2026). Frozen: a new part reaches stable only with every box ticked.
#: One exception: "CFAR detectors" (16 Dec 2026, owner's decision after the separate check
#: recommended it), whose box 1 is open because the bar was changed after the exams. Do not add others.
PENDING_REAUDIT_ALLOWED = frozenset(
    {
        "FMCW waveform model",
        "CW Doppler waveform model",
        "Signal processing (windows, FFTs, static-clutter removal)",
        "Vital signs (breathing, heart rate)",
        "MIT coffee-can radar (WAV reader and processing)",
        "SAR imaging (rail SAR)",
        "Real-data validation",
        "Detection theory (Swerling, ROC, required SNR)",
        "Radar equation and link budget",
        "Ambiguity function and staggered-PRF unwrapping",
        "Pulse-compression codes",
        "Truth matching and scores",
        "Simulator (point targets)",
        "Plugin registry, plotting, RadarBench's own file format",
        "This alpha / beta / stable registry",
        "Speed-ups: NumPy reference and Numba engine",
        "Processing chain (raw frame to detections)",
        "Peak grouping and sub-bin interpolation",
        "Angle finding (beamscan, MVDR, MUSIC, ESPRIT, ...)",
        "Channel calibration",
        "TDM-MIMO FMCW waveform model",
        "Device reader: coffeecan-ranging",
        "Device reader: coffeecan-doppler",
        "CFAR detectors",  # the single post-ladder exception (see the comment above)
    }
)

#: Docs pages whose main subject is a beta part: each carries a "Beta" banner (checked by the tests).
BETA_PAGES = {
    "beamforming.md": "radarbench.beamforming",
    "clutter.md": "radarbench.clutter",
    "multipath.md": "radarbench.multipath",
    "shapes3d.md": "radarbench.shapes3d",
    "interference.md": "radarbench.interference",
    "scanning.md": "radarbench.scanning",
    "injection.md": "radarbench.inject",
    "tracking.md": "radarbench.tracking",
    "tutorials/03_angle_point_clouds.md": "radarbench.pointcloud",
    "tutorials/04_tracking.md": "radarbench.tracking",
    "tutorials/10_injection.md": "radarbench.inject",
    "tutorials/11_clutter_multipath.md": "radarbench.clutter",
    "tutorials/12_beamforming.md": "radarbench.beamforming",
    "ml.md": "radarbench.ml",
    "studio.md": "radarbench.studio",
    "tutorials/08_studio_plugin.md": "radarbench.studio",
    "tutorials/05_micro_doppler.md": "radarbench.microdoppler",
}

#: Docs pages whose main subject is an alpha part: each carries an "Alpha" banner (checked by the tests).
ALPHA_PAGES = {
    "radarsimpy.md": "radarbench.devices.radarsimpy",
    "devices.md": "radarbench.devices",
    "tutorials/07_real_recordings.md": "radarbench.devices",
}

BANNER_START = '!!! warning "Beta"'
ALPHA_BANNER_START = '!!! danger "Alpha"'


def _entry_for(where: str) -> Maturity:
    for x in ENTRIES:
        if where in [
            w.strip() if w.strip().startswith("radarbench") else "radarbench." + w.strip() for w in x.where.split("/")
        ]:
            return x
    raise KeyError(where)


def banner(where: str, prefix: str = "") -> str:
    """The Markdown "Beta" or "Alpha" banner for a docs page about ``where`` (``prefix`` = path back to
    docs/)."""
    link = f"See [what's proven, and what's not yet]({prefix}maturity.md)."
    if where == "radarbench.devices":
        devs = device_entries()
        n = sum(e.status == ALPHA for e in devs)
        text = (
            f"{n} of {len(devs)} device readers have not yet read a real file from their radar (so "
            "far the MIT coffee-can readers, the TI DCA1000, MATLAB, CARRADA and RadarScenes readers have), so don't trust their numbers yet. Check range *and* "
            "velocity, including its sign, on a known target before relying on one."
        )
        return f"{ALPHA_BANNER_START}\n    {text} {link}\n"
    e = _entry_for(where)
    if e.status == ALPHA:
        text = f"This runs, but don't trust its numbers yet. Checked so far: {e.evidence} Next: {e.to_prove}"
        return f"{ALPHA_BANNER_START}\n    {text} {link}\n"
    text = f"Checked so far: {e.evidence} Not yet proven: {e.to_prove}"
    return f"{BANNER_START}\n    {text} {link}\n"


#: Readers that met the marks for beta (tests/evidence/readers/bar.json): evidence, what is missing, scope, test, real data.
_BETA_READERS = {
    "ti-dca1000": (
        "Real IWR6843 + DCA1000 recordings, marks written first: one seated person within 0.15 m of the stated distance in "
        "seven recordings; "
        "five people never looked at before walking and running toward the radar: Doppler agrees with the change in range to "
        "0.09 m/s (median), direction right in 95.7 % of 70 windows.",
        "Recordings with targets at surveyed positions, to test angle, and from a second kind of TI board.",
        "Complex samples, 2 LVDS lanes (xWR16xx, 18xx, 68xx), one transmitter at a time or all together. Not tested on real "
        "files: angle, several transmitters in turn, real-valued samples.",
        "tests/test_validation_ti_board.py",
        ("doi 10.5281/zenodo.23762780", "doi 10.5281/zenodo.25006900"),
    ),
    "npy_maps": (
        "CARRADA range-Doppler maps, eight recordings, marks written first: a labelled object's range changes as fast as its "
        "Doppler says to 0.32 m/s (median), direction right in 97.3 % of 1303 cases; range and speed within one cell of the "
        "radar's own published points in 97 and 98 % of frames. The first run showed a wrong velocity sign, now corrected.",
        "Range-angle maps and the RADDet preset on real files; recordings not used to find the sign.",
        "CARRADA's range-Doppler maps only. RADDet and range-angle layouts follow the papers and are not checked.",
        "tests/test_validation_readers.py",
        ("CARRADA (Ouaknine et al., 2021)",),
    ),
    "radarscenes": (
        "Five recordings drawn at random and scored once, marks written first: speeds agree with the publishers' own motion-corrected "
        "ones to 0.002 m/s (median) at 1.8 million points, sign right at all 685,000 standing ones; 244 stretches of moving objects, "
        "direction always right, 0.11 m/s (median). A first round had missed its marks (tests/evidence/readers).",
        "The rest of the ten boxes for stable, such as a separate check of the numbers.",
        "The published RadarScenes files. Speeds of fast objects wrap round in some scans: that is in the files themselves.",
        "tests/test_validation_readers.py",
        ("RadarScenes (Schumann et al., 2021)",),
    ),
    "matlab": (
        "100 files in every order of axes, versions 5 and 7.3: range, velocity (with its sign) and angle right in all. On 14 real "
        "TI recordings range agrees with a camera to 0.09 m and Doppler with the change in range to 0.09 m/s, but the direction was "
        "right in 96.5 % of cases against a mark of 97 %: missed, mostly cars above that radar's speed limit.",
        "Files written by a running MATLAB; the mark for real moving objects, on new recordings within the radar's speed limit.",
        "Raw data cubes whose order of axes and radar settings you know: this reader takes your word for both.",
        "tests/test_readers_raw_files.py",
        ("TI AWR1843 raw data (Gao et al.)",),
    ),
    "aeris10": (
        "30 captures built from the published design: range and velocity (with its sign, and unfolded with the two pulse rates) "
        "within one cell.",
        "A capture from a real AERIS-10 with a known target.",
        "Captures laid out as the published design says. Never read from a real radar.",
        "tests/test_readers_raw_files.py",
        (),
    ),
    "raw-binary": (
        "100 files built from the description, in every sample type and order: range, velocity (with its sign) and angle all "
        "right within half a cell and 2 degrees.",
        "Flat files from several real radars with known targets.",
        "Files whose layout and radar settings you know: this reader takes your word for both.",
        "tests/test_readers_raw_files.py",
        (),
    ),
}

_VERIFIED_EVIDENCE = {
    "coffeecan-ranging": "MIT's own recording: identical ramps to the proven coffee-can decoder (whose results "
    "match MIT's published figures), including the inverted sync MIT describes.",
    "coffeecan-doppler": "MIT's own recording: identical samples to the proven decoder; the pipeline's median "
    "traffic speed (9.25 m/s) agrees with the coffee-can speed tracker (9.08 m/s).",
}


def device_entries() -> list[Maturity]:
    """One entry per registered device reader: alpha until ``hardware_verified`` is True (a real file
    from that radar has been read and a known target found at the right range and velocity)."""
    from .devices import get_device, list_devices

    out = []
    for item in list_devices():
        name = item[0] if isinstance(item, tuple) else item
        if name == "radarbench":  # RadarBench's own file format: no hardware to verify (see the tooling entry)
            continue
        dev = get_device(name)
        ok = bool(getattr(dev, "hardware_verified", False))
        cls_name = dev.__name__ if isinstance(dev, type) else type(dev).__name__
        if name in _BETA_READERS:
            evidence, missing, scope, test, data = _BETA_READERS[name]
            out.append(
                Maturity(
                    f"Device reader: {name}",
                    f"radarbench.devices ({cls_name})",
                    BETA,
                    evidence,
                    missing,
                    scope=scope,
                    datasets=data,
                    evidence_test=test,
                    evidence_type=REAL_DATA if data else SIMULATION,
                )
            )
        elif ok:
            out.append(
                _stable_pending(
                    f"Device reader: {name}",
                    f"radarbench.devices ({cls_name})",
                    _VERIFIED_EVIDENCE.get(name, "Checked on a real file from this radar."),
                    scope="Files recorded by this radar, read with the documented settings.",
                    datasets=("MIT coffee-can course recordings",),
                    test="tests/test_coffeecan.py::test_mit_files_through_the_device_readers_are_verified",
                    not_covered="Recordings made with settings other than the documented ones.",
                )
            )
        else:
            out.append(
                Maturity(
                    f"Device reader: {name}",
                    f"radarbench.devices ({cls_name})",
                    ALPHA,
                    getattr(dev, "tested_on", None)
                    or "Tested on files built byte for byte from the documented format; never on a real file.",
                    "Read a real file from this radar and find a known target at the right range and velocity "
                    "(including the velocity's sign).",
                    evidence_test="tests/test_devices_contract_v3.py",
                )
            )
    return out


def all_entries() -> list[Maturity]:
    return list(ENTRIES) + device_entries()


def status(name: str) -> str:
    """``"stable"``, ``"beta"`` or ``"alpha"`` for a module, class or device name (e.g. ``"tracking"``,
    ``"radarbench.cfar"``, ``"FMCW"``, ``"ti-dca1000"``). Unknown names raise ``KeyError``."""
    key = name.lower().removeprefix("radarbench.")
    for e in all_entries():
        wheres = [w.strip().lower().removeprefix("radarbench.") for w in e.where.replace("(", "/").split("/")]
        last = [w.split(".")[-1] for w in wheres]
        if key in wheres or key in last or key == e.name.lower() or e.name.lower() == f"device reader: {key}":
            return e.status
    raise KeyError(f"no maturity entry for {name!r}; see radarbench.maturity.table()")


def stable_label(e: Maturity) -> str:
    """How a stable entry is shown: plain "Stable", or "Stable -- re-audit pending" with its open boxes."""
    if not e.pending_reaudit:
        return "Stable"
    boxes = ", ".join(str(b) for b in e.unmet)
    return f"**Stable — re-audit pending** (box{'es' if len(e.unmet) > 1 else ''} {boxes} not yet ticked)"


def _cell(text: str) -> str:
    return (text or "—").replace("|", "/")


def table() -> str:
    """The Markdown page ``docs/maturity.md``."""
    lines = [
        "# What's proven, and what's not yet",
        "",
        "Every part of RadarBench sits on one of three levels. Each level is earned by evidence that",
        "anyone can check, not by how finished the code feels.",
        "",
        "| Level | In one line | What it takes |",
        "|---|---|---|",
        "| **Alpha** | Exists and runs; don't trust its numbers yet. | Code, and tests that it runs and "
        "handles basic cases. No claim that it matches theory or reality. |",
        "| **Beta** | Matches theory; not yet proven on real data. | Tests that compare its numbers with "
        "theory, or with a simulation whose right answer is known, each with a stated tolerance, passing in "
        "CI. Real-data results so far are reported even when they miss the bar. |",
        "| **Stable** | Proven on real radar data, within a stated scope. | Everything beta needs, plus all "
        "ten boxes below. |",
        "",
        'Beta does not mean "probably wrong": it means "not yet proven outside simulation". A',
        "*simulation* is a computer-made recording where we know the right answer because we put it",
        "there; *real data* is a recording from an actual radar, where the right answer has to come",
        "from somewhere else.",
        "",
        "## The ten boxes a part must tick to be stable",
        "",
        "Each box closes one way a result can fool us.",
        "",
    ]
    why = {
        1: "Deciding what counts as a pass *after* seeing the numbers lets any result look like a pass.",
        2: "If the radar grades its own homework, its mistakes agree with themselves.",
        3: "A score only means something next to what guessing would get.",
        4: "Settings tuned on a recording fit that recording's quirks; only other recordings show the truth.",
        5: "Every look at a test set nudges choices toward it; one set kept sealed until the end stays honest.",
        6: "Ten frames of the same person are not ten people: the interval must count independent things.",
        7: "A radar measures speed directly, so speed must be checked too, not just position.",
        8: "Evidence that cannot be re-run cannot be checked again after the code changes.",
        9: "Working the headline numbers out a second time, separately, catches mistakes the first pass missed.",
        10: "Proven for 77 GHz car radars is not proven for everything; the limits must be written down.",
    }
    for k, text in STABLE_BOXES.items():
        lines.append(f"{k}. **{text}** {why[k]}")
    lines += [
        "",
        "**Pure maths and tooling** (detection theory, the radar equation, ambiguity functions, codes,",
        "scoring bookkeeping, the registry) make no claim about the real world, so boxes 2-7 do not apply:",
        "they are checked against closed-form or published results instead, and are marked *maths* below.",
        "",
        "**Re-audit pending.** These levels were introduced in December 2026. Parts that were already",
        "called stable keep that label until each is re-audited, but every box they have not yet ticked",
        'is listed beside them. Read "Stable — re-audit pending" as "strong evidence, not yet the full',
        'ten boxes". Each will either earn the boxes or move down a level.',
        "",
        "Each beta and alpha part says what would move it up. If you have the hardware or data to do",
        "that check, please [open an issue](https://github.com/fahmeddd/radarbench/issues/new/choose):",
        "that is the most valuable contribution there is.",
        "",
        'In Python: `radarbench.maturity.status("tracking")` returns `"alpha"`, `"beta"` or `"stable"`.',
        "This page is generated from `radarbench/maturity.py`.",
        "",
    ]
    for title, st in (("Stable", STABLE), ("Beta", BETA), ("Alpha", ALPHA)):
        rows = [e for e in all_entries() if e.status == st]
        lines += [f"## {title} ({len(rows)})", ""]
        if st == STABLE:
            lines += [
                "| Part | Where | Status | Evidence | Scope; not covered | Evidence type; re-run by |",
                "|---|---|---|---|---|---|",
            ]
            lines += [
                f"| {e.name} | `{e.where}` | {stable_label(e)} | {_cell(e.evidence)} | "
                f"{_cell(e.scope)} Not covered: {_cell(e.not_covered)} | {e.evidence_type}; "
                f"`{e.evidence_test}` |"
                for e in rows
            ]
        else:
            lines += ["| Part | Where | Checked so far | What would move it up | Re-run by |", "|---|---|---|---|---|"]
            lines += [
                f"| {e.name} | `{e.where}` | {_cell(e.evidence)} | {_cell(e.to_prove)} | `{e.evidence_test or '—'}` |"
                for e in rows
            ]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":  # python -m radarbench.maturity > docs/maturity.md
    print(table())
