r"""Raw samples to 3-D points on ColoRadar: beside a lidar, the rig's own motion, and the TI board's own points.

Docs: docs/validation.md, section 17. Split: ``tests/evidence/points3d/split.json``; bar:
``tests/evidence/points3d/bar.json``.

ColoRadar (Kramer et al., IJRR 2022, https://arpg.colorado.edu/coloradar/, Apache-2.0) is a rig carried by hand
through buildings and outdoors. This module uses four of its streams: the raw samples of a TI AWR1843, the points
that the *board itself* computed from the same frames, a 64-beam lidar, and the rig's pose.

Where things are
----------------
:mod:`.recordings` reads the files and knows how the radar sits on the rig. :mod:`.scoring` runs the chains under
test and judges every point of a frame.
:mod:`.statistics` turns scored points into numbers with intervals. :mod:`.checks` holds the checks of the truth and
the scores added after the first bar.
:mod:`.verdict` puts the numbers of each bar together and says which rules are met (``judge``, ``judge_round2``,
``judge_round3``).

Axes
----
Everything here is in RadarBench's radar axes: x to the right, y along boresight, z up. ColoRadar's radar axes are x
forward, y left, z up, so ``(x, y, z) = (-y_c, x_c, z_c)``.

What was learnt about the files, on the two tuning recordings only (docs/validation.md, section 17, has the evidence)
---------------------------------------------------------------------------------------------------------------------
* A frame is ``int16`` I, Q, shape (transmitter slot, receiver, loop, sample). Slot 0 and slot 1 make the horizontal
  row of eight virtual antennas; slot 2 is the raised transmitter.
* Range grows with FFT frequency, as RadarBench expects, but the phase from chirp to chirp turns *backwards* (an
  approaching object gives a positive Doppler frequency). :meth:`Recording.raw` therefore hands the chirps over in
  reverse order and :func:`waveform` says so (``chirps_reversed=True``, see :class:`radarbench.FMCW`).
* The board's points for the frame stored at time t are in the cloud stamped about 0.2 s later (:data:`BOARD_LAG`).
* The lidar and the Doppler speeds, two separate truths, both say that the radar looks about 7.5 deg to the right of and
  9 deg below what ``base_to_single_chip.txt`` says, and that the samples were taken 0.11 s after their time stamp
  (:data:`ALIGNMENT`). A constant error of the radar's own angles would look the same, so the absolute zero of
  azimuth and elevation is **not** tested here; everything relative to it is.
"""

from __future__ import annotations

from .checks import (
    GAP_MPS,
    cloud_distances,
    distance_summary,
    heights_by_fitted_speed,
    prechecks,
    range_error_medians,
    self_fitted_speed,
    speed_check_of_heights,
)
from .recordings import (
    ALIGNMENT,
    BOARD_LAG,
    CHIRP,
    LEVEL_DEG,
    SPLIT_FILE,
    Alignment,
    Recording,
    chosen_frames,
    cut_copy,
    find,
    split,
    waveform,
)
from .scoring import (
    BOARD_BIN_M,
    BOARD_BIN_MPS,
    BOARD_POINTS,
    CLAIM_AZ,
    CLAIM_EL,
    COLUMNS,
    GATE,
    LIDAR_FOV_DEG,
    RANGE,
    SWEEP_FROM_DB,
    V_OK,
    FrameTruth,
    board_agreement,
    board_lag,
    candidate_quality_db,
    chains,
    collect,
    direction,
    fit_alignment,
    frame_truth,
    polar,
    rows,
    score_points,
    surface_near,
)
from .statistics import (
    BANDS_EL,
    BANDS_R,
    N_BOOT,
    Table,
    agreement,
    bands,
    draws,
    equal_false_points,
    median_abs,
    ratio,
    summary,
    versus,
)
from .verdict import (
    BAR2_FILE,
    BAR3_FILE,
    BAR_FILE,
    bar,
    chains_round3,
    evaluate,
    evaluate_round2,
    evaluate_round3,
    judge,
    judge_round2,
    judge_round3,
)

__all__ = [
    "ALIGNMENT",
    "Alignment",
    "BOARD_LAG",
    "CHIRP",
    "LEVEL_DEG",
    "Recording",
    "SPLIT_FILE",
    "chosen_frames",
    "cut_copy",
    "find",
    "split",
    "waveform",
    "BOARD_BIN_M",
    "BOARD_BIN_MPS",
    "BOARD_POINTS",
    "CLAIM_AZ",
    "CLAIM_EL",
    "COLUMNS",
    "FrameTruth",
    "GATE",
    "LIDAR_FOV_DEG",
    "RANGE",
    "SWEEP_FROM_DB",
    "V_OK",
    "board_agreement",
    "board_lag",
    "candidate_quality_db",
    "chains",
    "collect",
    "direction",
    "fit_alignment",
    "frame_truth",
    "polar",
    "rows",
    "score_points",
    "surface_near",
    "BANDS_EL",
    "BANDS_R",
    "N_BOOT",
    "Table",
    "agreement",
    "bands",
    "draws",
    "equal_false_points",
    "median_abs",
    "ratio",
    "summary",
    "versus",
    "GAP_MPS",
    "cloud_distances",
    "distance_summary",
    "heights_by_fitted_speed",
    "prechecks",
    "range_error_medians",
    "self_fitted_speed",
    "speed_check_of_heights",
    "BAR2_FILE",
    "BAR3_FILE",
    "BAR_FILE",
    "bar",
    "chains_round3",
    "evaluate",
    "evaluate_round2",
    "evaluate_round3",
    "judge",
    "judge_round2",
    "judge_round3",
]
