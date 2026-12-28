"""radarbench — an open-source radar toolkit in pure NumPy.

It is a large set of independent building blocks with one
consistent, function-style API, plus ready-made pipelines and device support:

    import radarbench as rb
    radar  = rb.FMCW(...)                       # or Pulsed, CWDoppler, TDMMIMO
    raw    = rb.simulate_frame(radar, targets)   # or read a recording
    rd     = rb.range_doppler(raw, radar)        # building blocks ...
    hits   = rb.ca_cfar_2d(rb.noncoherent_power(rd))
    result = rb.RadarPipeline(radar).process(raw)  # ... or the whole chain

Module map
----------
waveforms     radar types: FMCW, TDMMIMO, Pulsed (+ pulse codes), CWDoppler; arrays
processing    windows (Hann..Taylor, Chebyshev, Kaiser), clutter notch, MTI, Doppler
cfar          CA / OS / GO / SO detectors with exact thresholds
angle         steering, Bartlett, MVDR, MUSIC, ESPRIT, source counting, beam patterns
beamforming   tapers, nulls, MVDR/LCMV/GSC/SMI, robust MVDR, sidelobe canceller, sparse/MIMO arrays, squint
detection     peak grouping, sub-bin interpolation, Detection objects
pointcloud    3-D clouds, accumulation, DBSCAN, PCD/CSV export
microdoppler  spectrograms, measured target models, features, classifiers
tracking      EKF multi-target tracker (beta, low false tracks), alpha-beta filter
tracking_gnn  GNN tracker ported from Stone Soup: the default tracker (make_tracker)
sar           synthetic-aperture imaging by backprojection
ambiguity     staggered-PRF unwrapping, ambiguity function
calibration   receive-channel calibration from a reference target [calib3d]
budget        radar equation, noise, processing gain, Pd/Pfa
simulate      synthetic data for every radar type
datasets      readers: raw binary, TI DCA1000, labelled features, point-cloud CSV
coffeecan     the MIT coffee-can radar: WAV reader, Doppler, RTI and SAR modes
metrics       range / velocity / angle errors against truth
pipeline      RadarPipeline: raw dwell -> detections (pluggable stages)
registry      stage registry: plug in your own clutter filter / CFAR / angle / post-filter
beamforming   tapers, nulls, adaptive (MVDR/LCMV/GSC) beamformers, sparse and MIMO arrays, beam squint
clutter       ground, sea and rain clutter as simulator effects; clutter statistics and MTI theory
multipath     two-ray multipath over sea and ground
shapes3d      echoes from 3-D models: cars, drones, corners, your own STL/OBJ
platform      a radar on the move: position, velocity and attitude over time; occlusion
egomotion     the radar's own velocity from stationary detections; world-frame tracking
scanning      rotating and electronically scanned beams; plots and scan-to-scan tracking
interference  other radars as interference sources, and ways to remove them
vitals        breathing and heart rate from echo phase (CW/FMCW); chest-motion simulator
maturity      what is proven (stable) and what is still beta, with the evidence for each
bench         score a chain against truth (Pd, false alarms, range/velocity/angle RMSE), A/B compare
view          open a recording and see what moves (the ``radarbench view`` command)
plotting      maps, spectrograms, point clouds, tracks, SAR images
"""

from . import (
    _import_time,  # noqa: F401  (first: when the package was imported, for the detection cache)
    ambiguity,
    angle,
    beamforming,
    bench,  # noqa: E402  (after pipeline/simulate, which it builds on)
    budget,
    calibration,
    cfar,
    clutter,
    coffeecan,
    datasets,
    detection,
    detection_theory,
    egomotion,
    inject,
    interference,  # noqa: E402  (other radars as effects; registers mitigation stages)
    maturity,  # noqa: E402  (stable / beta status of every part)
    metrics,
    microdoppler,
    ml,
    multipath,
    pipeline,
    platform,  # noqa: E402  (a radar on the move; builds on simulate and bench)
    plotting,
    pointcloud,
    processing,
    registry,
    sar,
    scanning,
    simulate,
    tracking,
    vitals,  # noqa: E402  (chest motion through the simulator effects hook)
)
from .ambiguity import ambiguity_function, fold, unfold_velocity, unwrap
from .angle import (
    array_pattern,
    bartlett_spectrum,
    covariance,
    esprit,
    estimate_angle,
    estimate_az_el,
    estimate_n_sources,
    forward_backward,
    music_spectrum,
    mvdr_spectrum,
    range_angle_map,
    steering_vector,
)

# ---- flat, cv2-style API: the most used functions at top level ------------
from .antenna import Antenna
from .budget import (
    RadarHardware,
    albersheim_snr_db,
    link_budget,
    max_detection_range,
    noise_power,
    pd_from_snr,
    processing_gain_db,
    received_power,
)
from .calibration import apply_calibration, estimate_calibration
from .cfar import ca_cfar_2d, cfar_1d, os_cfar_2d
from .detection import Detection, cluster_detections, extract_detections, local_maxima
from .metrics import match_detections, match_tracks, report
from .microdoppler import extract_features, spectrogram
from .phasenoise import PhaseNoise
from .pipeline import FrameResult, PipelineSettings, RadarPipeline
from .pointcloud import PointCloud, dbscan
from .processing import (
    doppler_process,
    get_window,
    mti_filter,
    noncoherent_power,
    range_doppler,
    remove_static_clutter,
    to_db,
)
from .sar import backproject
from .simulate import CartesianTarget, Target, simulate_frame, simulate_scene
from .tracking import AlphaBetaFilter, Track, Tracker
from .tracking_gnn import GNNTracker, make_tracker
from .waveforms import (
    DDMMIMO,
    FMCW,
    PMCW,
    TDMMIMO,
    C,
    CWDoppler,
    LFMPulse,
    MismatchedFilter,
    NLFMPulse,
    PhaseCodedPulse,
    Pulsed,
    RectPulse,
    SteppedFrequency,
    Waveform,
    barker,
    codes,
    frank,
    p4,
    ula,
    ura,
)

__version__ = "0.6.0"


def range_fft(raw, waveform, window="default", n_fft=None):
    """Range compression for any waveform (FFT for FMCW, matched filter for pulsed)."""
    if window == "default":
        window = waveform.default_range_window
    return waveform.range_compress(raw, window, n_fft)


def functions() -> list[str]:
    """Names of the top-level functions and classes (like ``dir(cv2)``, but curated)."""
    return sorted(
        n
        for n, v in globals().items()
        if not n.startswith("_") and callable(v) and getattr(v, "__module__", "").startswith("radarbench")
    )
