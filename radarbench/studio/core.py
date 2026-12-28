"""GUI-free logic of RadarBench Studio: chain specs, plugins, file sources, A/B runs, tables.

The code is in the modules imported below, one per subject; this one gathers their names.

Everything here works without Qt, so it is unit-tested and also drives
``radarbench-studio --batch`` on machines without a display (CI servers).

Vocabulary
----------
* **chain** - the ordered processing stages that turn raw echoes into
  detections: clutter removal -> range/Doppler FFTs -> CFAR -> angle ->
  detection filter. A :class:`ChainSpec` names which implementation each stage
  uses plus its key knobs, and turns into :class:`radarbench.pipeline.PipelineSettings`.
* **A / B** - the baseline chain and the candidate chain, run on identical data.
* **source** - where frames come from: a simulated scenario (truth known, so
  everything is scored) or a recording (no truth: detections and timing only).
"""

from .chain import (  # noqa: F401
    ANGLE_METHOD_HELP,
    CFAR_OPTIONS,
    CFAR_STABLE_SCOPE,
    WINDOWS,
    ChainSpec,
    cfar_claim,
    cfar_stable_scope,
    check_cfar_options,
    custom_kinds,
    fmt_p,
    maturity_note,
    parse_chain_arg,
    ported_angle_stage,
    ported_methods,
)
from .geometry import (  # noqa: F401
    AMBIGUITY_HELP,
    LOW_UNAMBIGUOUS_SPEED,
    ambiguity_note,
    cfar_cut,
    detection_points,
    ellipse_points,
    rd_db,
    truth_points,
    truth_with_velocity,
    unambiguous_speed,
    wrap_speed,
)
from .plugins import (  # noqa: F401
    BUILTIN,
    STAGE_KINDS,
    PluginManager,
    PluginRunError,
    available,
    default_plugin_dir,
    explain_error,
)
from .run import (  # noqa: F401
    run_batch,
    run_map_compare,
    run_one,
)
from .sar_images import (  # noqa: F401
    SAR_HELP,
    SAR_HIGHER_IS_BETTER,
    SAR_ROWS,
    SAR_TRUTH_ROWS,
    SAR_UNITS,
    SARSpec,
    form_sar_image,
    format_sar_table,
    get_sar_scene,
    parse_sar_arg,
    run_sar_compare,
    sar_better,
    sar_cut,
    sar_methods,
    sar_metrics,
    sar_regression_check,
    sar_rows,
    sar_scene_names,
    sar_verdict,
)
from .scores import (  # noqa: F401
    BIN_FRACTION,
    GATE_ROWS,
    GROUND_ROW,
    HIGHER_IS_BETTER,
    NO_TRUTH_TEXT,
    SUMMARY_ROWS,
    TRUTH_ROWS,
    UNITS,
    GateResult,
    better,
    false_alarm_better,
    fmt,
    format_table,
    has_truth,
    num,
    paired_errors,
    paired_text,
    pd_better,
    regression_check,
    score_counts,
    summary_rows,
    verdict,
    winners,
    without_truth,
)
from .sources import (  # noqa: F401
    FILE_KINDS,
    FileParams,
    MapFrame,
    MapSource,
    TruthRecording,
    aeris10_source,
    device_names,
    doppler_sign_support,
    export_scenario,
    get_scenario,
    is_real,
    make_device_source,
    make_file_source,
    parse_params,
    scenario_names,
)
from .tracks import (  # noqa: F401
    TRACK_HELP,
    TRACK_HIGHER_IS_BETTER,
    TRACK_ROWS,
    TRACK_UNITS,
    TRACKER_HELP,
    ChainTracker,
    format_track_table,
    paired_track_errors,
    paired_track_text,
    track_better,
    track_rows,
    track_snapshot,
    tracking_summary,
)
