"""Comparing A and B: the metrics table, which chain is better and whether that is more than chance, the quality gate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SUMMARY_ROWS = (
    "pd",
    "false_per_frame",
    "range_rmse",
    "velocity_rmse",
    "angle_rmse",
    "detections_per_frame",
    "mean_ms",
    "n_frames",
)
TRUTH_ROWS = ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse")  # need ground truth
# For each row: does a larger value mean better (True), worse (False) or neither (None)?
HIGHER_IS_BETTER = {
    "pd": True,
    "false_per_frame": False,
    "range_rmse": False,
    "velocity_rmse": False,
    "angle_rmse": False,
    "detections_per_frame": None,
    "mean_ms": False,
    "n_frames": None,
    "ground_velocity_rmse": False,
}
UNITS = {
    "pd": "",
    "false_per_frame": "",
    "range_rmse": "m",
    "velocity_rmse": "m/s",
    "angle_rmse": "deg",
    "detections_per_frame": "",
    "mean_ms": "ms",
    "n_frames": "",
    "ground_velocity_rmse": "m/s",
}
# Shown after velocity_rmse only when a summary has it (a radar on a moving platform, radarbench.platform):
# the ego-compensated, world-frame velocity error. Other tables stay exactly as they were.
GROUND_ROW = "ground_velocity_rmse"


def _rows_for(sa: dict, sb: dict) -> tuple:
    """SUMMARY_ROWS, plus the ground-velocity row right after velocity_rmse when either side has it."""
    if not any(GROUND_ROW in (s or {}) for s in (sa, sb)):
        return SUMMARY_ROWS
    i = SUMMARY_ROWS.index("velocity_rmse") + 1
    return SUMMARY_ROWS[:i] + (GROUND_ROW,) + SUMMARY_ROWS[i:]


def num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


# A measurement cannot be judged finer than a small fraction of its resolution cell: an
# FFT bin is the smallest step the radar can separate, and peak interpolation refines
# it to roughly a twentieth at good SNR. Error differences below that are noise.
BIN_FRACTION = 0.05
_BIN_KEY = {"range_rmse": "range_bin", "velocity_rmse": "velocity_bin", "ground_velocity_rmse": "velocity_bin"}


def better(key: str, a, b, bin_size: float | None = None) -> str | None:
    """'a', 'b' or None (tie / not comparable) for one summary row.

    ``bin_size`` (range or velocity resolution, from the summary's ``range_bin`` /
    ``velocity_bin``) adds an absolute tolerance of :data:`BIN_FRACTION` of a bin to
    the error rows, so two chains that both measure to a hundredth of a bin are a tie.
    """
    hib = HIGHER_IS_BETTER.get(key)
    a, b = num(a), num(b)
    if hib is None or math.isnan(a) or math.isnan(b):
        return None
    # Small differences are noise, not evidence: errors must differ by >5 %, timing by >20 %
    # (CPU load varies), pd / false alarms by any visible amount.
    rel = {
        "mean_ms": 0.20,
        "range_rmse": 0.05,
        "velocity_rmse": 0.05,
        "angle_rmse": 0.05,
        "ground_velocity_rmse": 0.05,
    }.get(key, 0.0)
    tol = max(1e-9, rel * max(abs(a), abs(b)))
    bs = num(bin_size)
    if key in _BIN_KEY and math.isfinite(bs) and bs > 0:
        tol = max(tol, BIN_FRACTION * bs)
    if abs(a - b) <= tol:
        return None
    return ("a" if a > b else "b") if hib else ("a" if a < b else "b")


def _bin(key: str, sa: dict, sb: dict) -> float | None:
    bk = _BIN_KEY.get(key)
    if bk is None:
        return None
    vals = [num((s or {}).get(bk)) for s in (sa, sb)]
    vals = [v for v in vals if math.isfinite(v) and v > 0]
    return max(vals) if vals else None


def has_truth(s: dict) -> bool:
    """False for recordings without ground truth (bench sets ``has_truth``; map sources score nothing)."""
    if not s:
        return False
    if "has_truth" in s:
        return bool(s["has_truth"])
    return math.isfinite(num(s.get("pd")))


NO_TRUTH_TEXT = (
    "No truth available: this is a recording, so nobody knows where the real targets were. "
    "Detection rate (pd), false alarms and range / velocity / angle errors cannot be measured; "
    "only detection counts and run time are compared. More detections is NOT automatically "
    "better - they may be false alarms. To score a chain, use a simulated scenario or a "
    "recording saved with truth (.orad.npz)."
)


def fmt(key: str, v) -> str:
    v = num(v)
    if math.isnan(v):
        return "n/a"
    if key == "n_frames":
        return str(int(v))
    if key == "pd":
        return f"{v:.3f}"
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def without_truth(s: dict) -> dict:
    """Recordings have no ground truth: blank the rows that need it (bench reports 0 false alarms there)."""
    if s and s.get("has_truth") is False:
        return {k: (math.nan if k in TRUTH_ROWS or k == GROUND_ROW else v) for k, v in s.items()}
    return s


def summary_rows(sa: dict, sb: dict, paired: dict | None = None) -> list[tuple[str, str, str, str]]:
    """``[(row label with unit, A text, B text, winner 'A'/'B'/'')]`` for the metrics table.

    Rows that need ground truth read "n/a" for recordings. With ``paired`` the pd
    cells also show hits / total, and the winner marks follow :func:`winners`.
    """
    sa, sb = without_truth(sa or {}), without_truth(sb or {})
    if not (has_truth(sa) or has_truth(sb)):
        paired = None
    win = winners(sa, sb, paired)
    out = []
    for k in _rows_for(sa, sb):
        unit = f" [{UNITS[k]}]" if UNITS[k] else ""
        ta, tb = fmt(k, sa.get(k)), fmt(k, sb.get(k))
        if k == "pd" and paired and paired.get("n_scored"):
            n = paired["n_scored"]
            ta, tb = f"{ta} ({paired['hits'][0]}/{n})", f"{tb} ({paired['hits'][1]}/{n})"
        out.append((k + unit, ta, tb, (win[k] or "").upper()))
    return out


def format_table(
    sa: dict, sb: dict, label_a: str = "A (baseline)", label_b: str = "B (candidate)", paired: dict | None = None
) -> str:
    """Plain-text A vs B table (batch mode and the GUI's copy)."""
    rows = summary_rows(sa, sb, paired)
    w0 = max(len(r[0]) for r in rows)
    w1 = max(len(label_a), *(len(r[1]) for r in rows))
    w2 = max(len(label_b), *(len(r[2]) for r in rows))
    lines = [
        f"{'metric':<{w0}}  {label_a:>{w1}}  {label_b:>{w2}}  better",
        f"{'-' * w0}  {'-' * w1}  {'-' * w2}  ------",
    ]
    for name, a, b, win in rows:
        lines.append(f"{name:<{w0}}  {a:>{w1}}  {b:>{w2}}  {win}")
    return "\n".join(lines)


def verdict(sa: dict, sb: dict, paired: dict | None = None) -> str:
    """Plain-language sentences on which chain did better (detection first, then errors).

    Says honestly when there is no truth, and warns that error RMSEs of chains with
    different pd are not like for like (a chain that also finds the hard, weak
    targets measures them less precisely).
    """
    truth = has_truth(sa) or has_truth(sb)
    sa_, sb_ = without_truth(sa or {}), without_truth(sb or {})
    wins = {"a": [], "b": []}
    if not truth:
        paired = None
    for k, w in winners(sa_, sb_, paired).items():
        if w:
            wins[w].append(k)
    if not wins["a"] and not wins["b"]:
        text = "A and B performed the same on this data."
    else:
        parts = []
        for side, name in (("b", "B (candidate)"), ("a", "A (baseline)")):
            if wins[side]:
                parts.append(f"{name} is better on {', '.join(wins[side])}")
        text = "; ".join(parts) + "."
    if not truth:
        return text + " " + NO_TRUTH_TEXT
    if paired and paired.get("n_scored"):
        a_only, b_only = paired["discordant"]
        if (a_only or b_only) and pd_better(paired) is None:
            text += (
                f" The pd difference ({a_only} target-frames found only by A, {b_only} only by B) is within "
                "what chance alone produces; run more frames to tell."
            )
        if paired["hits"][0] != paired["hits"][1] and paired.get("n_pairs"):
            text += (
                " The chains found different targets, so the error marks compare them on the targets both "
                "found. " + paired_text(paired)
            )
    elif better("pd", sa_.get("pd"), sb_.get("pd")) and any(
        k in wins["a"] + wins["b"] for k in ("range_rmse", "velocity_rmse", "angle_rmse")
    ):
        text += (
            " Note: the errors are averaged over the targets each chain found; the chain with the higher "
            "pd also measured weaker targets, whose estimates are noisier."
        )
    return text


GATE_ROWS = ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse")


@dataclass
class GateResult:
    """Outcome of :func:`regression_check`.

    ``status``: "pass", "fail" or "skipped" (no truth: nothing objective to compare).
    ``lines``: one human-readable line per checked metric.
    """

    status: str
    lines: list
    failures: list

    @property
    def failed(self) -> bool:
        return self.status == "fail"


def paired_errors(scores_a, scores_b) -> dict:
    """Like-for-like error comparison: RMSE over the (frame, target) pairs that **both** chains found.

    Why: each chain's overall RMSE averages over the targets *it* detected. If B also
    finds a weak target hiding next to a strong one, that target's position is
    measured less precisely (lower SNR), so B's overall RMSE rises even though B is
    no worse on any target A also found. Comparing on the common pairs removes that bias.

    Returns ``{"range_rmse": (a, b), "velocity_rmse": (a, b), "angle_rmse": (a, b), "n_pairs": n}``
    (NaN where there are no common pairs).
    """
    by_a = {getattr(s, "frame_index", i): s for i, s in enumerate(scores_a or [])}
    by_b = {getattr(s, "frame_index", i): s for i, s in enumerate(scores_b or [])}
    acc = {k: ([], []) for k in ("range", "velocity", "angle")}
    n = n_scored = a_only = b_only = hits_a = hits_b = 0
    for fi in sorted(set(by_a) & set(by_b)):
        ea, eb = getattr(by_a[fi], "errors", None) or {}, getattr(by_b[fi], "errors", None) or {}
        for label in set(ea) & set(eb):
            fa, fb = _hit(ea[label]), _hit(eb[label])
            n_scored += 1
            hits_a += fa
            hits_b += fb
            a_only += fa and not fb
            b_only += fb and not fa
            if not (fa and fb):
                continue  # missed by one of the chains: not a common pair
            n += 1
            for k in acc:
                a, b = (
                    num(getattr(ea[label], f"{k}_error", math.nan)),
                    num(getattr(eb[label], f"{k}_error", math.nan)),
                )
                if math.isfinite(a) and math.isfinite(b):
                    acc[k][0].append(a)
                    acc[k][1].append(b)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else math.nan
    out = {f"{k}_rmse": (rms(a), rms(b)) for k, (a, b) in acc.items()}
    out["n_pairs"] = n
    out["n_scored"] = n_scored  # (frame, target) cases scored for both chains
    out["hits"] = (hits_a, hits_b)
    out["discordant"] = (a_only, b_only)  # found only by A, only by B
    return out


def _hit(err) -> bool:
    """Was this target found? Use the matcher's flag; a CW radar has no range error, so a
    finite *range* error cannot be the test (velocity is the one quantity every radar measures)."""
    m = getattr(err, "matched", None)
    if m is not None:
        return bool(m)
    return any(math.isfinite(num(getattr(err, f"{k}_error", math.nan))) for k in ("range", "velocity"))


def pd_better(paired: dict | None) -> str | None:
    """'a', 'b' or None: is the difference in targets found more than chance? (McNemar's test)

    Only the (frame, target) cases where exactly one chain succeeded say anything about
    which is better: a_only (A found it, B missed) and b_only. If the chains were
    equally good, each such case would be a coin toss, so b_only - a_only would
    scatter by about sqrt(a_only + b_only). A winner is declared only when the
    difference exceeds two of those standard deviations (about 95 % confidence)
    and is at least 2 cases - 1 of 33 is not evidence.
    """
    if not paired or not paired.get("n_scored"):
        return None
    a_only, b_only = paired["discordant"]
    d = b_only - a_only
    if abs(d) < 2 or abs(d) <= 2.0 * math.sqrt(a_only + b_only):
        return None
    return "b" if d > 0 else "a"


def false_alarm_better(sa: dict, sb: dict) -> str | None:
    """'a', 'b' or None: is the difference in false-alarm *counts* more than chance?

    False alarms are rare, independent events, so their count over a run follows a
    Poisson law: a count n scatters by about sqrt(n). Two chains with equal false-alarm
    rates would give counts nA, nB whose difference scatters by sqrt(nA + nB). A
    winner is declared only when |nA - nB| >= 2 and exceeds two of those standard
    deviations: one false alarm in 3 frames versus none is not evidence.
    """
    fa, fb = num(sa.get("false_per_frame")), num(sb.get("false_per_frame"))
    na_f, nb_f = num(sa.get("n_frames")), num(sb.get("n_frames"))
    if not all(math.isfinite(v) for v in (fa, fb, na_f, nb_f)):
        return better("false_per_frame", fa, fb)
    na, nb = round(fa * na_f), round(fb * nb_f)
    if abs(na - nb) < 2 or abs(na - nb) <= 2.0 * math.sqrt(na + nb):
        return None
    return "a" if na < nb else "b"


def winners(sa: dict, sb: dict, paired: dict | None = None) -> dict:
    """Winner ('a'/'b'/None) per summary row. With ``paired`` (from :func:`paired_errors`):
    pd uses McNemar significance, and when the chains found different targets the
    error rows are judged on the targets both found (like for like)."""
    out = {}
    use = bool(paired and paired.get("n_scored"))
    differ = use and paired["hits"][0] != paired["hits"][1]
    for k in _rows_for(sa, sb):
        if use and k == "pd":
            out[k] = pd_better(paired)
        elif k == "false_per_frame" and has_truth(sa) and has_truth(sb):
            out[k] = false_alarm_better(sa, sb)
        elif differ and k in ("range_rmse", "velocity_rmse", "angle_rmse"):
            a, b = paired.get(k, (math.nan, math.nan)) if paired.get("n_pairs") else (math.nan, math.nan)
            out[k] = better(k, a, b, _bin(k, sa, sb))
        else:
            out[k] = better(k, sa.get(k), sb.get(k), _bin(k, sa, sb))
    return out


def paired_text(paired: dict | None) -> str:
    """One line for the GUI / batch output describing :func:`paired_errors`."""
    if not paired or not paired.get("n_pairs"):
        return ""
    parts = []
    for k, unit in (("range_rmse", "m"), ("velocity_rmse", "m/s"), ("angle_rmse", "deg")):
        a, b = paired[k]
        parts.append(f"{k.split('_')[0]} A {fmt(k, a)} / B {fmt(k, b)} {unit}")
    return (
        f"Like-for-like errors on the {paired['n_pairs']} (frame, target) pairs both chains found: "
        + "; ".join(parts)
        + "."
    )


def regression_check(
    sa: dict,
    sb: dict,
    max_regression: float = 0.05,
    fa_margin: float = 0.1,
    max_slowdown: float | None = None,
    paired: dict | None = None,
) -> GateResult:
    """Is chain B worse than chain A by more than the allowed margin? (for CI)

    Physics of the margins (from first principles):

    * ``pd`` (fraction of targets found): fail if B finds a smaller fraction than
      A by more than ``max_regression`` *relative* (5 % of A's pd by default).
    * ``false_per_frame``: false alarms are rare random events, so a few frames
      can show 0 vs 0.2 just by chance. Fail only if B exceeds
      ``A * (1 + max_regression) + fa_margin`` (``fa_margin`` false alarms per frame).
    * range / velocity / angle RMSE: fail if B's error is larger than A's by more than
      ``max_regression`` relative **and** by more than :data:`BIN_FRACTION` of a
      resolution bin (differences far below a bin are measurement noise).
    * run time: only checked when ``max_slowdown`` is given (timing depends on what else
      the computer is doing, so it is off by default).

    If ``paired`` (from :func:`paired_errors`) is given and has common pairs, the
    error rows compare A and B on the targets **both** found (like for like), so a
    chain is not punished for also detecting harder, weaker targets.

    Without ground truth (a recording) the check is ``skipped``: detection counts
    alone cannot say which chain is better.
    """
    if not (has_truth(sa) and has_truth(sb)):
        return GateResult("skipped", ["quality gate skipped: " + NO_TRUTH_TEXT.split(":", 1)[1].strip()], [])
    lines, fails = [], []
    m = float(max_regression)
    use_pairs = bool(paired and paired.get("n_pairs"))
    for k in GATE_ROWS:
        a, b = num(sa.get(k)), num(sb.get(k))
        note = ""
        if use_pairs and k in paired and all(math.isfinite(num(x)) for x in paired[k]):
            a, b = (num(x) for x in paired[k])
            note = f" [same {paired['n_pairs']} target-frames]"
        if not (math.isfinite(a) and math.isfinite(b)):
            if math.isfinite(a) and not math.isfinite(b) and k == "pd":
                fails.append(k)
                lines.append(f"FAIL {k}: B produced no value (A {fmt(k, a)})")
            elif math.isfinite(a) and not math.isfinite(b):
                lines.append(f"  -- {k}: B matched nothing, error undefined (see pd)")
            continue
        if k == "pd":
            limit = a * (1 - m)
            bad = b < limit - 1e-12
            rule = f"B >= {limit:.3f}"
        elif k == "false_per_frame":
            limit = a * (1 + m) + fa_margin
            bad = b > limit + 1e-12
            rule = f"B <= {limit:.3g}"
        else:
            bs = _bin(k, sa, sb) or 0.0
            limit = max(a * (1 + m), a + BIN_FRACTION * bs)
            bad = b > limit + 1e-12
            rule = f"B <= {limit:.3g}"
        unit = f" {UNITS[k]}" if UNITS[k] else ""
        lines.append(
            f"{'FAIL' if bad else 'ok  '} {k}: A {fmt(k, a)}{unit}, B {fmt(k, b)}{unit} (allowed: {rule}){note}"
        )
        if bad:
            fails.append(k)
    if max_slowdown is not None:
        a, b = num(sa.get("mean_ms")), num(sb.get("mean_ms"))
        if math.isfinite(a) and math.isfinite(b):
            limit = a * (1 + float(max_slowdown))
            bad = b > limit
            lines.append(f"{'FAIL' if bad else 'ok  '} mean_ms: A {a:.3g} ms, B {b:.3g} ms (allowed: B <= {limit:.3g})")
            if bad:
                fails.append("mean_ms")
    return GateResult("fail" if fails else "pass", lines, fails)


def score_counts(score) -> tuple[int, int]:
    """(detections, false alarms) of one FrameScore (false = -1 when unknown, i.e. no truth)."""
    if score is None:
        return 0, -1
    nd = int(getattr(score, "n_detections", 0) or 0)
    nf = getattr(score, "n_false", None)
    try:
        nf = -1 if nf is None or (isinstance(nf, float) and math.isnan(nf)) else int(nf)
    except (TypeError, ValueError):
        nf = -1
    return nd, nf
