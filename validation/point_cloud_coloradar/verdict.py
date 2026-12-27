"""Every number of the three bars, and which rules they meet."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..evidence import Verdict, load
from .checks import cloud_distances, distance_summary, heights_by_fitted_speed, prechecks, range_error_medians
from .recordings import ALIGNMENT, BOARD_LAG, Alignment, Recording, waveform
from .scoring import candidate_quality_db, chains, collect, rows
from .statistics import N_BOOT, Table, agreement, bands, equal_false_points, summary, versus

BAR_FILE = "tests/evidence/points3d/bar.json"


def bar(path=None) -> dict:
    return load(path or BAR_FILE)


def evaluate(collected: list, n_boot: int = N_BOOT) -> dict:
    """Every number of the bar for some recordings: pooled, per recording, per band, beside the board and the TI
    chain."""
    q = candidate_quality_db()

    def one(c):
        mine = Table(c, "radarbench", q)
        return {
            "candidate": summary(mine, None, n_boot),
            "board": summary(Table(c, "board"), None, n_boot),
            "against_board": versus(mine, Table(c, "board"), n_boot),
        }

    out = {
        "recordings": [c["seq"] for c in collected],
        "pooled": one(collected),
        "bands": bands(Table(collected, "radarbench", q), n_boot),
        "bands_board": bands(Table(collected, "board"), n_boot),
        "ti_style": summary(Table(collected, "ti_style"), None, n_boot),
        "equal_false_points_against_ti_style": equal_false_points(collected, "radarbench", "ti_style", n_boot),
        "ti_style_reproduces_board": agreement(collected, n_boot),
        "each": {
            c["seq"]: {
                **one([c]),
                "rig_speed_5_50_95": [float(v) for v in np.percentile(c["speed"], [5, 50, 95])],
                "ti_style_reproduces_board": agreement([c], n_boot),
            }
            for c in collected
        },
    }
    return out


def judge(result: dict, rules: dict | None = None) -> list[tuple[str, bool, float, float]]:
    """``(rule, passed, measured, limit)`` for every rule of the bar."""
    r = rules or bar()["rules"]
    verdict = Verdict()
    high = verdict.at_most

    def low(name, value, limit):
        verdict.at_least(name, value, limit, strict=limit == 0)  # "better than nothing" must be more than nothing

    p, c = r["pooled"], result["pooled"]["candidate"]
    low("pooled: supported share, low", c["support"]["ci"][0], p["support_low"])
    low("pooled: supported minus chance, low", c["support_minus_chance"]["ci"][0], p["support_minus_chance_low"])
    high("pooled: |speed error| median, high", c["velocity_median_abs"]["ci"][1], p["velocity_median_abs_high"])
    low(
        "pooled: speed within 0.1 m/s minus chance, low",
        c["velocity_ok_minus_chance"]["ci"][0],
        p["velocity_ok_minus_chance_low"],
    )
    los = c["range_los"]
    high("pooled: |range bias|", abs(los["signed_median_m"]), p["range_bias_abs"])
    high("pooled: |range error| median, high", los["median_abs_m"]["ci"][1], p["range_median_abs_high"])
    low(
        "pooled: range within 0.2 m minus chance, low",
        los["within_0.2m"]["ci"][0] - los["chance"],
        p["range_within_minus_chance_low"],
    )
    for h in ("height_up", "height_down"):
        low(f"pooled: {h} surface there, low", c[h]["measured"]["ci"][0], p["height_measured_low"])
        low(f"pooled: {h} minus mirrored, low", c[h]["minus_mirrored"]["ci"][0], p["height_minus_mirrored_low"])
        low(f"pooled: {h} minus level, low", c[h]["minus_level"]["ci"][0], p["height_minus_level_low"])
        low(
            f"pooled: {h} speed minus mirrored, low",
            c[h]["speed_ok_minus_mirrored"]["ci"][0],
            p["height_speed_minus_mirrored_low"],
        )
    low("pooled: side minus mirrored, low", c["side"]["minus_mirrored"]["ci"][0], p["side_minus_mirrored_low"])
    low(
        "pooled: side speed minus mirrored, low",
        c["side"]["speed_ok_minus_mirrored"]["ci"][0],
        p["side_speed_minus_mirrored_low"],
    )
    e = r["each_recording"]
    for seq, v in result["each"].items():
        c = v["candidate"]
        low(f"{seq}: supported share", c["support"]["value"], e["support"])
        low(f"{seq}: supported minus chance, low", c["support_minus_chance"]["ci"][0], e["support_minus_chance_low"])
        high(f"{seq}: |speed error| median, high", c["velocity_median_abs"]["ci"][1], e["velocity_median_abs_high"])
        low(
            f"{seq}: speed within 0.1 m/s minus chance, low",
            c["velocity_ok_minus_chance"]["ci"][0],
            e["velocity_ok_minus_chance_low"],
        )
        for h in ("height_up", "height_down"):
            low(f"{seq}: {h} minus mirrored, low", c[h]["minus_mirrored"]["ci"][0], e["height_minus_mirrored_low"])
        low(f"{seq}: side minus mirrored, low", c["side"]["minus_mirrored"]["ci"][0], e["side_minus_mirrored_low"])
    b = r["each_band"]
    for name, v in result["bands"].items():
        if v["points"] < b["min_points"]:
            continue
        low(f"{name}: supported minus chance, low", v["support_minus_chance"]["ci"][0], b["support_minus_chance_low"])
        high(f"{name}: |speed error| median, high", v["velocity_median_abs"]["ci"][1], b["velocity_median_abs_high"])
        low(
            f"{name}: speed within 0.1 m/s minus chance, low",
            v["velocity_ok_minus_chance"]["ci"][0],
            b["velocity_ok_minus_chance_low"],
        )
    a = r["against_the_board"]
    t = result["ti_style_reproduces_board"]
    low("TI-style chain finds the board's cells, low", t["board_cells_found"]["ci"][0], a["ti_style_cells_low"])
    low("TI-style chain finds the board's points, low", t["board_points_found"]["ci"][0], a["ti_style_points_low"])
    low(
        "board has the TI-style chain's points, low",
        t["ours_found_on_uncapped_frames"]["ci"][0],
        a["ti_style_reverse_low"],
    )
    for name, v, end in [("pooled", result["pooled"]["against_board"], True)] + [
        (s, x["against_board"], False) for s, x in result["each"].items()
    ]:
        d, q, m = (
            v[k] for k in ("unsupported_share_difference", "supported_cells_ratio", "velocity_median_difference")
        )
        high(
            f"{name}: unsupported share minus the board's",
            d["ci"][1] if end else d["value"],
            a["unsupported_share_difference_high"],
        )
        low(
            f"{name}: supported cells over the board's",
            q["ci"][0] if end else q["value"],
            a["supported_cells_ratio_low"],
        )
        high(
            f"{name}: |speed error| median minus the board's",
            m["ci"][1] if end else m["value"],
            a["velocity_median_difference_high"],
        )
    low(
        "equal false points: supported cells over the TI-style chain's, low",
        result["equal_false_points_against_ti_style"]["supported_cells_ratio"]["ci"][0],
        a["equal_false_cells_ratio_low"],
    )
    return verdict.rules


# ---------------------------------------------------------------- round 2 (docs, section 19)

BAR2_FILE = "tests/evidence/points3d/bar2.json"


def evaluate_round2(paths: list, n_boot: int = N_BOOT, make=None, empty_frames_count: bool = False) -> dict:
    """Every number of the second bar for some recordings: round 1's, plus heights by fitted speed, uncut range
    errors and the distances of the literature. The mount is first fitted again from the board's points; if it is
    more than 3 deg from the tuning value, the fitted one is used for that recording, as the first bar says."""
    checks = prechecks(paths)
    use = []
    for p in paths:
        v = checks[Path(p).stem]
        use.append(
            ALIGNMENT
            if v["tuning_alignment_kept"]
            else Alignment(ALIGNMENT.delay_s, v["fitted_yaw_deg"], v["fitted_pitch_deg"], 0.0)
        )
    recs = [Recording(p, alignment=a) for p, a in zip(paths, use)]
    c = [collect(p, make, alignment=a, rec_index=i) for i, (p, a) in enumerate(zip(paths, use))]
    out = evaluate(c, n_boot)
    out["heights_by_fitted_speed"] = {
        "pooled": heights_by_fitted_speed(recs, c, n_boot=n_boot),
        "board": heights_by_fitted_speed(recs, c, "board", n_boot=n_boot),
        "each": {r.seq: heights_by_fitted_speed([r], [x], n_boot=n_boot) for r, x in zip(recs, c)},
    }
    out["range_error_medians"] = range_error_medians(c, n_boot)
    out["distances"] = distance_summary(
        [
            cloud_distances(p, make, rec_index=i, alignment=a, empty_frames_count=empty_frames_count)
            for i, (p, a) in enumerate(zip(paths, use))
        ],
        n_boot,
    )
    out["prechecks"] = checks
    return out


def judge_round2(result: dict, bar2: dict | None = None) -> list[tuple[str, bool, float, float]]:
    """Round 1's rules, without its two speed checks of heights by poses, plus the second bar's own."""
    b = bar2 or bar(BAR2_FILE)
    r = b["added_rules"]
    first = bar()["rules"]
    for group, limits in b.get("tightened_rules", {}).items():
        first[group].update(limits)
    kept = Verdict()
    kept.rules = [rule for rule in judge(result, first) if rule[0] not in b["dropped_rules"]]
    low, high = kept.at_least, kept.at_most

    h = result["heights_by_fitted_speed"]
    for side in ("up", "down"):
        low(
            f"pooled: heights {side} by fitted speed, low",
            h["pooled"][side]["share"]["ci"][0],
            r["height_speed_share_low"],
        )
        for seq, v in h["each"].items():
            if v[side]["blocks"] >= r["height_speed_min_blocks"]:
                low(f"{seq}: heights {side} by fitted speed", v[side]["share"]["value"], r["height_speed_share_each"])
    low(
        "pooled: sign of the fitted vertical speed, low",
        h["pooled"]["vertical_sign"]["share"]["ci"][0],
        r["vertical_sign_low"],
    )
    e = result["range_error_medians"]
    high(
        "pooled: range error median, no cut, minus the board's",
        e["radarbench"]["all"]["value"] - e["board"]["all"]["value"],
        r["range_median_all_minus_board"],
    )
    d = result["distances"]["candidate_over_board"]
    high("pooled: Chamfer distance over the board's, high", d["chamfer_m"]["ci"][1], r["chamfer_over_board_high"])
    low("pooled: F-score at 0.3 m over the board's, low", d["f_score_0.3m"]["ci"][0], r["f_score_over_board_low"])
    for seq, v in result["prechecks"].items():
        low(f"{seq}: board frame found again", v["board_lag_share"][str(BOARD_LAG)], 0.9)
    return kept.rules


# ---------------------------------------------------------------- round 3 (docs, section 21)

BAR3_FILE = "tests/evidence/points3d/bar3.json"


def chains_round3(wf=None) -> dict:
    """As :func:`chains`, for :data:`radarbench.points3d.TWO_CHECKS`. The last column is made so that the usual limit
    on it picks exactly the points that pass both checks: the limit plus the smaller of the two margins. That margin
    can be swept like Q before."""
    from dataclasses import replace

    from radarbench.points3d import ONE_LIMIT, TWO_CHECKS, points_3d

    wf = wf or waveform()
    low, limit = replace(ONE_LIMIT, min_quality_db=0.0), candidate_quality_db()

    def candidate(raw):
        res = points_3d(raw, wf, low)
        snr = np.asarray(res.cloud.snr_db, float)
        margin = np.minimum(snr - TWO_CHECKS.min_snr_db, np.asarray(res.quality_db) - snr - TWO_CHECKS.min_fit_db)
        return rows(res.cloud, limit + margin)

    return {"radarbench": candidate, "ti_style": chains(wf)["ti_style"]}


def evaluate_round3(paths: list, n_boot: int = N_BOOT) -> dict:
    """:func:`evaluate_round2` for the two separate checks, with frames that hold no point counted."""
    return evaluate_round2(paths, n_boot, chains_round3(), True)


def judge_round3(result: dict) -> list[tuple[str, bool, float, float]]:
    return judge_round2(result, bar(BAR3_FILE))
