"""The chains under test, and the truth for every point of one frame: lidar surface, speed, height, side."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .recordings import ALIGNMENT, LEVEL_DEG, Alignment, Recording, waveform


def rows(cloud, quality=None) -> np.ndarray:
    """A :class:`~radarbench.PointCloud` as rows (range, radial velocity, x, y, z, quality or SNR)."""
    return np.column_stack(
        [cloud.range, cloud.velocity, cloud.x, cloud.y, cloud.z, cloud.snr_db if quality is None else quality]
    )


SWEEP_FROM_DB = 25.0


def candidate_quality_db() -> float:
    from radarbench.points3d import ONE_LIMIT

    return ONE_LIMIT.min_quality_db


def chains(wf=None) -> dict:
    """``{name: raw -> rows}``: the candidate (its last column is the quality Q; it is run with a low limit so that the
    limit can be applied, or swept, afterwards) and the TI-style chain with the board's settings, without its
    160-point limit."""
    from dataclasses import replace

    from radarbench.pointcloud import PointCloud
    from radarbench.points3d import ONE_LIMIT, points_3d
    from radarbench.ti_style import COLORADAR_BOARD, ti_style_points

    wf = wf or waveform()
    low = replace(ONE_LIMIT, min_quality_db=SWEEP_FROM_DB)
    free = replace(COLORADAR_BOARD, max_points=None)

    def candidate(raw):
        r = points_3d(raw, wf, low)
        return rows(r.cloud, r.quality_db)

    return {
        "radarbench": candidate,
        "ti_style": lambda raw: rows(PointCloud.from_detections(ti_style_points(raw, wf, free).detections)),
    }


# ------------------------------------------------------------------------------------------ scoring one frame

RANGE = (1.0, 12.0)  # m, the ranges scored
GATE = np.array([0.20, 3.0, 6.0])  # m, deg azimuth, deg elevation: "a lidar surface is there"
LIDAR_FOV_DEG = 15.0  # the lidar sees +-16.6 deg; points outside have no single-scan truth
CLAIM_EL = (12.0, 45.0)  # deg from level: "this point claims a height"
CLAIM_AZ = (15.0, 60.0)  # deg from boresight: "this point claims a side"
V_OK = 0.10  # m/s
COLUMNS = (
    "rec",
    "block",
    "frame",
    "r",
    "az",
    "el",
    "q",
    "in_fov",
    "support",
    "support_chance",
    "ev",
    "ev_chance",
    "claim_el",
    "el_map",
    "el_map_mirror",
    "el_map_level",
    "el_v",
    "el_v_mirror",
    "claim_az",
    "az_scan",
    "az_scan_mirror",
    "az_v",
    "az_v_mirror",
    "los",
    "los_chance",
    "cell",
)
_I = {c: i for i, c in enumerate(COLUMNS)}


def polar(p: np.ndarray) -> np.ndarray:
    """(x right, y ahead, z up) -> (range m, azimuth deg, elevation deg)."""
    p = np.atleast_2d(p)
    r = np.linalg.norm(p, axis=1)
    return np.column_stack(
        [
            r,
            np.degrees(np.arctan2(p[:, 0], p[:, 1])),
            np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(r, 1e-9), -1, 1))),
        ]
    )


def direction(az_deg, el_deg) -> np.ndarray:
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def _tree(points):
    from scipy.spatial import cKDTree

    return cKDTree(points / GATE)


def surface_near(tree, q) -> np.ndarray:
    """For polar points q: is there a surface within :data:`GATE` in range, azimuth **and** elevation?"""
    if not len(q):
        return np.zeros(0, bool)
    return np.isfinite(tree.query(q / GATE, p=np.inf, distance_upper_bound=1.0)[0])


def _line_of_sight(polar_scan, q):
    """Radar range minus the lidar's range in the same direction (within 1.5 deg, 2 deg), where the lidar sees one surface
    there (at least 4 returns, 80 % of them within 0.4 m); NaN elsewhere."""
    from scipy.spatial import cKDTree

    out = np.full(len(q), np.nan)
    if not len(q):
        return out
    w = np.array([1.5, 2.0])
    for j, ix in enumerate(cKDTree(polar_scan[:, 1:] / w).query_ball_point(q[:, 1:] / w, 1.0, p=np.inf)):
        if len(ix) >= 4:
            r = np.sort(polar_scan[ix, 0])
            if r[int(0.9 * len(r))] - r[int(0.1 * len(r))] <= 0.4:
                out[j] = q[j, 0] - np.median(r)
    return out


@dataclass
class FrameTruth:
    """Lidar scan and map (polar, radar axes), the radar's velocity, and the same of the frame used for chance."""

    scan: np.ndarray
    scan_tree: object
    map_tree: object
    velocity: np.ndarray
    lidar_elevation: object  # function: radar-axes xyz -> elevation in the lidar's axes


def frame_truth(rec: Recording, k: int) -> FrameTruth:
    def cut(world):
        p = rec.to_radar(world, k)
        return polar(p[(p[:, 1] > 0) & (np.linalg.norm(p, axis=1) < RANGE[1] + 2)])

    scan = cut(rec.scan_world(rec.scan_index(k)))
    m = cut(rec.surface_map)
    m = m[np.unique(np.floor(m / [0.1, 1.5, 2.0]).astype(int), axis=0, return_index=True)[1]]
    arm, mount = rec.radar_mount
    arm_l, mount_l = rec.lidar_mount

    def lidar_elevation(xyz):
        p = mount_l.inv().apply(mount.apply(np.column_stack([xyz[:, 1], -xyz[:, 0], xyz[:, 2]])) + arm - arm_l)
        return polar(np.column_stack([-p[:, 1], p[:, 0], p[:, 2]]))[:, 2]

    return FrameTruth(scan, _tree(scan), _tree(m), rec.radar_velocity(k), lidar_elevation)


def score_points(x: np.ndarray, truth: FrameTruth, other: FrameTruth, rec: int, block: int, frame: int) -> np.ndarray:
    """One row of :data:`COLUMNS` per point of ``x`` inside :data:`RANGE`. ``other`` is the truth of a frame a third of the
    recording away: what the same points would score by luck."""
    x = x[(x[:, 0] >= RANGE[0]) & (x[:, 0] < RANGE[1])]
    n = len(x)
    out = np.full((n, len(COLUMNS)), np.nan)
    if not n:
        return out
    q = polar(x[:, 2:5])
    u = x[:, 2:5] / x[:, :1]

    def put(name, v):
        out[:, _I[name]] = v

    def doppler_ok(unit):
        return np.abs(x[:, 1] + unit @ truth.velocity) < V_OK

    for name, v in (
        ("rec", rec),
        ("block", block),
        ("frame", frame),
        ("r", q[:, 0]),
        ("az", q[:, 1]),
        ("el", q[:, 2]),
        ("q", x[:, 5]),
    ):
        put(name, v)
    fov = np.abs(truth.lidar_elevation(x[:, 2:5])) < LIDAR_FOV_DEG
    put("in_fov", fov)
    put("support", surface_near(truth.scan_tree, q))
    put("support_chance", surface_near(other.scan_tree, q))
    put("ev", x[:, 1] + u @ truth.velocity)
    put("ev_chance", x[:, 1] + u @ other.velocity)
    # height: is the surface where the point says, or where it would be mirrored about the level direction, or level?
    off = q[:, 2] - LEVEL_DEG
    put("claim_el", np.where((np.abs(off) >= CLAIM_EL[0]) & (np.abs(off) < CLAIM_EL[1]), np.sign(off), 0))
    mirror, level = q.copy(), q.copy()
    mirror[:, 2], level[:, 2] = 2 * LEVEL_DEG - q[:, 2], LEVEL_DEG
    for name, p in (("el_map", q), ("el_map_mirror", mirror), ("el_map_level", level)):
        put(name, surface_near(truth.map_tree, p))
    put("el_v", doppler_ok(u))
    put("el_v_mirror", doppler_ok(direction(mirror[:, 1], mirror[:, 2])))
    # side: the same with the azimuth mirrored about boresight
    put("claim_az", fov & (np.abs(q[:, 1]) >= CLAIM_AZ[0]) & (np.abs(q[:, 1]) < CLAIM_AZ[1]))
    side = q * [1, -1, 1]
    put("az_scan", surface_near(truth.scan_tree, q))
    put("az_scan_mirror", surface_near(truth.scan_tree, side))
    put("az_v", doppler_ok(u))
    put("az_v_mirror", doppler_ok(u * [-1, 1, 1]))
    los = np.full((n, 2), np.nan)
    los[fov, 0], los[fov, 1] = _line_of_sight(truth.scan, q[fov]), _line_of_sight(other.scan, q[fov])
    put("los", los[:, 0])
    put("los_chance", los[:, 1])
    c = np.floor(np.column_stack([q[:, 0] / 0.25, u[:, 0] * 8 + 8, u[:, 2] * 4 + 4])).astype(int)
    put("cell", c[:, 0] * 10000 + c[:, 1] * 100 + c[:, 2])
    return out


def collect(path, make=None, alignment: Alignment = ALIGNMENT, rec_index: int = 0, rule=None, every: int = 1) -> dict:
    """Run every chain on every chosen frame of one recording (or on every ``every``-th block) and score it.

    Returns ``{"seq", "frames", "points": {chain: rows of COLUMNS}, "board": agreement per frame}``. The chain
    ``"board"`` is the TI board's own cloud.
    """
    rec = Recording(path, alignment=alignment, rule=rule)
    make = make or chains()
    frames = [f for f in rec.frames if f[0] % every == 0]
    truths = [frame_truth(rec, k) for _, k in frames]
    points: dict = {"board": []}
    agree = []
    for i, (b, k) in enumerate(frames):
        raw = rec.raw(k)
        board = rec.board(k)
        clouds = {"board": np.zeros((0, 6)) if board is None else board, **{n: f(raw) for n, f in make.items()}}
        other = truths[(i + len(frames) // 3) % len(frames)]
        for n, x in clouds.items():
            points.setdefault(n, []).append(score_points(x, truths[i], other, rec_index, b, i))
        if "ti_style" in clouds and board is not None:
            old = rec.board(frames[(i + len(frames) // 3) % len(frames)][1])
            agree.append((rec_index, b, i, *board_agreement(board, clouds["ti_style"], old)))
    return {
        "seq": rec.seq,
        "rec": rec_index,
        "frames": [(b, i) for i, (b, _) in enumerate(frames)],
        "speed": [float(np.linalg.norm(t.velocity)) for t in truths],
        "points": {n: np.concatenate(v) for n, v in points.items()},
        "board": np.array(agree, float),
    }


# --------------------------------------------------------------------- the board's list beside the TI-style chain

BOARD_BIN_M, BOARD_BIN_MPS, BOARD_POINTS = 0.125008, 0.03902, 160


def _bins(x, dr, dv, spacing):
    """Range bin, Doppler bin and (unrounded) angle-FFT bin of each point; ``spacing`` = antenna spacing in wavelengths."""
    return np.column_stack([np.round(x[:, 0] / dr), np.round(x[:, 1] / dv), 64 * spacing * x[:, 2] / x[:, 0]])


def _matched(a, b, angle_bins):
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    d = np.abs(a[:, None] - b[None])
    d[..., 1] = np.minimum(d[..., 1], 128 - d[..., 1])
    d[..., 2] = np.minimum(d[..., 2], 64 - d[..., 2])
    return ((d[..., 0] < 0.5) & (d[..., 1] < 0.5) & (d[..., 2] <= angle_bins)).any(axis=1)


def board_agreement(board, ours, other) -> tuple:
    """``(board points, of them with our cell, with our cell and angle, by chance; our points, with the board's cell and
    angle; capped)``. The board turns bins into metres and m/s with its own constants (half a wavelength of antenna
    spacing, 77 GHz), so bins are compared, not metres; one angle bin of difference is allowed."""
    wf = waveform()
    dv = wf.velocity_axis(None)
    b = _bins(board, BOARD_BIN_M, BOARD_BIN_MPS, 0.5)
    o = _bins(
        ours[ours[:, 0] < 102.5 * BOARD_BIN_M],
        wf.range_axis(None)[1],
        dv[1] - dv[0],
        wf.element_spacing / wf.wavelength,
    )
    c = _bins(other, BOARD_BIN_M, BOARD_BIN_MPS, 0.5) if other is not None else b[:0]
    return (
        len(b),
        _matched(b, o, 99).sum(),
        _matched(b, o, 1.5).sum(),
        _matched(b, c, 1.5).sum(),
        len(o),
        _matched(o, b, 1.5).sum(),
        len(b) >= BOARD_POINTS - 1,
    )


def board_lag(rec: Recording, lags=range(5), step: int = 3) -> dict:
    """Share of the board's points beyond 1 m that sit on a Doppler peak of the raw frame, per lag in frames: near 1 at
    the lag where samples and points belong together, about 1/4 elsewhere."""
    from radarbench.processing import doppler_process

    wf = waveform()
    va = wf.velocity_axis(None)
    out = {lag: [] for lag in lags}
    for _, k in rec.frames[::step]:
        rd = doppler_process(wf.range_compress(wf.to_virtual(rec.raw(k)), "blackman", None), "hann")
        s = np.sum(np.log2(np.maximum(np.abs(rd), 1e-300)), axis=0)
        peak = (s >= np.roll(s, 1, 0)) & (s >= np.roll(s, -1, 0))
        for lag in lags:
            b = rec.board(k, lag)
            if b is None:
                continue
            b = b[(b[:, 0] > 1) & (b[:, 0] < 15)]
            d = np.round(b[:, 1] / BOARD_BIN_MPS).astype(int) - int(round(va[0] / (va[1] - va[0])))
            out[lag].append(peak[d % len(va), np.round(b[:, 0] / BOARD_BIN_M).astype(int)])
    return {lag: float(np.mean(np.concatenate(v))) if v else float("nan") for lag, v in out.items()}


def fit_alignment(rec: Recording, start: Alignment = ALIGNMENT, step: int = 3) -> tuple[Alignment, float]:
    """Yaw and pitch of the mount from the **board's** points against the lidar (never from RadarBench's points):
    maximise the mean of ``exp(-d^2 / (2 (0.1 m)^2))``, d = distance to the nearest lidar return. Also the score."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    arm, mount = rec._transform("single_chip")
    items = []
    for _, k in rec.frames[::step]:
        b = rec.board(k)
        if b is None:
            continue
        b = b[(b[:, 0] > 1.2) & (b[:, 0] < 10)]
        pos, rot = rec.pose(rec.adc_t[k] + start.delay_s)
        items.append(
            (np.column_stack([b[:, 3], -b[:, 2], b[:, 4]]), pos, rot, cKDTree(rec.scan_world(rec.scan_index(k))))
        )

    def cost(p):
        m = mount * Rotation.from_euler("zyx", [p[0], p[1], start.roll_deg], degrees=True)
        d = np.concatenate([t.query(rot.apply(m.apply(x) + arm) + pos)[0] for x, pos, rot, t in items])
        return -float(np.mean(np.exp(-0.5 * (d / 0.1) ** 2)))

    z = np.array([start.yaw_deg, start.pitch_deg])
    o = minimize(
        cost,
        z,
        method="Nelder-Mead",
        options={"initial_simplex": np.array([z, z + [5, 0], z + [0, 5]]), "maxiter": 60, "xatol": 0.05, "fatol": 1e-4},
    )
    return Alignment(start.delay_s, float(o.x[0]), float(o.x[1]), start.roll_deg), -float(o.fun)
