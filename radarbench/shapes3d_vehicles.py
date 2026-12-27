"""A car and a small drone for :mod:`radarbench.shapes3d`, built from published dimensions.

These are stand-ins with the right size, layout and materials, not copies of anyone's design files. The
outlines come from the makers' published figures and drawings. What nobody publishes (how much a door
bulges, what stands behind a bumper) is an estimate, marked "estimate" below.

car : a mid-size electric crossover with the dimensions of a Tesla Model Y (2025 on).
quadcopter : a folding camera drone of about 1.2 kg, with dimensions from a maker's public manual.

Sources: Tesla Model Y owner's manual (dimensions, wheels and tyres) and 2025 rescue sheet (side and top
view); a drone maker's public specifications, manual drawings and propeller page. The car is named only to say
where the numbers come from; there is no connection with its maker.
"""

from __future__ import annotations

import math

import numpy as np

from .shapes3d import Mesh, Shape, _attitude, box, cylinder

GLASS = 6.31 - 0.28j  # ITU-R P.2040 model for glass near 77 GHz
BUMPER = 2.6 - 0.01j  # polypropylene
SHELL = 2.8 - 0.02j  # drone shell and blades: plastic, exact grade not published (estimate)
RUBBER = 4.0 - 0.6j  # estimate


def _smooth(x, xp, yp):
    """A smooth curve through points that never swings past them (monotone cubic, Fritsch and Carlson 1980)."""
    xp, yp, x = np.asarray(xp, float), np.asarray(yp, float), np.clip(np.asarray(x, float), xp[0], xp[-1])
    h, s = np.diff(xp), np.diff(yp) / np.diff(xp)
    m = np.zeros(len(xp))
    same = s[:-1] * s[1:] > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m[1:-1] = np.where(same, (w1 + w2) / (w1 / s[:-1] + w2 / s[1:]), 0.0)
    m[0], m[-1] = s[0], s[-1]
    i = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(h) - 1)
    t = (x - xp[i]) / h[i]
    return (
        (1 + 2 * t) * (1 - t) ** 2 * yp[i]
        + t * (1 - t) ** 2 * h[i] * m[i]
        + t * t * (3 - 2 * t) * yp[i + 1]
        + t * t * (t - 1) * h[i] * m[i + 1]
    )


def _skin(points) -> Mesh:
    """A surface through a grid of points (rows, columns, 3)."""
    p = np.asarray(points, float)
    a = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4)
    return Mesh(p.reshape(-1, 3), np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))


def _part(mesh: Mesh, keep) -> Mesh:
    used, faces = np.unique(mesh.faces[keep], return_inverse=True)
    return Mesh(mesh.vertices[used], faces.reshape(-1, 3))


def _lathe(radius, offset, n: int) -> Mesh:
    """A profile turned round the x axis."""
    a = np.linspace(0, 2 * np.pi, n + 1)
    r, x = np.asarray(radius, float)[:, None], np.asarray(offset, float)[:, None]
    return _skin(np.stack([x + 0 * a, r * np.cos(a), r * np.sin(a)], -1))


# ---------------------------------------------------------------------------------------------
# car (metres; "back" is the distance behind the foremost point, z the height above the road)
# ---------------------------------------------------------------------------------------------
_LENGTH, _TRACK, _AXLES, _TYRE = 4.790, 1.636, (0.889, 3.779), (0.356, 0.255)
# top of the car along its middle, and the lower edge
_TOP = [
    (0.0, 0.44),
    (0.012, 0.58),
    (0.03, 0.68),
    (0.08, 0.75),
    (0.33, 0.88),
    (0.69, 0.99),
    (1.14, 1.10),
    (1.21, 1.115),
    (1.66, 1.36),
    (2.15, 1.55),
    (2.77, 1.624),
    (3.70, 1.50),
    (4.54, 1.26),
    (4.70, 1.23),
    (4.73, 1.00),
    (4.755, 0.72),
    (4.79, 0.61),
]
_LOW = [(0.0, 0.44), (0.012, 0.27), (0.06, 0.23), (0.60, 0.19), (2.30, 0.167), (4.27, 0.21), (4.72, 0.31), (4.79, 0.61)]
# half-width seen from above: rounded corners from the top view; the slight bow along the doors is an estimate
_PLAN = [
    (0.0, 0.0),
    (0.01, 0.27),
    (0.03, 0.40),
    (0.06, 0.53),
    (0.13, 0.66),
    (0.20, 0.74),
    (0.28, 0.82),
    (0.37, 0.88),
    (0.48, 0.915),
    (0.89, 0.935),
    (1.60, 0.948),
    (2.40, 0.952),
    (3.20, 0.948),
    (3.78, 0.935),
    (4.14, 0.915),
    (4.29, 0.89),
    (4.48, 0.82),
    (4.58, 0.74),
    (4.65, 0.66),
    (4.71, 0.53),
    (4.75, 0.40),
    (4.77, 0.27),
    (4.79, 0.0),
]
# half-width by height, as a share of that: sill, door, belt line, side glass leaning in, roof edge
_SIDE = [
    (0.16, 0.955),
    (0.35, 0.985),
    (0.62, 1.0),
    (0.85, 0.985),
    (1.02, 0.935),
    (1.11, 0.885),
    (1.33, 0.815),
    (1.55, 0.735),
    (1.63, 0.70),
]
_CROWN = [
    (0.0, 0.0),
    (0.03, 0.03),
    (0.33, 0.07),
    (1.14, 0.07),
    (2.15, 0.08),
    (3.70, 0.08),
    (4.54, 0.05),
    (4.72, 0.03),
    (4.79, 0.0),
]


def _xy(table):
    return np.array(table).T


def _car_parts(detail: float):
    """Meshes with x across, y back from the nose, z up from the road."""
    # stations: close together where the ends curve round, further apart along the doors
    u = np.linspace(0, 1, math.ceil(1.9 / detail))
    end = 0.6 * u**2
    middle = np.linspace(0.6, _LENGTH - 0.6, math.ceil((_LENGTH - 1.2) / detail) + 1)[1:-1]
    back = np.r_[end, middle, (_LENGTH - end)[::-1]]
    top, low = _smooth(back, *_xy(_TOP)), _smooth(back, *_xy(_LOW))
    plan, crown = _smooth(back, *_xy(_PLAN)), _smooth(back, *_xy(_CROWN))
    nz, nx = math.ceil(1.3 / detail), math.ceil(1.0 / detail)
    v, w = np.linspace(0, 1, nz + 1), np.linspace(0, 1, nx + 1)[1:]
    shoulder = np.maximum(top - crown, low)
    z = low[:, None] + (shoulder - low)[:, None] * v
    y = plan[:, None] * _smooth(z, *_xy(_SIDE))
    edge = y[:, -1:]
    half = np.stack(
        [
            np.c_[y, edge * (1 - w)],
            np.repeat(back[:, None], nz + nx + 1, 1),
            np.c_[z, shoulder[:, None] + (top - shoulder)[:, None] * (1 - (1 - w) ** 2)],
        ],
        -1,
    )
    skin = _skin(half)
    c = skin.vertices[skin.faces].mean(1)
    onside = np.tile(np.repeat(np.arange(nz + nx)[None], len(back) - 1, 0).ravel() < nz, 2)
    wheel = np.zeros(len(c), bool)
    for a in _AXLES:
        wheel |= (np.hypot(c[:, 1] - a, c[:, 2] - _TYRE[0]) < 0.40) & onside
    bumper = ((c[:, 1] < 0.50) & (c[:, 2] < 0.70)) | ((c[:, 1] > _LENGTH - 0.45) & (c[:, 2] < 0.72))
    glass = np.where(onside, (c[:, 2] > 1.12) & (c[:, 1] > 1.45) & (c[:, 1] < 4.15), (c[:, 1] > 1.21) & (c[:, 1] < 4.54))
    other = lambda m: m.moved(scale=(-1, 1, 1))  # noqa: E731
    both = lambda m: m + other(m)  # noqa: E731
    metal = both(_part(skin, ~wheel & ~bumper & ~glass))
    floor = _skin(np.stack([np.stack([s * y[:, 0], back, low], -1) for s in (-1, 1)], 1)[(back > 0.5) & (back < _LENGTH - 0.45)])
    parts = {"body": metal + floor, "glass": both(_part(skin, glass)), "bumpers": both(_part(skin, bumper & ~wheel))}
    # behind the bumpers (estimates): a curved metal beam 0.10 m behind the skin, and what fills the space behind it
    across = np.linspace(-1, 1, math.ceil(1.6 / detail) + 1)
    beam, fill = [], []
    for front in (True, False):
        place = (lambda q: q) if front else (lambda q: _LENGTH - q)
        x = 0.6 * across
        beam.append(
            _skin(np.stack([np.stack([x, place(0.10 + 0.10 * (x / 0.6) ** 2), np.full_like(x, h)], -1) for h in (0.45, 0.55)]))
        )
        x = 0.80 * across
        h = np.linspace(0.25, 0.70, math.ceil(0.45 / detail) + 1)
        fill.append(
            _skin(
                [
                    np.stack([x, place(0.42 + 0.06 * (x / 0.8) ** 2 + 0.02 * ((k - 0.47) / 0.22) ** 2), np.full_like(x, k)], -1)
                    for k in h
                ]
            )
        )
    parts["beams"], parts["behind bumpers"] = beam[0] + beam[1], fill[0] + fill[1]
    n = max(48, math.ceil(2 * math.pi * _TYRE[0] / detail * 1.5))
    r, wd = _TYRE
    # a dished rim, a rounded side wall and the tread; offsets measured inward from the outer face
    rim = _lathe([0.0, 0.10, 0.18, 0.235], [0.055, 0.045, 0.025, 0.010], n)
    tyre = _lathe(
        [0.235, 0.262, 0.290, 0.318, 0.340, 0.351, r, r, 0.340, 0.235],
        [0.010, 0.003, 0.0, 0.004, 0.014, 0.030, 0.055, wd - 0.055, wd - 0.014, wd - 0.010],
        n,
    )
    parts["rims"], parts["tyres"], parts["wheel arches"] = None, None, None
    for a in _AXLES:
        at = (-(_TRACK + wd) / 2, a, r)
        liner = _skin(
            [
                [(-0.55 - 0.02 * math.sin(math.pi * k / 6), a + q, 0.18 + 0.55 * k / 6) for q in np.linspace(-0.42, 0.42, 9)]
                for k in range(7)
            ]
        )
        for name, m in (("rims", rim.moved(at)), ("tyres", tyre.moved(at)), ("wheel arches", liner)):
            parts[name] = both(m) if parts[name] is None else parts[name] + both(m)
    return parts


_CARS: dict = {}


def car(position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, detail: float = 0.05) -> list[Shape]:
    """A crossover car (4.79 x 1.92 x 1.62 m) as a list of :class:`~radarbench.shapes3d.Shape`: ``Shapes(car(...))``.

    position : of the point on the road under the car's middle. With a radar 0.5 m above the road, z is -0.5.
    yaw_deg : 0 has the nose toward the radar, 90 shows its right side, 180 its back (seen from above, the car
        turns anticlockwise).
    detail : size of the flat pieces, m. Curved panels need small ones at short wavelengths: 0.05 suits 77 GHz.

    Metal body, glass, thin plastic bumpers with a metal beam behind them, tyres and dished rims. The wheels do
    not turn, and mirrors, lamps, door gaps and spokes are left out.
    """
    if detail not in _CARS:
        _CARS[detail] = {k: m.moved((0, -_LENGTH / 2, 0)) for k, m in _car_parts(detail).items()}
    looks = {
        "body": {},
        "glass": {"permittivity": GLASS},
        "bumpers": {"permittivity": BUMPER, "thickness": 0.003},
        "beams": {},
        "behind bumpers": {"reflection": 0.3},
        "rims": {},
        "tyres": {"permittivity": RUBBER},
        "wheel arches": {"reflection": 0.2},
    }
    return [Shape(m, position, velocity, yaw_deg=yaw_deg, label=k, **looks[k]) for k, m in _CARS[detail].items()]


# ---------------------------------------------------------------------------------------------
# quadcopter (metres; y back from the middle of the shell, z up from the tips of the front legs)
# ---------------------------------------------------------------------------------------------
_MIDDLE = 0.0785  # height of the drone's middle above its feet
_MOTORS = [(-0.1805, -0.0985, 0.080), (0.1805, -0.0985, 0.080), (0.1575, 0.1805, 0.070), (-0.1575, 0.1805, 0.070)]  # rotor hubs
_BLADE = [
    (0.012, 0.012),
    (0.030, 0.024),
    (0.040, 0.027),
    (0.055, 0.027),
    (0.096, 0.023),
    (0.123, 0.015),
    (0.1372, 0.010),
]  # radius, width


def _propeller(way: int, pitch: float = 0.145) -> Mesh:
    """Two twisted blades. A propeller of pitch P moves forward P per turn, so at radius r it is tilted by atan(P / 2 pi r)."""
    r = np.linspace(_BLADE[0][0], _BLADE[-1][0], 14)
    c = np.interp(r, *_xy(_BLADE)) / 2
    # near the hub real blades stop twisting; the 25 degrees there are an estimate
    tilt = way * np.minimum(np.arctan(pitch / (2 * np.pi * r)), math.radians(25))
    rows = [np.stack([r, s * c * np.cos(tilt), s * c * np.sin(tilt)], -1) for s in (-1, 1)]
    one = _skin(rows)
    return one + one.moved(yaw_deg=180)


def quadcopter(
    position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, tilt_deg: float = 0.0, rpm: float = 3750.0
) -> list[Shape]:
    """A folding camera drone (439 mm between opposite motors, 10.8 inch propellers) as a list of
    :class:`~radarbench.shapes3d.Shape`: ``Shapes(quadcopter(...))``.

    position : of its middle. yaw_deg : 0 has the camera toward the radar (seen from above, it turns anticlockwise).
    tilt_deg : nose down, about 9 degrees at 10 m/s and 20 at 15 m/s.
    rpm : propeller speed. 3750 is an estimate for hovering, from its weight: each propeller must lift 3 N, and
        thrust = 0.11 x air density x (turns per second)^2 x diameter^4. The four differ by a few per cent, as they
        do in flight.

    Thin plastic shell, arms, legs and blades; metal battery, camera and motors. The electronics inside are not published
    and left out.
    """
    a = _attitude(yaw_deg, tilt_deg, 0.0)
    y = np.linspace(-0.1175, 0.1175, 13)
    t = np.linspace(0, 2 * np.pi, 33)
    size = np.sqrt(np.clip(1 - (np.abs(y) / 0.1176) ** 6, 0, 1))  # a box with rounded ends
    oval = lambda c: np.sign(c) * np.abs(c) ** 0.55  # noqa: E731  (between an ellipse and a rectangle)
    wide, high = np.interp(y, (-0.1175, 0.1175), (0.043, 0.0375)) * size, 0.0475 * size
    shell = _skin(np.stack([wide[:, None] * oval(np.cos(t)), y[:, None] + 0 * t, 0.0785 + high[:, None] * oval(np.sin(t))], -1))
    arms = legs = motors = None
    for k, (x, back, z) in enumerate(_MOTORS):
        root, width = (
            np.array([math.copysign(0.036, x), 0.06 if k > 1 else -0.07, 0.055 if k > 1 else 0.070]),
            0.014 if k > 1 else 0.012,
        )
        tip = np.array([x, back, z - 0.029])
        d = tip - root
        turn = math.degrees(math.atan2(d[1], d[0]))
        arm = box(float(np.linalg.norm(d)), width, 0.014).moved(tuple((root + tip) / 2), yaw_deg=turn)
        foot = 0.010 if k > 1 else 0.0
        leg = cylinder(0.007, z - 0.036 - foot, tolerance=5e-4).moved((x, back, (z - 0.036 + foot) / 2))
        motor = cylinder(0.014, 0.022).moved((x, back, z - 0.018))
        arms, legs, motors = (m if old is None else old + m for m, old in ((arm, arms), (leg, legs), (motor, motors)))
    camera = box(0.082, 0.065, 0.065).moved((0, -0.085, 0.0525))
    battery = box(0.0606, 0.1455, 0.0463).moved((0, 0.1175 - 0.0728, 0.088))
    antenna = cylinder(0.019, 0.027, tolerance=5e-4).moved((0, 0.0625, 0.136))
    plastic = dict(permittivity=SHELL, thickness=0.0015)
    pose = dict(position=tuple(position), velocity=tuple(velocity), yaw_deg=yaw_deg, pitch_deg=tilt_deg)
    down = lambda m: m.moved((0, 0, -_MIDDLE))  # noqa: E731
    out = [
        Shape(down(shell + arms + legs + antenna), label="shell", **plastic, **pose),
        Shape(down(battery + motors), label="battery and motors", **pose),
        Shape(down(camera), label="camera", **pose),
    ]
    for k, hub in enumerate(_MOTORS):
        way = (-1) ** k
        place = np.asarray(position, float) + a @ (np.array(hub) - (0, 0, _MIDDLE))
        out.append(
            Shape(
                _propeller(way),
                label=f"propeller {k + 1}",
                spin_rpm=way * rpm * (1 + 0.02 * (k - 1.5)),
                spin_phase_deg=37.0 * k,
                **plastic,
                **{**pose, "position": tuple(place)},
            )
        )
    return out
