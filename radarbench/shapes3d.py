"""Radar echoes from 3-D shapes: plates, corners, cars, drones, buildings, or your own STL/OBJ model.

First principles
----------------
A point target returns one echo. A real object is a surface, and every part of it sends back a small
wave. What the radar hears is the *sum* of those waves. Where they arrive in step they add up to a bright
glint; where they are out of step they cancel. That is why a car twinkles as it turns.

This module works that sum out in three steps:

1. **Shoot rays** (geometric optics). The radar's view of the object is covered with a grid of thin ray
   tubes. Each tube is followed to the first surface it meets, mirrored, and followed again, up to
   ``bounces`` times. Corners need two or three bounces to send a wave straight back. Whatever a tube
   cannot reach is in shadow.
2. **Let every hit radiate** (physical optics). The wave drives a current ``J = 2 n x H`` in a metal
   surface, and that current sends out a new wave. Over one tube's flat footprint the phase changes
   evenly, so its sum has an exact answer (a product of two ``sin(x)/x``). Tubes can therefore be many
   wavelengths wide, which is what makes this fast.
3. **Add everything up with its own path length.** Every hit knows how far its wave travelled, how fast
   that path is changing, and which direction it came back from. Hits that share a range, velocity and
   direction (to a small fraction of what the radar can resolve) are joined, and the result goes to
   RadarBench's simulator as ordinary scatterers. So it works with every waveform and antenna array.

The method is known as *shooting and bouncing rays* (H. Ling, R.-C. Chou and S.-W. Lee, IEEE Trans.
Antennas and Propagation 37(2), 1989) with physical optics at every hit.

    import radarbench as rb
    from radarbench.shapes3d import Shapes, car

    scene = Shapes(car(position=(0, 25, 0), velocity=(0, -5, 0)))
    raw = rb.simulate_frame(radar, [], hardware=hw, effects=[scene])

Axes are RadarBench's: x right, y straight ahead, z up, metres, with the radar at (0, 0, 0). Rays leave
from and return to that one point; each antenna element then gets its own path difference. Positions are
always as seen from the radar, so for a moving radar give velocities relative to it (``platform=`` is refused).
The radar hears equally well in every direction, also behind it, unless a ``scan`` gives it a beam.

Sharp metal edges add a wave of their own, worked out in :mod:`radarbench._edges`.

What it leaves out: waves that travel from edge to edge or creep round curves, rough surfaces, the inside of
solid plastic or glass, and what a thin sheet takes from the wave that passes through it. Trust it for
objects many wavelengths in size.
"""

from __future__ import annotations

import itertools
import math
import struct
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from . import accel
from ._edges import edge_echo, find_edges
from .budget import RadarHardware, per_sample_snr
from .simulate import Scatterers, Target, _render_scatterers, sample_times
from .waveforms.base import C, Waveform

__all__ = [
    "Ground",
    "Mesh",
    "Shape",
    "Shapes",
    "box",
    "car",
    "corner",
    "cylinder",
    "dihedral",
    "lidar",
    "load_mesh",
    "plate",
    "quadcopter",
    "rcs",
    "sphere",
]

_DT = 1e-6  # s: time step for the speed of a freely moving shape
_OFFSET = 1e-6  # m: a reflected ray starts this far off the surface, so it cannot hit it again
_SIMPLE = 64  # a mesh of no more triangles than this counts as a few flat faces


# ---------------------------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------------------------
@dataclass
class Mesh:
    """A surface made of flat triangles: ``vertices`` (V, 3) in metres and ``faces`` (F, 3) of vertex numbers.

    Both sides of a face reflect, so the order of its corners does not matter.
    """

    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        self._cut = self._sharp = None
        self.vertices = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        if not len(self.faces):
            raise ValueError("a mesh needs at least one triangle")
        if not np.isfinite(self.vertices).all():
            raise ValueError("mesh vertices must be finite numbers")
        if self.faces.min() < 0 or self.faces.max() >= len(self.vertices):
            raise ValueError("a face refers to a vertex that does not exist")

    def moved(self, offset=(0.0, 0.0, 0.0), yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, scale=1.0) -> "Mesh":
        """A copy that is scaled, turned (see :class:`Shape` for the angles), then shifted."""
        r = _attitude(yaw_deg, pitch_deg, roll_deg)
        return Mesh((self.vertices * np.asarray(scale, dtype=float)) @ r.T + np.asarray(offset, dtype=float), self.faces)

    def _patches(self, edge: float) -> np.ndarray:
        """The triangles (N, 3, 3), with any that have a side longer than ``edge`` cut in halves until none has."""
        edge = 2.0 ** (math.floor(4 * math.log2(edge)) / 4)  # few different sizes, so that the result can be kept
        key = (edge, hash(self.vertices.tobytes()), hash(self.faces.tobytes()))  # so that an edited mesh is noticed
        if self._cut is None or self._cut[0] != key:
            left, done = self.vertices[self.faces], []
            # some files list every face twice, once for each side: that is still one surface
            fine = 1e-9 * max(float(np.ptp(left)), 1e-9)
            spot = np.sort(np.unique(np.round(left.reshape(-1, 3) / fine), axis=0, return_inverse=True)[1].reshape(-1, 3), axis=1)
            left = left[np.sort(np.unique(spot, axis=0, return_index=True)[1])]
            while len(left):
                side = np.linalg.norm(left - np.roll(left, -1, axis=1), axis=2)
                long = side.max(1) > edge
                done.append(left[~long])
                left, k = left[long], side[long].argmax(1)
                i = np.arange(len(left))
                a, b, c = left[i, k], left[i, (k + 1) % 3], left[i, (k + 2) % 3]
                m = 0.5 * (a + b)
                left = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
            self._cut = (key, np.concatenate(done))
        return self._cut[1]

    def _edges(self):
        """Its sharp edges, see :func:`radarbench._edges.find_edges`; kept until the mesh is edited."""
        key = (hash(self.vertices.tobytes()), hash(self.faces.tobytes()))
        if self._sharp is None or self._sharp[0] != key:
            self._sharp = (key, find_edges(self))
        return self._sharp[1]

    def __add__(self, other: "Mesh") -> "Mesh":
        return Mesh(np.vstack([self.vertices, other.vertices]), np.vstack([self.faces, other.faces + len(self.vertices)]))

    @property
    def size(self) -> np.ndarray:
        """Length along x, y and z, m."""
        return np.ptp(self.vertices, axis=0)


def plate(width: float, height: float) -> Mesh:
    """A flat rectangle facing the radar (normal along y), centred on its own origin."""
    w, h = width / 2, height / 2
    return Mesh([(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)], [(0, 1, 2), (0, 2, 3)])


def box(width: float, depth: float, height: float) -> Mesh:
    """A closed box, ``width`` along x, ``depth`` along y, ``height`` along z, centred on its own origin."""
    v = [(x * width / 2, y * depth / 2, z * height / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return Mesh(v, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def corner(edge: float, square: bool = False) -> Mesh:
    """A three-sided corner reflector, opening toward the radar, with ``edge`` along each fold.

    Sides are right triangles (``square=False``, the usual kind) or squares.
    """
    o, x, y, z = np.zeros(3), *(edge * np.eye(3))
    v, f = [], []
    for a, b in ((x, y), (y, z), (z, x)):
        n = len(v)
        v += [o, a, a + b, b] if square else [o, a, b]
        f += [(n, n + 1, n + 2), (n, n + 2, n + 3)] if square else [(n, n + 1, n + 2)]
    # turn the diagonal (1, 1, 1) toward the radar, that is, along -y
    d = -np.ones(3) / math.sqrt(3)
    side = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
    return Mesh(np.array(v) @ np.array([side, d, np.cross(side, d)]).T, f)


def dihedral(width: float, height: float) -> Mesh:
    """Two plates (each ``width`` x ``height``) meeting at a right angle on a vertical fold, opening toward the radar."""
    s, h = width / math.sqrt(2), height / 2
    v = [(0, 0, -h), (0, 0, h), (-s, -s, -h), (-s, -s, h), (s, -s, -h), (s, -s, h)]
    return Mesh(v, [(0, 1, 3), (0, 3, 2), (0, 5, 1), (0, 4, 5)])


def _steps(radius: float, tolerance: float) -> int:
    """Flat pieces round a circle so that none is more than ``tolerance`` away from the true curve."""
    return max(12, 4 * math.ceil(math.pi / math.acos(max(0.0, 1 - min(tolerance / radius, 1.0))) / 4))


def cylinder(radius: float, height: float, tolerance: float = 1e-4, caps: bool = True) -> Mesh:
    """An upright cylinder (axis along z), centred on its own origin.

    ``tolerance`` is the largest gap between the flat pieces and the true curve. A 64th of a wavelength
    (0.06 mm at 77 GHz) keeps the echo within about 0.5 dB, a 16th only within about 2 dB.
    """
    n = _steps(radius, tolerance)
    a = 2 * np.pi * np.arange(n) / n
    # radius chosen so that the flat pieces lie half inside and half outside the true circle
    ring = radius * 2 / (1 + math.cos(math.pi / n)) * np.c_[np.cos(a), np.sin(a)]
    h = height / 2
    v = np.vstack([np.c_[ring, np.full(n, -h)], np.c_[ring, np.full(n, h)], [(0, 0, -h), (0, 0, h)]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    f = [np.c_[i, j, j + n], np.c_[i, j + n, i + n]]
    if caps:
        f += [np.c_[np.full(n, 2 * n), j, i], np.c_[np.full(n, 2 * n + 1), i + n, j + n]]
    return Mesh(v, np.vstack(f))


def sphere(radius: float, tolerance: float = 1e-4) -> Mesh:
    """A ball made of nearly equal triangles; ``tolerance`` as for :func:`cylinder`."""
    g = (1 + math.sqrt(5)) / 2
    v = np.array(
        [
            (-1, g, 0),
            (1, g, 0),
            (-1, -g, 0),
            (1, -g, 0),
            (0, -1, g),
            (0, 1, g),
            (0, -1, -g),
            (0, 1, -g),
            (g, 0, -1),
            (g, 0, 1),
            (-g, 0, -1),
            (-g, 0, 1),
        ],
        dtype=float,
    ) / math.hypot(1, g)
    f = np.array(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ]
    )
    # edge s of a triangle on a sphere: its middle lies about s^2 / (6 r) below the surface
    n = max(1, math.ceil(1.0515 * radius / math.sqrt(6 * tolerance * radius)))
    tri = v[f]
    pts, faces = [], []
    grid = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    number = {p: k for k, p in enumerate(grid)}
    small = [(number[i, j], number[i + 1, j], number[i, j + 1]) for i in range(n) for j in range(n - i)]
    small += [(number[i + 1, j], number[i + 1, j + 1], number[i, j + 1]) for i in range(n) for j in range(n - i - 1)]
    w = np.array([(n - i - j, i, j) for i, j in grid]) / n
    for k, t in enumerate(tri):
        pts.append(w @ t)
        faces.append(np.array(small) + k * len(grid))
    p = np.vstack(pts)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    f = np.vstack(faces)
    middle = np.linalg.norm(p[f].mean(1), axis=1).mean()
    return Mesh(p * radius * 2 / (1 + middle), f)


def load_mesh(path, scale: float = 1.0) -> Mesh:
    """Read a model from an ``.stl`` (text or binary) or ``.obj`` file, or, with the ``trimesh`` package installed, from
    ``.ply``, ``.glb``, ``.off`` and others. Use ``scale=0.001`` for models in millimetres."""
    path = Path(path)
    data = path.read_bytes()
    kind = path.suffix.lower()
    if kind == ".obj":
        v, f = [], []
        for line in data.decode("utf-8", "replace").splitlines():
            w = line.split()
            if len(w) >= 4 and w[0] == "v":
                v.append([float(x) for x in w[1:4]])
            elif len(w) >= 4 and w[0] == "f":
                idx = [int(x.split("/")[0]) for x in w[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                f += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
        if not f:
            raise ValueError(f"{path.name}: no faces found")
        mesh = Mesh(v, f)
    elif kind == ".stl":
        n = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
        if len(data) == 84 + 50 * n and n > 0:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
            v = rec["v"].astype(float).reshape(-1, 3)
        else:
            words = [w.split() for w in data.decode("utf-8", "replace").splitlines()]
            v = np.array([[float(x) for x in w[1:4]] for w in words if len(w) >= 4 and w[0].lower() == "vertex"])
            if not len(v) or len(v) % 3:
                raise ValueError(f"{path.name}: not a complete STL file")
        mesh = Mesh(v, np.arange(len(v)).reshape(-1, 3))
    else:
        try:
            import trimesh
        except ImportError:
            raise ValueError(f"{path.name}: .stl and .obj can be read; for other models, pip install trimesh") from None
        m = trimesh.load(path, force="mesh")
        mesh = Mesh(m.vertices, m.faces)
    mesh.vertices *= scale
    return mesh


# ---------------------------------------------------------------------------------------------
# objects that move and turn
# ---------------------------------------------------------------------------------------------
def _turn(axis, angle: float) -> np.ndarray:
    """Rotation matrix: right-handed turn by ``angle`` radians about ``axis``."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c, s, k = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ]
    )


def _attitude(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    return (
        _turn((0, 0, 1), math.radians(yaw_deg))
        @ _turn((1, 0, 0), math.radians(pitch_deg))
        @ _turn((0, 1, 0), math.radians(roll_deg))
    )


@dataclass
class Shape:
    """One solid object in the scene.

    position, velocity : of the mesh's own origin, m and m/s (x right, y ahead, z up), at time zero.
    yaw_deg : turn about the vertical, anticlockwise seen from above. ``pitch_deg`` then tips it about the
        x axis and ``roll_deg`` about the y axis (all right-handed; roll is applied first).
    spin_rpm, spin_axis, spin_phase_deg : steady rotation about an axis through the mesh's own origin, given
        in the mesh's own axes. Rotor blades, wheels, fans.
    permittivity : what it is made of, as in :mod:`radarbench.multipath` (``eps' - j eps''``; about 3 for
        plastic, 5 for concrete, 6 for glass). ``None`` is metal. The part of the wave that goes *into* the
        material is lost: nothing is seen behind or inside it.
    thickness : for thin plastic such as a bumper, a drone's shell or a propeller blade, in metres (needs
        ``permittivity``). The sheet sends back its own echo and lets the rest of the wave through, so what is
        behind it is seen too (without the small loss on the way; bounces between sheets are left out).
    reflection : an extra factor on the wave's amplitude at each bounce, 1 = none.
    motion : a function of time for anything but steady flight. It gets ``t`` in seconds and returns the position, or
        ``(position, (yaw, pitch, roll))`` in degrees; it replaces ``position``, ``velocity`` and the three angles.
        ``spin`` still applies on top. Example: ``lambda t: (0, 10 + 0.001 * math.sin(2 * math.pi * 50 * t), 0)``.
    echo : ``False`` for a surface that reflects and blocks waves but sends no echo of its own, such as a large wall
        or floor whose own echo is not wanted; this also saves time.
    rays_across : overrides the scene's setting for this shape.
    """

    mesh: Mesh
    position: Sequence[float] = (0.0, 0.0, 0.0)
    velocity: Sequence[float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    spin_rpm: float = 0.0
    spin_axis: Sequence[float] = (0.0, 0.0, 1.0)
    spin_phase_deg: float = 0.0
    permittivity: complex | None = None
    thickness: float | None = None
    reflection: float = 1.0
    motion: object = None
    echo: bool = True
    rays_across: int | None = None
    label: str = ""

    def __post_init__(self):
        if self.thickness is not None and (self.permittivity is None or not self.thickness > 0):
            raise ValueError("a thickness must be positive and needs a permittivity (metal lets nothing through)")

    @property
    def spin_rate(self) -> float:
        """Radians per second."""
        return self.spin_rpm * 2 * math.pi / 60

    def _place(self, t: float):
        """Position and attitude matrix at time ``t``, without the spin."""
        if self.motion is None:
            p = np.asarray(self.position, dtype=float) + np.asarray(self.velocity, dtype=float) * t
            return p, _attitude(self.yaw_deg, self.pitch_deg, self.roll_deg)
        out = self.motion(t)
        if len(out) == 2:
            return np.asarray(out[0], dtype=float), _attitude(*out[1])
        return np.asarray(out, dtype=float), _attitude(self.yaw_deg, self.pitch_deg, self.roll_deg)

    def centre(self, t: float) -> np.ndarray:
        return self._place(t)[0]

    def _speed(self, t: float) -> np.ndarray:
        if self.motion is None:
            return np.asarray(self.velocity, dtype=float)
        return (self.centre(t + _DT) - self.centre(t - _DT)) / (2 * _DT)

    def _pose(self, t: float):
        """Rotation matrix, centre, velocity and turn-rate vector at time ``t``."""
        p, a = self._place(t)
        r = a
        if self.spin_rpm or self.spin_phase_deg:
            r = a @ _turn(self.spin_axis, math.radians(self.spin_phase_deg) + self.spin_rate * t)
        axis = np.asarray(self.spin_axis, dtype=float)
        w = a @ (axis / np.linalg.norm(axis)) * self.spin_rate
        if self.motion is not None:
            d = (self._place(t + _DT)[1] - self._place(t - _DT)[1]) / (2 * _DT) @ a.T  # the cross-product matrix of the turn rate
            w = w + 0.5 * np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
        return r, p, self._speed(t), w

    def truth(self, t: float = 0.0) -> Target:
        """Range, radial velocity and direction of the shape's own origin, for scoring."""
        p, v = self.centre(t), self._speed(t)
        r = max(float(np.linalg.norm(p)), 1e-9)
        return Target(
            r,
            float(p @ v) / r,
            math.degrees(math.atan2(p[0], p[1])),
            label=self.label,
            elevation_deg=math.degrees(math.asin(p[2] / r)),
        )


@dataclass
class Ground:
    """A flat, level ground that waves bounce off on the way to an object, on the way back, or both.

    ``height`` is its z, below the radar at z = 0 (a radar 0.5 m above the road has ``height=-0.5``).
    ``permittivity`` as for :class:`Shape`; ``reflection`` below 1 stands for roughness. The ground's own
    echo is not included: add :mod:`radarbench.clutter` for that.
    """

    height: float
    permittivity: complex | None = 5.0 - 0.3j
    reflection: float = 1.0

    def __post_init__(self):
        if not self.height < 0:
            raise ValueError("the ground must be below the radar: height < 0")


# ---------------------------------------------------------------------------------------------
# tracing
# ---------------------------------------------------------------------------------------------
class _Surfaces:
    """All triangles of a scene at one instant, sorted into boxes so that most of them can be skipped."""

    GROUP = 8

    def __init__(self, shapes: Sequence[Shape], t: float, ground=None):
        self.ground = ground
        tri, owner = [], []
        self.pivot, self.velocity, self.turn = [], [], []
        for k, s in enumerate(shapes):
            rot, p, vel, w = s._pose(t)
            tri.append((s.mesh.vertices @ rot.T + p)[s.mesh.faces])
            owner.append(np.full(len(s.mesh.faces), k if s.thickness is None else -1))
            self.pivot.append(p)
            self.velocity.append(vel)
            self.turn.append(w)
        tri, owner = np.concatenate(tri), np.concatenate(owner)
        self.pivot, self.velocity, self.turn = np.array(self.pivot), np.array(self.velocity), np.array(self.turn)
        # material of every shape, and of the ground at the end (so that index -1 finds it)
        both = [*shapes, *([ground] if ground is not None else [])]
        self.reflection = np.array([s.reflection for s in both], dtype=float)
        self.echo = np.array([getattr(s, "echo", False) for s in both])
        self.permittivity = np.array([np.inf if s.permittivity is None else complex(s.permittivity) for s in both])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n, axis=1)
        good = (area > 1e-14) & (owner >= 0)  # thin sheets are not in anyone's way
        tri, owner, n = tri[good], owner[good], n[good] / area[good, None]
        self.empty = not len(tri)
        if self.empty:
            return
        order = self._order(tri.mean(1))
        self.tri, self.owner, self.normal = tri[order], owner[order], n[order]
        self.corner = np.stack([self.tri[:, 0], self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0]], 1)
        # a binary tree of boxes: node k holds nodes 2k+1 and 2k+2; the last level holds GROUP triangles each
        start = np.arange(0, len(self.tri), self.GROUP)
        leaves = 1 << math.ceil(math.log2(len(start)))
        self.low, self.high = np.full((2 * leaves - 1, 3), np.inf), np.full((2 * leaves - 1, 3), -np.inf)
        self.low[leaves - 1 : leaves - 1 + len(start)] = np.minimum.reduceat(self.tri.min(1), start) - 1e-7
        self.high[leaves - 1 : leaves - 1 + len(start)] = np.maximum.reduceat(self.tri.max(1), start) + 1e-7
        for k in range(leaves - 2, -1, -1):
            self.low[k] = np.minimum(self.low[2 * k + 1], self.low[2 * k + 2])
            self.high[k] = np.maximum(self.high[2 * k + 1], self.high[2 * k + 2])

    @staticmethod
    def _order(c):
        """Neighbouring triangles next to each other (Morton order: interleave the bits of x, y and z)."""
        q = ((c - c.min(0)) / (np.ptp(c, axis=0).max() + 1e-30) * 1023).astype(np.int64)
        code = np.zeros(len(c), dtype=np.int64)
        for b in range(10):
            for k in range(3):
                code |= ((q[:, k] >> b) & 1) << (3 * b + k)
        return np.argsort(code, kind="stable")

    def blocked(self, origin, direction, far) -> np.ndarray:
        """True where any triangle stands in the way within ``far``."""
        if self.empty:
            return np.zeros(len(origin), dtype=bool)
        return accel.any_hit(self.corner, self.low, self.high, self.GROUP, origin, direction, far)

    def hit(self, origin, direction, far=None, ground=True):
        """Nearest triangle along each ray: ``(distance, triangle)``. Triangle -1 is nothing, -2 is the ground."""
        limit = np.full(len(origin), np.inf) if far is None else np.asarray(far, dtype=float)
        if self.empty:
            dist, face = limit, np.full(len(origin), -1)
        else:
            dist, face = accel.first_hit(self.corner, self.low, self.high, self.GROUP, origin, direction, limit)
        if ground and self.ground is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (self.ground.height - origin[:, 2]) / direction[:, 2]
            low = (direction[:, 2] < 0) & (t > 0) & (t < dist)
            dist, face = np.where(low, t, dist), np.where(low, -2, face)
        return dist, face


@dataclass
class _Hits:
    """Everything the radar hears, one row per hit: path/2, its rate, direction of arrival, complex sqrt(RCS)."""

    range: np.ndarray
    velocity: np.ndarray
    direction: np.ndarray  # unit vector radar -> last surface
    amplitude: np.ndarray  # |.|^2 is an RCS in m^2; the travel phase is NOT included
    owner: np.ndarray
    rays: int = 0


def _cross(a, b):
    """np.cross for rows of three, without its overhead."""
    out = np.empty(np.broadcast_shapes(np.shape(a), np.shape(b)), dtype=np.result_type(a, b))
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        out[..., k] = a[..., i] * b[..., j] - a[..., j] * b[..., i]
    return out


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _polarised(d, polarization: str):
    """Unit field direction square to ``d``: as upright as possible ("v") or level ("h")."""
    up = np.array([0.0, 0.0, 1.0])
    if polarization in ("+45", "-45"):
        v, h = _polarised(d, "v"), _polarised(d, "h")
        return (v + h * (1 if polarization == "+45" else -1)) / math.sqrt(2)
    h = np.cross(d, up)
    n = np.linalg.norm(h, axis=1, keepdims=True)
    h = np.where(n > 1e-9, h / np.maximum(n, 1e-30), np.array([1.0, 0.0, 0.0]))
    return h if polarization == "h" else np.cross(h, d)


def _mirror(d, e, n, permittivity, reflection, thickness=None, wavelength=1.0):
    """Reflect a wave (direction ``d``, complex field ``e``) at a surface whose normal ``n`` faces it.

    Metal flips the part of the field that lies along the surface. Other materials send back only a share
    (Fresnel): one share for the field level with the surface ("s"), another for the rest ("p"). A thin
    sheet has a front and a back face whose echoes add up: with ``x`` the trip through and back, the share
    ``g`` of one face becomes ``g (1 - x) / (1 - g^2 x)``.
    """
    nd = _dot(n, d)
    d2 = d - 2 * nd[:, None] * n
    ne = _dot(n, e)
    metal = -e + 2 * ne[:, None] * n
    if np.isinf(permittivity).all():
        return d2, metal * reflection[:, None]
    s = np.cross(d, n)
    size = np.linalg.norm(s, axis=1, keepdims=True)
    s = np.where(size > 1e-9, s / np.maximum(size, 1e-30), 0.0)
    es = _dot(s, e)[:, None] * s
    c = np.clip(-nd, 0.0, 1.0)
    with np.errstate(invalid="ignore"):
        eps = np.where(np.isinf(permittivity), 1.0, permittivity)
        q = np.sqrt(eps - (1 - c**2) + 0j)
        gs = np.where(np.isinf(permittivity), 1.0, (q - c) / (q + c))
        gp = np.where(np.isinf(permittivity), 1.0, (eps * c - q) / (eps * c + q))
    if thickness is not None:
        x = np.exp(-4j * np.pi * thickness / wavelength * q)
        gs, gp = gs * (1 - x) / (1 - gs**2 * x), gp * (1 - x) / (1 - gp**2 * x)
    ep = e - es
    e2 = -gs[:, None] * es + gp[:, None] * (-ep + 2 * _dot(n, ep)[:, None] * n)
    return d2, e2 * reflection[:, None]


def _triangle_sum(a, b, c):
    """Mean of exp(j phase) over a triangle whose phase changes evenly between its corner values a, b, c.

    The exact answer is a "divided difference" of the exponential; a short series takes over when the
    phase hardly changes, where that formula would divide zero by zero.
    """
    a, b, c = np.sort(np.stack([a, b, c]), axis=0)
    line = lambda x, y: np.exp(0.5j * (x + y)) * np.sinc((x - y) / (2 * np.pi))  # noqa: E731  (mean over a side)
    span = c - a
    small = span < 0.03
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = 2 * (line(c, b) - line(a, b)) / (1j * span)
    m = (a + b + c) / 3
    series = np.exp(1j * m) * (1 - ((a - m) ** 2 + (b - m) ** 2 + (c - m) ** 2) / 24)
    return np.where(small, series, exact)


def _distance(point, tri) -> float:
    """Shortest distance from a point to any of the triangles."""
    a = tri - point
    best = np.inf
    for i in range(3):  # to the sides
        p, d = a[:, i], a[:, (i + 1) % 3] - a[:, i]
        t = np.clip(-_dot(p, d) / np.maximum(_dot(d, d), 1e-30), 0, 1)
        best = min(best, float(np.linalg.norm(p + t[:, None] * d, axis=1).min()))
    n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])  # to the inside, where the foot of the perpendicular falls there
    inside = np.linalg.norm(n, axis=1) > 1e-14
    for i in range(3):
        inside &= _dot(np.cross(a[:, (i + 1) % 3] - a[:, i], -a[:, i]), n) >= 0
    n = n[inside]
    if len(n):
        size = np.linalg.norm(n, axis=1)
        best = min(best, float(np.min(np.abs(_dot(a[inside, 0], n)) / np.maximum(size, 1e-30))))
    return best


def _direct(
    surf, k, shape, t, wavelength, rays_across, polarization, range_cell, angle_cell, listener=None, antenna=None, chunk=1 << 16
):
    """Everything that needs no bounce on an object: radar -> surface -> radar, each way straight or by the ground.

    The surface is cut into triangles small enough that the wave's phase changes evenly across each. Then
    each one's echo is exact, right up to the object's edges. The middle of each decides if it is in shadow.
    """
    rot, p0, vel, turn = shape._pose(t)
    size = float(np.ptp(shape.mesh.vertices, axis=0).max())
    near = _distance(-p0 @ rot, shape.mesh.vertices[shape.mesh.faces])  # from the radar, in the shape's own axes
    if near < 1e-3:
        raise ValueError(f"shape {shape.label or k} reaches the radar at (0, 0, 0)")
    edge = min(math.sqrt(wavelength * near / 8), range_cell / 4, near * angle_cell / 4, 4 * size / rays_across)
    corners = shape.mesh.vertices[shape.mesh.faces]
    whole = 0.5 * np.linalg.norm(_cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()
    if whole / edge**2 > 5e6:
        raise ValueError(
            f"shape {shape.label or k} needs about {4 * whole / edge**2:.0e} small triangles at this distance "
            "and wavelength: split off the parts that matter, or move it away"
        )
    tri = shape.mesh._patches(edge) @ rot.T + p0
    out = []
    for i0 in range(0, len(tri), chunk):
        v = tri[i0 : i0 + chunk]
        n = _cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        area = 0.5 * np.linalg.norm(n, axis=1)
        keep = area > 1e-15
        v, n, area = v[keep], n[keep] / (2 * area[keep, None]), area[keep]
        p = v.mean(1)
        m = len(p)
        eps, refl = np.full(m, surf.permittivity[k]), np.full(m, surf.reflection[k])
        moving = vel + _cross(turn, p - p0)
        ways = {}
        sent, heard = _pair(polarization)
        for via in (False, True) if surf.ground is not None else (False,):
            for listen in (False, True):
                stand = listener if listen else None
                u, back, field, look = _receiver(surf, p, via, heard if listen else sent, stand)
                if not listen or stand is not None:  # otherwise the way back is the way out, shadows and all
                    side = -np.sign(_dot(n, u))  # which face of the surface this way meets: along its normal, or against
                    lit = np.abs(_dot(n, u)) > 1e-9
                    i = np.flatnonzero(lit)
                    lit[i] = _clear(surf, p[i] + _OFFSET * (side[:, None] * n)[i], u[i], back[i], via)
                    o = np.array([0.0, 0.0, 2 * surf.ground.height]) if via else np.zeros(3)  # the radar, or its mirror image
                    away = np.linalg.norm(v - (o if stand is None else stand), axis=2)
                if antenna is not None:
                    field = field * antenna.voltage(look, receive=listen)[:, None]
                ways.setdefault(listen, []).append((via, u, back, field, look, lit, side, away))
        for _, u1, back1, field1, _, lit1, side1, corner1 in ways[False]:  # out ...
            for via2, u2, back2, field2, look2, lit2, side2, corner2 in ways[True]:  # ... and back
                g = np.flatnonzero(lit1 & lit2 & (side1 == side2))
                if not len(g):
                    continue
                ng = side1[g, None] * n[g]
                d2, e2 = _mirror(u1[g], field1[g].astype(complex), ng, eps[g], refl[g], shape.thickness, wavelength)
                # The arriving wave goes on behind a thin sheet, so on its two faces that part cancels.
                arriving = field1[g] if shape.thickness is None else 0.0 * field1[g]
                jh = _cross(ng, _cross(u1[g], arriving) + _cross(d2, e2))
                je = _cross(ng, arriving + e2)
                j = _dot(field2[g], jh) - _dot(_cross(field2[g], u2[g]), je)
                whole = back1[g] + back2[g]
                phase = -2 * np.pi / wavelength * (corner1[g] + corner2[g] - whole[:, None])
                spread = whole**2 / (4 * back1[g] * back2[g])
                scale = -1j * math.sqrt(4 * math.pi) / (2 * wavelength) * j * area[g] * spread
                corners = (
                    v[g] * (1, 1, -1) + (0, 0, 2 * surf.ground.height) if via2 else v[g] - (0.0 if listener is None else listener)
                )
                corners = corners / corner2[g][:, :, None]
                path = 0.5 * (corner1[g] + corner2[g])
                wide = (np.ptp(path, axis=1) > range_cell / 100) | (np.ptp(corners, axis=1).max(1) > angle_cell / 100)
                i = np.flatnonzero(~wide)
                rate = 0.5 * _dot((u1 + u2)[g[i]], moving[g[i]])
                out.append((0.5 * whole[i], rate, look2[g[i]], scale[i] * _triangle_sum(*phase[i].T), np.full(len(i), k)))
                # Across a larger triangle, range and direction change a little too, and a sweep or a wide antenna notices.
                # So each corner gets its share of the sum: the part of the surface near it, which is how fast the sum
                # changes when only that corner's phase moves.
                i = np.flatnonzero(wide)
                for c in range(3) if len(i) else ():
                    step = 0.01 * (np.arange(3) == c)
                    share = -50j * (_triangle_sum(*(phase[i] + step).T) - _triangle_sum(*(phase[i] - step).T))
                    away = path[i, c] - 0.5 * whole[i]
                    share = share * np.exp(4j * np.pi / wavelength * away)
                    at = vel + _cross(turn, v[g[i], c] - p0)
                    rate = 0.5 * _dot((u1 + u2)[g[i]], at)
                    out.append((path[i, c], rate, corners[i, c], scale[i] * share, np.full(len(i), k)))
    return out


def _edges(surf, k, shape, t, wavelength, rays_across, polarization, range_cell, angle_cell, listener=None, antenna=None):
    """The echo of the shape's sharp edges, in the same form as :func:`_direct` (see :mod:`radarbench._edges`)."""
    if shape.permittivity is not None or shape.thickness is not None:
        return []
    ends, a, b = shape.mesh._edges()
    if not len(ends):
        return []
    rot, p0, vel, turn = shape._pose(t)
    ends, a, b = ends @ rot.T + p0, a @ rot.T, b @ rot.T
    size = float(np.ptp(shape.mesh.vertices, axis=0).max())
    near = max(float(np.linalg.norm(ends, axis=2).min()), 1e-3)
    # short enough that the phase changes evenly along each piece, and that its middle can stand for its range
    longest = min(math.sqrt(wavelength * near / 8), range_cell / 16, near * angle_cell / 16, 4 * size / rays_across)
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    many = np.maximum(np.ceil(length / longest), 1).astype(int)
    e = np.repeat(np.arange(len(ends)), many)
    i = np.arange(len(e)) - np.repeat(np.cumsum(many) - many, many)
    step = (ends[:, 1] - ends[:, 0]) / many[:, None]
    p = ends[e, 0] + (i + 0.5)[:, None] * step[e]
    a, b, step, piece = a[e], b[e], step[e], (length / many)[e]
    along = step / piece[:, None]
    outward = -(a + b)
    outward = outward / np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-30)
    moving = vel + _cross(turn, p - p0)
    ways = {}
    sent, heard = _pair(polarization)
    for via in (False, True) if surf.ground is not None else (False,):
        for listen in (False, True):
            u, back, field, look = _receiver(surf, p, via, heard if listen else sent, listener if listen else None)
            if not listen or listener is not None:
                # look from just outside the edge, on the side the wave comes from
                aside = -u + _dot(u, along)[:, None] * along
                aside = aside / np.maximum(np.linalg.norm(aside, axis=1, keepdims=True), 1e-30)
                lit = _clear(surf, p + _OFFSET * (outward + aside), u, back, via)
            if antenna is not None:
                field = field * antenna.voltage(look, receive=listen)[:, None]
            ways.setdefault(listen, []).append((u, back, field, look, lit))
    out = []
    for u1, back1, field1, _, lit1 in ways[False]:
        for u2, back2, field2, look2, lit2 in ways[True]:
            g = np.flatnonzero(lit1 & lit2)
            whole = back1[g] + back2[g]
            wave = edge_echo(along[g], a[g], b[g], u1[g], field1[g], u2[g], field2[g])
            even = np.sinc(_dot(u1[g] + u2[g], step[g]) / wavelength)  # the phase runs evenly from end to end
            amp = shape.reflection * wave * piece[g] * even * whole**2 / (4 * back1[g] * back2[g])
            i = np.flatnonzero(amp)
            rate = 0.5 * _dot((u1 + u2)[g[i]], moving[g[i]])
            out.append((0.5 * whole[i], rate, look2[g[i]], amp[i].astype(complex), np.full(len(i), k)))
    return out


def _across(shape, wanted) -> int:
    """Pieces along the longer side of a shape: 200, or for a few flat faces what their smallest needs."""
    given = shape.rays_across or wanted
    if given:
        return int(given)
    if len(shape.mesh.faces) > _SIMPLE:
        return 200
    extent = float(np.ptp(shape.mesh.vertices[np.unique(shape.mesh.faces)], axis=0).max())
    return int(np.clip(60 * extent / _shortest(shape.mesh), 60, 400))


def _shortest(mesh) -> float:
    """The shortest side of any face, those without area not counted."""
    tri = mesh.vertices[mesh.faces]
    sides = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
    real = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-14
    return float(sides[real].min()) if real.any() else float(sides.max())


def _tubes(shape, wanted, x, y):
    """The grid of ray tubes over an outline with corners ``x``, ``y``: how many each way, and which of them to follow.

    For a few flat faces nobody gave a number for, tubes are as fine as the smallest face needs and only stand where
    there is a face, up to about 160 000 of them. So small parts far apart in one mesh are seen as well as alone.
    """
    wide, tall = float(np.ptp(x)), float(np.ptp(y))
    step = max(wide, tall) / _across(shape, wanted)
    sparse = not (shape.rays_across or wanted) and len(shape.mesh.faces) <= _SIMPLE and len(x) == 3 * (len(x) // 3)
    if sparse:
        fx, fy = x.reshape(-1, 3), y.reshape(-1, 3)
        covered = float((np.ptp(fx, axis=1) * np.ptp(fy, axis=1)).sum())
        step = min(max(_shortest(shape.mesh) / 60, math.sqrt(covered / 160_000), max(wide, tall) / 20_000), max(wide, tall) / 60)
    # whole tubes that cover the outline exactly when it is a rectangle
    nx, ny = max(1, math.ceil(wide / step - 1e-6)), max(1, math.ceil(tall / step - 1e-6))
    if not sparse:
        return nx, ny, np.arange(nx * ny)
    cells = []
    for a, b in zip(fx, fy):  # the tubes within each face's bounds
        i0, i1 = (np.clip((np.array([a.min(), a.max()]) - x.min()) / max(wide, 1e-30) * nx, 0, nx - 1)).astype(int)
        j0, j1 = (np.clip((np.array([b.min(), b.max()]) - y.min()) / max(tall, 1e-30) * ny, 0, ny - 1)).astype(int)
        cells.append((np.arange(j0, j1 + 1)[:, None] * nx + np.arange(i0, i1 + 1)).ravel())
    return nx, ny, np.unique(np.concatenate(cells))


def _convex(mesh) -> bool:
    """Whether a small mesh is flat, or one closed solid bulging outward everywhere: no wave can go between its parts.

    A corner reflector bulges outward too, seen from behind, but is open: waves get to its inside. When in doubt
    the answer is no, which costs only time.
    """
    if len(mesh.faces) > _SIMPLE:
        return False
    tri = mesh.vertices[mesh.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    good = size > 1e-14
    if not good.any():
        return False
    tri, n = tri[good], n[good] / size[good, None]
    v = tri.reshape(-1, 3)
    slack = 1e-9 * max(float(np.ptp(v)), 1.0)
    above = v @ n.T - _dot(tri[:, 0], n)
    if np.abs(above).max() <= slack:
        return True
    if not np.all((above.max(0) <= slack) | (above.min(0) >= -slack)):
        return False
    # corners in the same place count as one, as STL files repeat them for every face
    face = np.unique(np.round(v / (10 * slack)), axis=0, return_inverse=True)[1].reshape(-1, 3)
    sides = np.sort(np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]]), axis=1)
    if not np.all(np.unique(sides, axis=0, return_counts=True)[1] == 2):
        return False  # open, or sheets that touch
    piece = {0}  # all in one piece?
    while True:
        more = {k for k in range(len(face)) if np.isin(face[k], face[list(piece)]).sum() >= 2}
        if more <= piece:
            return len(piece) == len(face)
        piece |= more


def _trace(
    shapes,
    t,
    wavelength,
    bounces,
    rays_across,
    polarization,
    ground=None,
    range_cell=np.inf,
    angle_cell=np.inf,
    listener=None,
    antenna=None,
    chunk=1 << 16,
    edges=True,
) -> _Hits:
    surf = _Surfaces(shapes, t, ground)
    parts, total = [], 0
    for k, s in enumerate(shapes):
        if ground is not None and (s._pose(t)[0][2] @ s.mesh.vertices.T).min() + s._pose(t)[1][2] < ground.height - 0.02:
            raise ValueError(f"shape {s.label or k} reaches below the ground")
        across = _across(s, rays_across)
        if not s.echo:
            continue
        given = (surf, k, s, t, wavelength, across, polarization, range_cell, angle_cell, listener, antenna)
        parts += _direct(*given) + (_edges(*given) if edges else [])
    if bounces < 2 or surf.empty:
        shapes = []
    single = len(shapes) == 1 and ground is None and _convex(shapes[0].mesh)
    for k, s in enumerate(shapes):
        if s.thickness is not None:
            continue
        v = surf.tri[surf.owner == k].reshape(-1, 3)
        if not len(v):
            continue
        # by way of the ground, a shape is seen where its mirror image stands
        for image in (False, True) if ground is not None else (False,):
            w = np.c_[v[:, :2], 2 * ground.height - v[:, 2]] if image else v
            c = 0.5 * (w.min(0) + w.max(0))
            dist = np.linalg.norm(c)
            axis = c / max(dist, 1e-30)
            if (w @ axis).min() <= 0:
                raise ValueError(
                    f"shape {s.label or k} reaches the radar or stretches past it: move or split it, or use bounces=1"
                )
            if single:  # nothing can bounce twice
                continue
            e1 = _cross(axis, np.array([0.0, 0.0, 1.0]))
            e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-9 else np.array([1.0, 0.0, 0.0])
            e2 = _cross(e1, axis)
            # the outline seen from the radar, on a screen through the middle of the shape
            depth = w @ axis
            x, y = (w @ e1) * dist / depth, (w @ e2) * dist / depth
            nx, ny, tubes = _tubes(s, rays_across, x, y)
            sx, sy = np.ptp(x) / nx, np.ptp(y) / ny
            total += len(tubes)
            for i0 in range(0, len(tubes), chunk):
                i = tubes[i0 : i0 + chunk]
                gx, gy = x.min() + (i % nx + 0.5) * sx, y.min() + (i // nx + 0.5) * sy
                screen = dist * axis + gx[:, None] * e1 + gy[:, None] * e2
                parts += _follow(surf, k, image, screen, sx * e1, sy * e2, wavelength, bounces, polarization, listener, antenna)
    if not parts:
        return _Hits(np.zeros(0), np.zeros(0), np.zeros((0, 3)), np.zeros(0, complex), np.zeros(0, int), total)
    return _Hits(*(np.concatenate(p) for p in zip(*parts)), total)


def _follow(surf, first, image, screen, side1, side2, wavelength, bounces, polarization, listener=None, antenna=None):
    """Follow a bundle of tubes; returns a list of (half path, its rate, direction, amplitude, shape)."""
    s0 = np.linalg.norm(screen, axis=1)
    d = screen / s0[:, None]
    o = np.zeros_like(d)
    sent, heard = _pair(polarization)
    e = _polarised(d, sent).astype(complex)
    if antenna is not None:
        e = e * antenna.voltage(d)[:, None]
    a = np.broadcast_to(side1, d.shape).copy()
    b = np.broadcast_to(side2, d.shape).copy()
    path, rate = np.zeros(len(d)), np.zeros(len(d))
    out = []
    met = np.zeros(len(d), dtype=int)  # surfaces met so far, the ground not counted
    for step in range(bounces + (0 if surf.ground is None else 2)):
        dist, f = surf.hit(o, d)
        who = np.where(f >= 0, surf.owner[f], -1)
        ok = f != -1
        # every shape is lit by its own tubes, directly and by way of the ground; others that get in are in the way
        if step == 0:
            ok &= (f == -2) if image else (who == first)
        elif step == 1 and image:
            ok &= who == first
        ok &= met < bounces
        if not ok.any():
            break
        met = met[ok] + (f[ok] >= 0)
        o, d, e, a, b, s0 = o[ok], d[ok], e[ok], a[ok], b[ok], s0[ok]
        path, rate, f, dist, who = path[ok] + dist[ok], rate[ok], f[ok], dist[ok], who[ok]
        p = o + dist[:, None] * d
        n = np.where((f >= 0)[:, None], surf.normal[f], np.array([0.0, 0.0, 1.0]))
        n = np.where(_dot(n, d)[:, None] > 0, -n, n)  # both sides reflect: point the normal at the wave
        nd = _dot(n, d)
        moving = np.where((f >= 0)[:, None], surf.velocity[who] + _cross(surf.turn[who], p - surf.pivot[who]), 0.0)
        rate = rate + _dot(d, moving)
        d2, e2 = _mirror(d, e, n, surf.permittivity[who], surf.reflection[who])
        # what the surface radiates: currents n x H and n x E of the arriving and reflected waves together
        # (the first surface met was dealt with exactly in _direct)
        solid = np.flatnonzero((f >= 0) & (nd < -1e-6) & surf.echo[who]) if step > image else []
        if len(solid):
            ns = n[solid]
            jh = _cross(ns, _cross(d[solid], e[solid]) + _cross(d2[solid], e2[solid]))
            je = _cross(ns, e[solid] + e2[solid])
            grow = (path[solid] / s0[solid])[:, None]
            # the tube's footprint: its two sides, grown with distance and slid along the ray onto the surface
            fa = grow * (a[solid] - d[solid] * (_dot(ns, a[solid]) / nd[solid])[:, None])
            fb = grow * (b[solid] - d[solid] * (_dot(ns, b[solid]) / nd[solid])[:, None])
            area = np.linalg.norm(_cross(fa, fb), axis=1)
            for via in (False, True) if surf.ground is not None else (False,):
                u, back, seen, come = _receiver(surf, p[solid], via, heard, listener)
                if antenna is not None:
                    seen = seen * antenna.voltage(come, receive=True)[:, None]
                j = _dot(seen, jh) - _dot(_cross(seen, u), je)
                g = np.flatnonzero((_dot(ns, u) < -1e-9) & (np.abs(j) > 1e-9))
                g = g[_clear(surf, p[solid[g]] + _OFFSET * ns[g], u[g], back[g], via)]  # can it see the radar?
                if not len(g):
                    continue
                k = solid[g]
                slope = (d[k] + u[g]) / wavelength  # cycles of phase per metre along the surface
                pattern = np.sinc(_dot(slope, fa[g])) * np.sinc(_dot(slope, fb[g]))
                half = 0.5 * (path[k] + back[g])
                spread = half**2 / (path[k] * back[g])  # 1 for a single bounce
                amp = -1j * math.sqrt(4 * math.pi) / (2 * wavelength) * j[g] * area[g] * pattern * spread
                out.append((half, 0.5 * (rate[k] + _dot(u[g], moving[k])), come[g], amp, who[k]))
        # go on as the reflected ray
        rate = rate - _dot(d2, moving)
        a, b = a - 2 * _dot(n, a)[:, None] * n, b - 2 * _dot(n, b)[:, None] * n
        o, d, e = p + _OFFSET * n, d2, e2
    return out


def _receiver(surf, p, via, polarization, origin=None):
    """How point ``p`` is seen by the radar, straight (``via`` False) or in the ground's mirror.

    Returns the direction of travel from the radar as it reaches ``p``, the path length, the field that a
    wave sent by the radar would have there (a radar hears exactly as it sends), and the direction in which
    the radar itself is looking. ``origin`` is where that radar stands, if not at (0, 0, 0).
    """
    if origin is not None:
        look = p - origin
        back = np.linalg.norm(look, axis=1)
        u = look / back[:, None]
        return u, back, _polarised(u, polarization), u
    if not via:
        back = np.linalg.norm(p, axis=1)
        u = p / back[:, None]
        return u, back, _polarised(u, polarization), u
    look = np.c_[p[:, :2], 2 * surf.ground.height - p[:, 2]]
    back = np.linalg.norm(look, axis=1)
    look = look / back[:, None]
    up = np.broadcast_to(np.array([0.0, 0.0, 1.0]), p.shape)
    m = len(p)
    u, seen = _mirror(
        look,
        _polarised(look, polarization).astype(complex),
        up,
        np.full(m, surf.permittivity[-1]),
        np.full(m, surf.reflection[-1]),
    )
    return u, back, seen, look


def _clear(surf, p, u, back, via):
    """True where nothing stands between the points and the radar."""
    if not via:
        return ~surf.blocked(p, -u, back - 2 * _OFFSET)
    down = (surf.ground.height - p[:, 2]) / -u[:, 2]  # distance to the ground
    ok = ~surf.blocked(p, -u, down)
    q = p - down[:, None] * u
    up = u * np.array([-1.0, -1.0, 1.0])
    return ok & ~surf.blocked(q, up, np.maximum(back - down, 0) - 2 * _OFFSET)


# ---------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------
def _pair(polarization):
    """(sent, received) polarisation."""
    return (polarization, polarization) if isinstance(polarization, str) else tuple(polarization)


def _check(bounces, rays_across, polarization):
    if any(p not in ("v", "h", "+45", "-45") for p in _pair(polarization)):
        raise ValueError('polarization must be "v" (upright), "h" (level), "+45" or "-45", or a pair (sent, received)')
    if int(bounces) < 1 or (rays_across is not None and int(rays_across) < 2):
        raise ValueError("bounces must be at least 1 and rays_across at least 2")


class _Turned:
    """A shape at rest in a given attitude and place. It keeps the mesh, and so the triangles already cut from it."""

    def __init__(self, shape, turn, place):
        self._shape, self._still = shape, (turn, place, np.zeros(3), np.zeros(3))

    def __getattr__(self, name):
        return getattr(self._shape, name)

    def _pose(self, t):
        return self._still


def rcs(
    shape,
    frequency: float,
    azimuth_deg=0.0,
    elevation_deg=0.0,
    *,
    bounces: int = 3,
    rays_across: int | None = None,
    polarization="v",
    listener_azimuth_deg=None,
    listener_elevation_deg=None,
    edges: bool = True,
) -> np.ndarray:
    """Radar cross-section in m^2 of a mesh, a shape or a list of shapes (such as a car), seen from far away.

    ``azimuth_deg`` and ``elevation_deg`` say where the radar stands, as seen from the shape: 0, 0 is on its
    -y side (where the radar is for ``Shape(mesh, position=(0, r, 0))``), positive azimuth is toward +x and
    positive elevation is above it. Arrays broadcast. Where a :class:`Shape` stands
    and moves is ignored, except that the parts of a list keep their places relative to the first.

    polarization : "v" (upright), "h" (level), "+45" or "-45", or a pair ``("v", "h")`` for sent and received.
    listener_azimuth_deg, listener_elevation_deg : where the receiver stands, if not beside the transmitter
        (*bistatic*). Only echoes thrown back toward the lit side are computed, not the shadow behind the shape.
    edges : also add what sharp metal edges send back (*diffraction*); False leaves the surfaces alone.
    """
    _check(bounces, rays_across, polarization)
    parts = [p if isinstance(p, Shape) else Shape(p) for p in (shape if isinstance(shape, (list, tuple)) else [shape])]
    lam = C / frequency
    two = listener_azimuth_deg is not None or listener_elevation_deg is not None
    given = [azimuth_deg, elevation_deg]
    given += [azimuth_deg if listener_azimuth_deg is None else listener_azimuth_deg]
    given += [elevation_deg if listener_elevation_deg is None else listener_elevation_deg]
    az, el, az2, el2 = np.broadcast_arrays(*(np.radians(np.asarray(a, float)) for a in given))
    out = np.empty(az.shape)
    # parts keep their places relative to the first
    poses = [(p._pose(0.0)[0], p.centre(0.0) - parts[0].centre(0.0)) for p in parts]
    corners = np.concatenate([p.mesh.vertices @ q.T + o for p, (q, o) in zip(parts, poses)])
    size = float(np.linalg.norm(np.ptp(corners, axis=0)))
    far = max(1e3, 200 * size**2 / lam)  # beyond this the wavefront is flat across the shape
    toward = lambda a, e: np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])  # noqa: E731
    for i in np.ndindex(az.shape):
        # turn the world so that the radar's direction becomes -y; with a second place, only about the upright axis,
        # so that "upright" keeps its meaning there
        r = _turn((0, 0, 1), -az[i])
        if not two:
            r = _turn((1, 0, 0), el[i]) @ r
        middle = -far * (r @ toward(az[i], el[i]))
        view = [_Turned(p, r @ q, middle + r @ o) for p, (q, o) in zip(parts, poses)]
        listener = middle + far * (r @ toward(az2[i], el2[i])) if two else None
        h = _trace(view, 0.0, lam, bounces, rays_across, polarization, listener=listener, edges=edges)
        out[i] = abs(np.sum(h.amplitude * np.exp(-4j * np.pi * (h.range - far) / lam))) ** 2
    return out


def lidar(shapes, azimuth_deg, elevation_deg, t: float = 0.0, max_range: float = np.inf) -> dict:
    """What a laser scanner at the radar's place would measure: one straight, thin beam per direction.

    Every azimuth is combined with every elevation. Returns arrays with one entry per beam that hit something:
    ``points`` (N, 3), ``range``, ``shape`` (which one), ``facing`` (cosine between beam and surface normal, 1 =
    straight on; a dull surface returns about that share of its light). Useful as a reference for radar point
    clouds. Thin sheets stop light, unlike radar.
    """
    shapes = [shapes] if isinstance(shapes, Shape) else list(shapes)
    surf = _Surfaces([replace(s, thickness=None) for s in shapes], t)
    az, el = np.meshgrid(np.radians(np.atleast_1d(azimuth_deg)), np.radians(np.atleast_1d(elevation_deg)), indexing="ij")
    az, el = az.ravel(), el.ravel()
    d = np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], 1)
    r, f = surf.hit(np.zeros_like(d), d, far=np.full(len(d), max_range))
    k = f >= 0
    return {
        "points": d[k] * r[k, None],
        "range": r[k],
        "shape": surf.owner[f[k]],
        "facing": np.abs(_dot(d[k], surf.normal[f[k]])),
    }


@dataclass
class Shapes:
    """3-D objects as an effect for :func:`radarbench.simulate_frame`: ``effects=[Shapes([...])]``.

    The objects shadow each other and waves can bounce from one to the next.

    bounces : how many reflections to follow, those off the ground not counted. 1 is enough for a lone
        convex object, 3 for corners.
    rays_across : ray tubes along the longer side of each object's outline. ``None`` takes 200, or for a mesh of
        a few flat faces as many as the smallest needs. Raise it for objects with small parts, and check that the
        answer settles.
    polarization : "v" (upright field), "h" (level), "+45", "-45", or a pair (sent, received).
    snr_db : only without ``hardware``: the per-sample SNR that a 1 m^2 target would have at the first
        object's distance.
    ground : a :class:`Ground`, or ``None`` for free space.
    edges : also add what sharp metal edges send back (*diffraction*); False leaves the surfaces alone.
    antenna : an :class:`~radarbench.antenna.Antenna`; ``simulate_frame(antenna=...)`` fills it in.
    updates : how many times per frame to trace the scene again. ``None`` chooses it from the fastest spin
        and from how fast objects cross the view.
    """

    shapes: Sequence[Shape]
    bounces: int = 3
    rays_across: int | None = None
    polarization: str | tuple = "v"
    snr_db: float | None = None
    ground: Ground | None = None
    updates: int | None = None
    antenna: object = None
    edges: bool = True
    beam_deg: float | None = None  # filled in for a turning beam: its width, which echoes must be kept apart for
    seen_from_radar = True  # read by simulate_frame: positions are not world coordinates
    last: dict = field(default_factory=dict, repr=False)  # what the last frame took: rays, hits, scatterers

    def __post_init__(self):
        self.shapes = [self.shapes] if isinstance(self.shapes, Shape) else list(self.shapes)
        _check(self.bounces, self.rays_across, self.polarization)
        if not self.shapes:
            raise ValueError("give at least one Shape")

    @property
    def _beam(self) -> float:
        return np.inf if self.beam_deg is None else math.radians(self.beam_deg)

    def _updates(self, wf: Waveform, t0: float = 0.0) -> int:
        """Enough traces that, between two, no phase bends by more than 0.2 rad and no spinning tip leaves its glint."""
        if self.updates is not None:
            return int(np.clip(self.updates, 1, wf.raw_shape[1]))
        need, lam = 1.0, wf.wavelength
        for s in self.shapes:
            if s.motion is not None:
                # how far each corner of its box strays from an even change of distance, over any part of the frame
                box = np.array(list(itertools.product(*zip(s.mesh.vertices.min(0), s.mesh.vertices.max(0)))))
                times = np.linspace(0, wf.dwell_time, min(4 * wf.raw_shape[1], 2048) + 1)
                r = np.array([np.linalg.norm(box @ s._pose(t0 + t)[0].T + s.centre(t0 + t), axis=1) for t in times])
                bend = np.abs(np.diff(r, 2, axis=0)).max() / times[1] ** 2  # m/s^2
                need = max(need, wf.dwell_time * math.sqrt(max(bend, 0.0) / 8 / (0.1 * lam / (4 * math.pi))))
                rate = max(np.linalg.norm(s._pose(t0 + t)[3]) for t in times[:: max(1, len(times) // 64)])
                need = max(need, wf.dwell_time * rate * 16 * np.abs(s.mesh.vertices).max() / lam)
                continue
            v = np.asarray(s.velocity, dtype=float)
            for t in (0.0, 0.5 * wf.dwell_time, wf.dwell_time):
                p = s.centre(t0 + t)
                far = max(float(np.linalg.norm(p)), 1e-9)
                across = float(np.linalg.norm(np.cross(p, v))) / far
                if not across:
                    continue
                # something passing by speeds up and slows down along the line of sight by v^2 / r
                need = max(need, wf.dwell_time / (2 * math.sqrt(0.2 * lam * far / (2 * math.pi)) / across))
            w = abs(s.spin_rate)
            if w:
                r = float(np.linalg.norm(s.mesh.vertices, axis=1).max())
                turn = lam / (2 * 2 * r) / 4  # a quarter of the width of a glint from a blade of length 2 r
                bend = 2 * math.sqrt(0.2 * lam / (2 * math.pi * w * w * r))  # s: phase error under 0.2 rad
                need = max(need, wf.dwell_time * w / turn, wf.dwell_time / bend)
        return int(min(math.ceil(need), wf.raw_shape[1]))

    def _warn(self, wf, t0):
        for s in self.shapes:
            tg = s.truth(t0)
            if wf.measures_range and tg.range > wf.max_range:
                warnings.warn(
                    f"shape {s.label!r} at {tg.range:.1f} m is beyond the radar's unambiguous range {wf.max_range:.1f} m and "
                    "will appear closer",
                    UserWarning,
                    stacklevel=6,
                )
            if abs(tg.velocity) > getattr(wf, "max_velocity", np.inf):
                warnings.warn(
                    f"shape {s.label!r} moves at {tg.velocity:.1f} m/s, beyond the radar's limit of "
                    f"+/-{wf.max_velocity:.1f} m/s, and will appear at another speed",
                    UserWarning,
                    stacklevel=6,
                )

    def scatterers(self, wf, t0, targets, hardware: RadarHardware | None, rng) -> Scatterers | None:
        """The whole scene, traced once at mid-frame. ``None`` when something spins: see :meth:`echo`."""
        if self._updates(wf, t0) > 1:
            return None
        self.last.update(rays=0, hits=0, scatterers=0, updates=0)
        return self._scatterers(wf, t0, wf.dwell_time / 2, wf.dwell_time, hardware)

    def echo(self, wf, t0, targets, hardware: RadarHardware | None, rng) -> np.ndarray:
        """Spinning parts: the scene is traced again for every few chirps, and each trace draws only those."""
        out = np.zeros(wf.raw_shape, dtype=complex)
        for rows, sc in self.pieces(wf, t0, hardware):
            out[:, rows] = _render_scatterers(wf, sc, only=rows)
        return out

    def pieces(self, wf, t0, hardware):
        """``(rows, scatterers)`` for every few chirps, when the scene needs more than one trace; else nothing."""
        n = self._updates(wf, t0)
        if n == 1:
            return
        self.last.update(rays=0, hits=0, scatterers=0, updates=0)
        when = sample_times(wf, 0.0)[0].mean(1)  # middle of every recorded chirp
        for rows in np.array_split(np.arange(len(when)), n):
            sc = self._scatterers(wf, t0, float(when[rows].mean()), np.ptp(when[rows]) + wf.dwell_time / len(when), hardware)
            if sc is not None:
                yield rows, sc

    def _scatterers(self, wf, t0, tb, duration, hardware) -> Scatterers | None:
        """Trace at ``tb`` seconds into the frame, for use over ``duration`` seconds around it."""
        self._warn(wf, t0)
        if hardware is None and self.snr_db is None:
            raise ValueError("pass hardware= to simulate_frame, or give Shapes(snr_db=...)")
        h = _trace(
            self.shapes,
            t0 + tb,
            wf.wavelength,
            self.bounces,
            self.rays_across,
            self.polarization,
            self.ground,
            _cell(wf),
            min(wf.wavelength / max(float(np.ptp(np.asarray(wf.positions), axis=0).max()), 1e-9), self._beam),
            antenna=self.antenna,
            edges=self.edges,
        )
        self.last["rays"] += h.rays
        self.last["hits"] += len(h.range)
        self.last["updates"] += 1
        if not len(h.range):
            return None
        if hardware is not None:
            h.amplitude = h.amplitude * np.sqrt(per_sample_snr(wf, hardware, 1.0, h.range))
        else:
            r1 = float(np.linalg.norm(self.shapes[0].centre(t0)))
            h.amplitude = h.amplitude * 10 ** (self.snr_db / 20) * (r1 / h.range) ** 2
        out = []
        behind = h.direction[:, 1] < 0  # joined apart: a flat array cannot tell front from back, a turning beam can
        for back in np.unique(behind):
            k = behind == back
            r, v, ux, uz, amp = _merge(
                wf, _Hits(h.range[k], h.velocity[k], h.direction[k], h.amplitude[k], h.owner[k], h.rays), duration, self._beam
            )
            el = np.arcsin(np.clip(uz, -1, 1))
            az = ux if np.isfinite(self._beam) else np.arcsin(np.clip(ux / np.maximum(np.cos(el), 1e-9), -1, 1))
            az = np.where(az < 0, -np.pi - az, np.pi - az) if back else az
            # the simulator wants the state at mid-frame
            out.append((r + v * (wf.dwell_time / 2 - tb), v, np.degrees(az), np.degrees(el), amp))
        self.last["scatterers"] += sum(len(o[0]) for o in out)
        return Scatterers(*(np.concatenate(x) for x in zip(*out)))


def _cell(wf) -> float:
    """What the recording can resolve in range (a recording made for phase noise is longer than the radar's own)."""
    if not wf.measures_range:
        return np.inf
    return getattr(getattr(wf, "base", wf), "recorded_cell", wf.range_resolution)


def _merge(wf, h: _Hits, duration: float, beam: float = np.inf):
    """Put the hits on a coarse grid of range, velocity and direction without changing what the radar records.

    Moving a hit to the nearest grid point is not good enough: a slanted surface is nearly silent only because
    its parts cancel, and small errors spoil that. So every hit is shared between the four nearest points in
    each direction, with the weights of cubic (Lagrange) interpolation and its own exact phase at the middle
    of the band and of the antenna. Over the whole band, antenna and time the result is off by about 0.05 %.
    A turning ``beam`` (its width in radians) weights every direction differently, so then the grid is finer.
    """
    lam = wf.wavelength
    pos = np.asarray(wf.positions)
    # (value, grid step = 1/8 of what the radar can resolve, phase turned per unit)
    axes = [
        (h.range, _cell(wf) / 8, -4 * np.pi / lam),
        (h.velocity, lam / (2 * duration) / 8, 0.0),
    ]
    around, up = h.direction[:, 0], h.direction[:, 2]
    if np.isfinite(beam):
        around = np.arctan2(h.direction[:, 0], np.abs(h.direction[:, 1]))  # even steps of angle, also far off to the side
        step = min(lam / max(float(np.ptp(pos, axis=0).max()), 1e-9) / 8, beam / 12)
        axes += [(around, step, 0.0), (up, step, 0.0)]
    else:
        for k, x in ((0, around), (1, up)):
            span = np.ptp(pos[:, k])
            middle = 0.5 * (pos[:, k].max() + pos[:, k].min())
            axes.append((x, lam / span / 8 if span > 0 else np.inf, 2 * np.pi * middle / lam))
    n = len(h.range)
    many = [np.ptp(x) / step > 0.01 for x, step, _ in axes]
    plain = (h.range, h.velocity, around, up, h.amplitude)
    amp, origin, sizes, place, share = h.amplitude, [], [], [], []
    for (x, step, turn), spread in zip(axes, many):
        if not spread:
            node = 0.5 * (x.min() + x.max())
            amp = amp * np.exp(1j * turn * (x - node))
            origin.append(node)
            sizes.append(1)
            continue
        first = math.floor(x.min() / step) - 1
        q = x / step - first
        i = np.floor(q).astype(np.int64)
        f = q - i
        w = np.stack(
            [-f * (f - 1) * (f - 2) / 6, (f + 1) * (f - 1) * (f - 2) / 2, -(f + 1) * f * (f - 2) / 2, (f + 1) * f * (f - 1) / 6],
            1,
        )
        i = i[:, None] + np.arange(-1, 3)
        origin.append(first)
        sizes.append(int(i.max()) + 1)
        place.append(i)
        share.append(w * np.exp(1j * turn * step * (q[:, None] - i)))
    cells = math.prod(sizes)
    if cells > 5e6 or not place:  # (nothing to spread: one point holds everything)
        if place:
            return plain
        return tuple(np.array([o]) for o in origin) + (np.array([amp.sum()]),)
    real, imag = np.zeros(cells), np.zeros(cells)
    wide = [size for size in sizes if size > 1]
    batch = max(1, 4_000_000 // 4 ** len(place))
    for k in range(0, n, batch):
        code, a = np.zeros((len(amp[k : k + batch]), 1), dtype=np.int64), amp[k : k + batch, None]
        for i, w, size in zip(place, share, wide):
            code = (code[:, :, None] * size + i[k : k + batch, None, :]).reshape(len(a), -1)
            a = (a[:, :, None] * w[k : k + batch, None, :]).reshape(len(a), -1)
        code, a = code.ravel(), a.ravel()
        real += np.bincount(code, a.real, cells)
        imag += np.bincount(code, a.imag, cells)
    nodes = np.flatnonzero((real != 0) | (imag != 0))
    total = (real + 1j * imag)[nodes]
    if len(nodes) >= n:
        return plain
    out = []
    for (_, step, _), o, size in zip(axes[::-1], origin[::-1], sizes[::-1]):
        nodes, i = np.divmod(nodes, size)
        out.append(np.full(len(i), o) if size == 1 else (i + o) * step)
    return (*out[::-1], total)


from .shapes3d_vehicles import car, quadcopter  # noqa: E402  (they are built from the pieces above)
