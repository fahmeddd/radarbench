"""What the edges of a metal shape send back, on top of its surfaces.

From first principles
---------------------
A radar wave drives electric current in metal, and that current sends out the echo. *Physical optics*, the
surface sum in :mod:`radarbench.shapes3d`, takes the current of an endless mirror and lets it simply stop at an
edge. Real current cannot do that: near the edge it piles up and flows round it, and this extra current sends
out a wave of its own. Where a surface glints, the extra wave is lost in the glint. Where no surface faces the
radar, it is all there is.

For one straight, endless edge between two flat faces (a *wedge*) the whole answer is known exactly (Sommerfeld
1896, Keller 1962). So the edge's own part is

    exact wedge  -  what the surface sum already counted for the same two faces.

Each of the two terms grows without limit in the directions of the mirror reflection and of the shadow's border,
but they grow in the same way, so the difference stays small everywhere. This is Ufimtsev's *physical theory of
diffraction* (1957). A real edge has a length, so it is treated as a line of small sources, each as strong as the
endless edge would be per metre (*equivalent edge currents*; Knott and Senior, 1974).

The strength depends on how the wave's electric field lies: along the edge it drives the current directly
(coefficient ``f``); across the edge it is the magnetic field along the edge that counts (``g``).

What is left out: waves that go from one edge to another, corners where edges end, and edges of anything but
bare metal.
"""

from __future__ import annotations

import math

import numpy as np

#: Two faces that bend less than this (degrees) are one curved surface cut into flat pieces, not an edge.
SMOOTH_DEG = 30.0


def find_edges(mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sharp edges of a mesh: ``(ends (E, 2, 3), into_a (E, 3), into_b (E, 3))``.

    ``into_a`` and ``into_b`` point from the edge along its two faces, square to it. For the rim of a sheet,
    which has one face, ``into_b`` is zero.
    """
    tri = mesh.vertices[mesh.faces]
    fine = 1e-9 * max(float(np.ptp(tri)), 1e-9)
    spots, number = np.unique(np.round(tri.reshape(-1, 3) / fine), axis=0, return_inverse=True)
    face = number.reshape(-1, 3)
    good = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-14
    face = face[good]
    face = face[np.sort(np.unique(np.sort(face, axis=1), axis=0, return_index=True)[1])]  # a face listed twice is one
    place = spots * fine
    sides = np.concatenate([face[:, [0, 1, 2]], face[:, [1, 2, 0]], face[:, [2, 0, 1]]])  # end, end, opposite corner
    ends = np.sort(sides[:, :2], axis=1)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    ends, third = ends[order], sides[order, 2]
    first = np.flatnonzero(np.r_[True, np.any(np.diff(ends, axis=0) != 0, axis=1)])
    count = np.diff(np.r_[first, len(ends)])
    first, count = first[count <= 2], count[count <= 2]  # three or more faces on one line are not a wedge
    p = place[ends[first]]
    along = p[:, 1] - p[:, 0]
    along /= np.linalg.norm(along, axis=1, keepdims=True)

    def into(corner):
        d = place[corner] - p[:, 0]
        d = d - np.einsum("ij,ij->i", d, along)[:, None] * along
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)

    a = into(third[first])
    b = np.where((count == 2)[:, None], into(third[np.minimum(first + 1, len(third) - 1)]), 0.0)
    flat = (count == 2) & (np.einsum("ij,ij->i", a, b) < -math.cos(math.radians(SMOOTH_DEG)))
    return p[~flat], a[~flat], b[~flat]


def _wedge(n, out, back):
    """Exact wedge of outer angle ``n`` pi, both angles from its first face: the terms ``(x, y)`` of Keller."""
    s, c = np.sin(np.pi / n) / n, np.cos(np.pi / n)
    return s / (c - np.cos((back - out) / n)), s / (c - np.cos((back + out) / n))


def _surface(out, back):
    """What the surface sum counts for one lit face, both angles from that face, in the same two terms."""
    return -0.5 * np.tan((back - out) / 2), -0.5 * np.tan((back + out) / 2)


def edge_strength(n, out, back) -> tuple[np.ndarray, np.ndarray]:
    """``(f, g)``: strength of an edge's own wave for the electric and for the magnetic field along the edge.

    ``n`` pi is the angle of the free space round the edge (2 for the rim of a sheet, 1.5 for a box); ``out`` and
    ``back`` are the angles (rad) from the first face toward the transmitter and toward the receiver.
    """
    # exactly on a mirror or shadow border both terms are infinite; step aside by far less than it matters
    out, back = out + 1.3e-5, back + 2.9e-5
    x, y = _wedge(n, out, back)
    for turned in (False, True):
        o, b = (n * np.pi - out, n * np.pi - back) if turned else (out, back)
        lit = (o < np.pi) & (b < np.pi)
        xs, ys = _surface(o, b)
        x, y = x - np.where(lit, xs, 0.0), y - np.where(lit, ys, 0.0)
    return x - y, x + y


def edge_echo(along, into_a, into_b, u1, e1, u2, e2) -> np.ndarray:
    """Echo per metre of edge, as complex sqrt(RCS), before the phase of the path.

    ``u1``, ``u2`` : direction of travel from the transmitter, and from the receiver, to the edge.
    ``e1``, ``e2`` : the electric fields they send (a radar hears exactly as it sends).
    """
    dot = lambda p, q: np.einsum("ij,ij->i", p, q)  # noqa: E731
    rim = ~into_b.any(axis=1)
    side = into_b - dot(into_b, into_a)[:, None] * into_a
    size = np.linalg.norm(side, axis=1, keepdims=True)
    side = np.where(size > 1e-9, -side / np.maximum(size, 1e-30), np.cross(along, into_a))  # away from the second face
    n = np.where(rim, 2.0, 2.0 - np.arccos(np.clip(dot(into_a, into_b), -1, 1)) / np.pi)
    angle = lambda u: np.mod(np.arctan2(-dot(u, side), -dot(u, into_a)), 2 * np.pi)  # noqa: E731
    out, back = angle(u1), angle(u2)
    outside = (out < n * np.pi) & (back < n * np.pi)  # else this side of the fold is an inner corner: left to the rays
    f, g = edge_strength(n, np.where(outside, out, 1.0), np.where(outside, back, 1.0))
    h1, h2 = np.cross(u1, e1), np.cross(u2, e2)
    slant = np.sqrt(np.clip(1 - dot(u1, along) ** 2, 0, 1) * np.clip(1 - dot(u2, along) ** 2, 0, 1))
    wave = f * dot(e1, along) * dot(e2, along) - g * dot(h1, along) * dot(h2, along)
    # an endless line of sources of strength s per metre adds up to the wedge's wave when s = f / (2 pi)
    return np.where(outside & (slant > 1e-6), wave / np.maximum(slant, 1e-6), 0.0) / math.sqrt(math.pi)
