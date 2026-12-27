"""What edges send back, against the exact half-plane and a brute-force solution (method of moments, 2-D).

The reference numbers are echo widths in dB re one wavelength of a strip and a square bar, 4 wavelengths wide, from an
independent program that agrees with the exact series for a round cylinder within 0.003 dB.
"""

import math

import numpy as np
import pytest

from radarbench.shapes3d import C, box, cylinder, plate, rcs, sphere

LAM = 0.03
L = 60 * LAM
STRIP = np.array([12, 20, 28, 36, 44, 52, 60, 68, 76])
BAR = np.array([4, 12, 20, 28, 36, 44])


def width_db(mesh, *angles, **k):
    """Echo width of a long object in wavelengths, from its RCS: sigma = 2 L^2 / wavelength * width."""
    return 10 * np.log10(rcs(mesh, C / LAM, *angles, bounces=1, **k) / (2 * L * L))


def test_field_along_the_edges():
    strip = [4.57, -0.78, -3.52, -4.37, -4.87, -6.53, -7.86, -7.41, -7.86]
    bar = [15.02, 4.67, -0.32, -3.02, -2.69, -3.09]
    np.testing.assert_allclose(width_db(plate(4 * LAM, L), STRIP), strip, atol=0.3)
    np.testing.assert_allclose(width_db(box(4 * LAM, 4 * LAM, L), BAR), bar, atol=0.3)
    assert np.max(abs(width_db(plate(4 * LAM, L), STRIP, edges=False) - strip)) > 3


def test_field_across_the_edges_is_better_than_surfaces_alone():
    """Waves from edge to edge are left out, so this is not as close; see docs/shapes3d.md."""
    ref = [14.84, 5.44, 0.85, -10.38, -1.74, -0.85]
    error = [
        np.sqrt(np.mean((width_db(box(4 * LAM, 4 * LAM, L), BAR, polarization="h", edges=e) - ref) ** 2)) for e in (False, True)
    ]
    assert error[1] < 0.75 * error[0] and error[1] < 3


def test_receiver_somewhere_else():
    got = width_db(box(4 * LAM, 4 * LAM, L), 20.0, listener_azimuth_deg=np.array([-60, -40, -20, 0, 40]))
    np.testing.assert_allclose(got, [-3.59, 3.15, 19.49, 6.55, -5.79], atol=0.4)


def test_sheet_seen_edge_on():
    """Exact for a half-plane with the field along its edge: L^2 / pi. The surface alone is silent."""
    assert rcs(plate(4 * LAM, L), C / LAM, 89.99) == pytest.approx(L * L / math.pi, rel=0.01)
    assert rcs(plate(4 * LAM, L), C / LAM, 89.99, edges=False) < 1e-4


def test_curved_surfaces_and_folds_that_are_not_there_have_no_edges():
    assert not len(sphere(0.15)._edges()[0])
    assert len(plate(1, 1)._edges()[0]) == 4  # not the line between its two triangles
    assert len(box(1, 1, 1)._edges()[0]) == 12
    ends = cylinder(0.1, 0.5)._edges()[0]
    assert np.allclose(abs(ends[..., 2]), 0.25)  # only its two round rims
