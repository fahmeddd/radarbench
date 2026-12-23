"""Checks that the ported angle methods give their reference libraries' answers.

The ports (:mod:`radarbench.angle_doatools` from doatools.py, :mod:`radarbench.angle_cleansc` from
Acoular, :mod:`radarbench.angle_srp` from pyroomacoustics) claim one thing: *on the same inputs they
return what the library returns*. This module makes that check repeatable:

* :func:`make_scenario` draws a random array scenario (sources, snapshots, noise) from a seed;
* :func:`port_outputs` runs every port on it (needs only RadarBench);
* :func:`reference_outputs` runs the libraries on the same inputs (needs doatools.py, Acoular and
  pyroomacoustics importable; doatools.py is not on PyPI, so put its source folder on ``sys.path``);
* :func:`compare` applies the tolerances of ``tests/evidence/beamforming/bar.json`` and lists every mismatch.

``tests/evidence/angle_ports/golden.json`` holds the libraries' outputs for :data:`GOLDEN_SCENARIOS`
(written by ``benchmarks/angle_ports_golden.py``), so ``tests/test_angle_ports.py`` checks the ports
without the libraries. An independent reviewer runs :func:`lockstep` with a fresh seed and layout of
their own choosing: that is the untouched test of the port claim.

Grid conventions used for the libraries: doatools' own default grid (``size`` points from -90 deg up
to, not including, +90 deg, in radians); for Acoular and pyroomacoustics a grid of RadarBench azimuths
``theta`` with steering ``exp(j 2 pi x sin(theta) / lambda)``. pyroomacoustics measures azimuth
``phi`` from the array axis, so ``phi = 90 deg - theta``, and its frequency bin is chosen so that its
mode vectors equal RadarBench's steering vectors (``c = 1``, ``fs = nfft``, bin 1: ``lambda = 1``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: Tolerances (tests/evidence/beamforming/bar.json).
TOL = {"spectrum_rel": 1e-9, "angle_deg": 1e-6, "crb_rel": 1e-9, "cov_rel": 1e-12, "cleansc_rel": 1e-6}

#: Scenarios of the golden file: (seed, n_elements, n_sources, n_snapshots, snr_db, coherent).
GOLDEN_SCENARIOS = (
    (1, 8, 1, 1, 10.0, False),
    (2, 8, 1, 9, -5.0, False),
    (3, 8, 2, 27, 10.0, False),
    (4, 8, 2, 27, 30.0, True),
    (5, 8, 2, 100, 20.0, False),
    (6, 8, 3, 100, 15.0, False),
    (7, 4, 1, 27, 0.0, False),
    (8, 4, 2, 9, 20.0, False),
    (9, 10, 2, 27, 5.0, False),
    (10, 10, 3, 9, 25.0, True),
    (11, 10, 1, 100, -5.0, False),
    (12, 8, 2, 9, 0.0, True),
)
DOATOOLS_GRID_SIZE = 90
ACOUSTIC_GRID_DEG = np.arange(-60.0, 60.0 + 1e-9, 1.0)
GOLDEN_PATH = Path(__file__).resolve().parents[2] / "tests" / "evidence/angle_ports/golden.json"


def make_scenario(
    seed: int,
    n_elements: int = 8,
    n_sources: int = 2,
    n_snapshots: int = 27,
    snr_db=10.0,
    coherent: bool = False,
    spacing: float = 0.5,
) -> dict:
    """A random scenario: source angles drawn in +-50 deg at least 3 deg apart, complex Gaussian signals
    (one shared waveform with random fixed phases if ``coherent``), unit noise. Wavelength 1. ``snr_db``:
    one value for every source, or one per source."""
    rng = np.random.default_rng(seed)
    while True:
        th = np.sort(rng.uniform(-50, 50, n_sources))
        if n_sources == 1 or np.min(np.diff(th)) >= 3.0:
            break
    x = np.arange(n_elements) * spacing
    a = np.exp(2j * np.pi * np.outer(np.sin(np.radians(th)), x))  # (K, M)
    amp = np.sqrt(10 ** (np.broadcast_to(np.asarray(snr_db, dtype=float), (n_sources,)) / 10))  # per source
    if coherent:
        s = (rng.standard_normal((n_snapshots, 1)) + 1j * rng.standard_normal((n_snapshots, 1))) / np.sqrt(2)
        s = s * np.exp(1j * rng.uniform(0, 2 * np.pi, n_sources))[None, :]
    else:
        s = (
            rng.standard_normal((n_snapshots, n_sources)) + 1j * rng.standard_normal((n_snapshots, n_sources))
        ) / np.sqrt(2)
    s = s * amp
    noise = (
        rng.standard_normal((n_snapshots, n_elements)) + 1j * rng.standard_normal((n_snapshots, n_elements))
    ) / np.sqrt(2)
    X = s @ a + noise
    R = X.T @ X.conj() / n_snapshots
    p_hat = s.T @ s.conj() / n_snapshots
    x0 = th + rng.uniform(-1.5, 1.5, n_sources)  # ML starting angles (deg)
    snr = float(snr_db) if np.ndim(snr_db) == 0 else [float(v) for v in snr_db]
    return {
        "seed": seed,
        "m": n_elements,
        "k": n_sources,
        "T": n_snapshots,
        "snr_db": snr,
        "coherent": coherent,
        "d": spacing,
        "wavelength": 1.0,
        "angles_deg": th,
        "X": X,
        "R": R,
        "P_hat": p_hat,
        "x0_deg": x0,
    }


def _source_powers(sc) -> np.ndarray:
    """Per-source power (linear, noise = 1) as a vector of length K."""
    return np.array(np.broadcast_to(10 ** (np.asarray(sc["snr_db"], dtype=float) / 10), (sc["k"],)))


def _sv(sc, grid_deg):
    x = np.arange(sc["m"]) * sc["d"]
    return np.exp(2j * np.pi * np.outer(np.sin(np.radians(grid_deg)), x))


def _try(fn):
    """``fn()``, or ``"error: <exception type>"`` if it raises (both sides must then raise the same)."""
    try:
        return fn()
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
        return f"error: {type(e).__name__}"


def _est(res):
    ok, s = res[0], res[1]
    if not ok:
        return None
    loc = np.asarray(getattr(s, "locations", s), dtype=float)
    return np.sort(np.degrees(loc)).tolist()


def port_outputs(sc: dict) -> dict:
    """Every port on scenario ``sc`` (RadarBench only)."""
    from .. import angle as rba
    from .. import angle_doatools as dt
    from ..angle_cleansc import clean_sc
    from ..angle_srp import srp_phat_spectrum

    R, m, k, T, lam, d = sc["R"], sc["m"], sc["k"], sc["T"], sc["wavelength"], sc["d"]
    loc = dt.ula_locations(m, d)
    grid = dt.search_grid(DOATOOLS_GRID_SIZE)
    out = {}
    en = dt.get_noise_subspace(R, k)
    spectra = {
        "bartlett": lambda A: dt.f_bartlett(A, R),
        "mvdr": lambda A: dt.f_mvdr(A, R),
        "music": lambda A: dt.f_music(A, en),
        "minnorm": lambda A: dt.min_norm_spectrum(A, R, k),
    }
    for name, f in spectra.items():
        ok, e, sp = dt.spectrum_estimate(f, loc, lam, k, grid=grid, return_spectrum=True)
        out[f"dt_{name}_spec"] = sp.tolist()
        out[f"dt_{name}_est"] = _est((ok, e))
        out[f"dt_{name}_est_refined"] = _est(dt.spectrum_estimate(f, loc, lam, k, grid=grid, refine_estimates=True))
    out["dt_root_music"] = _est(dt.root_music_1d(R, k, lam, d))
    for form in ("ls", "tls"):
        out[f"dt_esprit_{form}_none"] = _est(dt.esprit_1d(R, k, lam, d, formulation=form, row_weights="none"))
        disp = m // 2
        if k <= m - disp:
            out[f"dt_esprit_{form}_default_disp{disp}"] = _est(
                dt.esprit_1d(R, k, lam, d, displacement=disp, formulation=form)
            )
    for l in (1, 2, 3):
        for fb in (False, True):
            if m - l + 1 > k:
                r = dt.spatial_smooth(R, l, fb)
                out[f"dt_ss_{l}_{int(fb)}"] = [r.real.tolist(), r.imag.tolist()]
    out["dt_mdl"], out["dt_aic"] = _try(lambda: dt.mdl(R, T)), _try(lambda: dt.aic(R, T))
    x0 = np.radians(sc["x0_deg"])
    for name, fn in (("cml", dt.cml_estimate), ("aml", dt.aml_estimate), ("wsf", dt.wsf_estimate)):
        if k < m:
            out[f"dt_{name}"] = _est(fn(R, x0, loc, lam))
    th = np.radians(sc["angles_deg"])
    p = _source_powers(sc)
    out["crb_sto"] = dt.crb_sto_farfield_1d(loc, th, lam, p, 1.0, T).tolist()
    out["crb_stouc"] = dt.crb_stouc_farfield_1d(loc, th, lam, p, 1.0, T).tolist()
    try:
        cd = dt.crb_det_farfield_1d(loc, th, lam, sc["P_hat"], 1.0, T)
        out["crb_det"] = cd.tolist()
    except np.linalg.LinAlgError:
        out["crb_det"] = None
    st = _sv(sc, ACOUSTIC_GRID_DEG)
    cmap = clean_sc(R, st / m)
    nz = np.flatnonzero(cmap)
    out["cleansc_idx"], out["cleansc_val"] = nz.tolist(), cmap[nz].tolist()
    out["srp_spec"] = srp_phat_spectrum(sc["X"], st).tolist()
    out["rb_music_spec"] = rba.music_spectrum(R, st, k).tolist()  # RadarBench's own MUSIC (compare-only)
    return out


def _restore_numpy_aliases():
    """doatools.py (2018) uses ``np.complex_``, ``np.float_`` and ``np.Inf``, which NumPy 2 removed;
    put the aliases back (only when the reference is run)."""
    for name, val in (("complex_", np.complex128), ("Inf", np.inf), ("float_", np.float64)):
        if not hasattr(np, name):
            setattr(np, name, val)


def reference_available() -> dict:
    """Which reference libraries can be imported: ``{"doatools": bool, "acoular": bool, "pyroomacoustics": bool}``."""
    import importlib.util

    return {n: importlib.util.find_spec(n) is not None for n in ("doatools", "acoular", "pyroomacoustics")}


def _acoular_clean_sc(R, st):
    import acoular as ac

    ac.config.global_caching = "none"

    class _Steer(ac.SteeringVector):
        """Acoular steering object returning given steering vectors (Acoular's 'custom' path)."""

        def steer_vector(self, f, ind=None):
            tab = self.__dict__["_table"]
            if ind is None:
                return tab
            if not isinstance(ind, np.ndarray):
                return tab[ind][np.newaxis]
            return tab[ind]

    m, g = R.shape[0], st.shape[0]
    mics = ac.MicGeom(pos_total=np.vstack([np.arange(m) * 0.5, np.zeros(m), np.zeros(m)]))
    grid = ac.ImportGrid(pos=np.vstack([np.arange(g, dtype=float), np.ones(g), np.ones(g)]))
    sv = _Steer(grid=grid, mics=mics)
    sv.__dict__["_table"] = np.ascontiguousarray(st)
    fd = ac.PowerSpectraImport(csm=np.array(R, dtype=complex)[None].copy(), frequencies=np.array([1000.0]))
    bf = ac.BeamformerCleansc(freq_data=fd, steer=sv)
    return np.asarray(bf.result[0], dtype=float)


def _pra_spectra(sc):
    import pyroomacoustics as pra

    m, d = sc["m"], sc["d"]
    nfft = fs = 16
    phi = np.radians(90.0 - ACOUSTIC_GRID_DEG)
    L = np.vstack([np.arange(m) * d, np.zeros(m)])
    Xp = np.zeros((m, nfft // 2 + 1, sc["T"]), complex)
    Xp[:, 1, :] = sc["X"].T
    out = {}
    for key, cls in (("srp_spec", pra.doa.SRP), ("pra_music_spec", pra.doa.MUSIC)):
        doa = cls(L, fs, nfft, c=1.0, num_src=sc["k"], azimuth=phi)
        doa.locate_sources(Xp, freq_bins=[1])
        theta = 90.0 - np.degrees(doa.grid.azimuth)
        out[key] = doa.grid.values[np.argsort(theta)].tolist()
    return out


def reference_outputs(sc: dict, libraries=("doatools", "acoular", "pyroomacoustics")) -> dict:
    """The reference libraries on scenario ``sc`` (the same keys as :func:`port_outputs`)."""
    out = {}
    R, m, k, T, lam, d = sc["R"], sc["m"], sc["k"], sc["T"], sc["wavelength"], sc["d"]
    if "doatools" in libraries:
        _restore_numpy_aliases()
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import doatools.estimation as est
            import doatools.model as model
            import doatools.performance as perf
        ula = model.UniformLinearArray(m, d)
        grid = est.FarField1DSearchGrid(size=DOATOOLS_GRID_SIZE)
        for name, cls in (
            ("bartlett", est.BartlettBeamformer),
            ("mvdr", est.MVDRBeamformer),
            ("music", est.MUSIC),
            ("minnorm", est.MinNorm),
        ):
            e = cls(ula, lam, grid)
            res = e.estimate(R, k, return_spectrum=True)
            out[f"dt_{name}_spec"] = np.asarray(res[-1]).tolist()
            out[f"dt_{name}_est"] = _est(res)
            out[f"dt_{name}_est_refined"] = _est(cls(ula, lam, grid).estimate(R, k, refine_estimates=True))
        out["dt_root_music"] = _est(est.RootMUSIC1D(lam).estimate(R, k, d))
        for form in ("ls", "tls"):
            out[f"dt_esprit_{form}_none"] = _est(
                est.Esprit1D(lam).estimate(R, k, d, formulation=form, row_weights="none")
            )
            disp = m // 2
            if k <= m - disp:
                out[f"dt_esprit_{form}_default_disp{disp}"] = _est(
                    est.Esprit1D(lam).estimate(R, k, d, displacement=disp, formulation=form)
                )
        for l in (1, 2, 3):
            for fb in (False, True):
                if m - l + 1 > k:
                    r = est.preprocessing.spatial_smooth(R, l, fb)
                    out[f"dt_ss_{l}_{int(fb)}"] = [r.real.tolist(), r.imag.tolist()]
        out["dt_mdl"] = _try(lambda: int(est.source_number.mdl(R, T)))
        out["dt_aic"] = _try(lambda: int(est.source_number.aic(R, T)))
        x0 = np.radians(sc["x0_deg"])
        for name, cls in (("cml", est.ml.CMLEstimator), ("aml", est.ml.AMLEstimator), ("wsf", est.ml.WSFEstimator)):
            if k < m:
                out[f"dt_{name}"] = _est(cls(ula, lam).estimate(R, model.FarField1DSourcePlacement(x0)))
        src = model.FarField1DSourcePlacement(np.radians(sc["angles_deg"]))
        p = _source_powers(sc)
        out["crb_sto"] = perf.crb_sto_farfield_1d(ula, src, lam, p, 1.0, T).tolist()
        out["crb_stouc"] = perf.crb_stouc_farfield_1d(ula, src, lam, p, 1.0, T).tolist()
        try:
            out["crb_det"] = perf.crb_det_farfield_1d(ula, src, lam, sc["P_hat"], 1.0, T).tolist()
        except np.linalg.LinAlgError:
            out["crb_det"] = None
    if "acoular" in libraries:
        cmap = _acoular_clean_sc(R, _sv(sc, ACOUSTIC_GRID_DEG) / m)
        nz = np.flatnonzero(cmap)
        out["cleansc_idx"], out["cleansc_val"] = nz.tolist(), cmap[nz].tolist()
    if "pyroomacoustics" in libraries:
        out.update(_pra_spectra(sc))
    return out


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)  # real or complex
    if a.shape != b.shape:
        return np.inf
    den = np.max(np.abs(b)) if b.size else 0.0
    return float(np.max(np.abs(a - b)) / den) if den > 0 else float(np.max(np.abs(a - b)) if a.size else 0.0)


#: Cross-platform tolerances of the golden-file test (see :func:`compare`, ``portable=True``).
PORTABLE_TOL = {"ml_deg": 1e-3, "ml_skips_per_scenario": 3, "high_snr_spectrum_rel": 1e-8}
ML_KEYS = ("dt_cml", "dt_aml", "dt_wsf")


def compare(port: dict, ref: dict, portable: bool = False, singular: bool = False) -> dict:
    """``{key: (difference, tolerance, ok)}`` for every key both have; ``"rb_music_spec"`` (RadarBench's
    own MUSIC) is compared with pyroomacoustics' MUSIC.

    ``portable=False`` (default): the bar's tolerances, for a port and a library run on the same machine.
    ``portable=True``: the golden-file test, whose reference was written on another machine. Last-digit
    differences in BLAS and libm between platforms are amplified by optimisers and eigensolvers, so
    there: CML/AML/WSF angles within 1e-3 deg, and a run that either side reports as an abnormal optimiser
    termination (no answer) is skipped, at most once per ML method (CML, AML, WSF) per scenario (key
    ``"ml_skipped"``); CRB errors are measured against ``sqrt(C_ii C_jj)`` instead of ``|C_ij|`` (near-zero
    off-diagonal terms); MUSIC and MVDR spectra within 1e-8 relative; with ``singular`` (fewer snapshots than
    elements, so the sample covariance has exactly-zero eigenvalues that come out as rounding noise) the MDL/AIC
    source counts are not compared. Everything else as in the bar."""
    res = {}
    skipped = []
    for key, rv in ref.items():
        pk = "rb_music_spec" if key == "pra_music_spec" else key
        if pk not in port:
            continue
        pv = port[pk]
        if key == "cleansc_val":
            continue
        if key == "cleansc_idx":
            ok_idx = list(pv) == list(rv)
            diff = _rel(port["cleansc_val"], ref["cleansc_val"]) if ok_idx else np.inf
            res[key] = (diff, TOL["cleansc_rel"], bool(ok_idx and diff <= TOL["cleansc_rel"]))
            continue
        if isinstance(rv, str) or isinstance(pv, str):
            res[key] = (0.0 if rv == pv else np.inf, 0.0, rv == pv)
            continue
        if portable and key in ML_KEYS and (rv is None or pv is None):
            skipped.append(key)
            continue
        if rv is None or pv is None:
            res[key] = (0.0 if rv is None and pv is None else np.inf, 0.0, rv is None and pv is None)
            continue
        if key.endswith("_spec"):
            tol = TOL["spectrum_rel"]
            if portable and key in ("dt_music_spec", "dt_mvdr_spec", "pra_music_spec"):
                tol = PORTABLE_TOL["high_snr_spectrum_rel"]
            diff = _rel(pv, rv)
        elif key.startswith("crb"):
            tol = TOL["crb_rel"]
            a, b = np.asarray(pv, float), np.asarray(rv, float)
            if portable:  # each element against sqrt(C_ii C_jj)
                dg = np.sqrt(np.abs(np.diag(b)))
                scale = np.outer(dg, dg)
            else:
                # element by element, relative; an element that is exactly 0 in the reference (an
                # off-diagonal term of uncorrelated sources) is measured against the largest element
                scale = np.where(b != 0, np.abs(b), np.max(np.abs(b)))
            diff = float(np.max(np.abs(a - b) / scale))
        elif key.startswith("dt_ss"):
            tol = TOL["cov_rel"]
            diff = _rel(np.asarray(pv[0]) + 1j * np.asarray(pv[1]), np.asarray(rv[0]) + 1j * np.asarray(rv[1]))
        elif key in ("dt_mdl", "dt_aic"):
            if portable and singular:
                continue  # fewer snapshots than elements: the smallest eigenvalues are rounding noise
            tol, diff = 0.0, float(abs(int(pv) - int(rv)))
        else:
            tol = PORTABLE_TOL["ml_deg"] if portable and key in ML_KEYS else TOL["angle_deg"]
            a, b = np.asarray(pv, float), np.asarray(rv, float)
            if a.shape != b.shape:
                diff = np.inf
            else:
                both_nan = np.isnan(a) & np.isnan(b)
                diff = float(np.max(np.where(both_nan, 0.0, np.abs(a - b)), initial=0.0))
        res[key] = (diff, tol, bool(diff <= tol))
    if portable:
        n = len(skipped)
        res["ml_skipped"] = (
            float(n),
            float(PORTABLE_TOL["ml_skips_per_scenario"]),
            n <= PORTABLE_TOL["ml_skips_per_scenario"],
        )
    return res


def scenario_from_tuple(t) -> dict:
    seed, m, k, T, snr, coh = t
    return make_scenario(seed, m, k, T, snr, coh)


def scenario_to_json(sc: dict) -> dict:
    """The inputs of a scenario, stored exactly (``repr`` floats round-trip), for the golden file."""
    c = lambda z: [np.real(z).tolist(), np.imag(z).tolist()]  # noqa: E731
    return {
        "m": sc["m"],
        "k": sc["k"],
        "T": sc["T"],
        "snr_db": sc["snr_db"],
        "coherent": sc["coherent"],
        "d": sc["d"],
        "wavelength": sc["wavelength"],
        "angles_deg": np.asarray(sc["angles_deg"]).tolist(),
        "x0_deg": np.asarray(sc["x0_deg"]).tolist(),
        "X": c(sc["X"]),
        "R": c(sc["R"]),
        "P_hat": c(sc["P_hat"]),
    }


def scenario_from_json(d: dict) -> dict:
    """Inverse of :func:`scenario_to_json`: the stored inputs, used as they are (no random draw)."""
    c = lambda v: np.asarray(v[0], dtype=float) + 1j * np.asarray(v[1], dtype=float)  # noqa: E731
    sc = {k: d[k] for k in ("m", "k", "T", "snr_db", "coherent", "d", "wavelength")}
    sc.update(
        seed=None,
        angles_deg=np.asarray(d["angles_deg"], float),
        x0_deg=np.asarray(d["x0_deg"], float),
        X=c(d["X"]),
        R=c(d["R"]),
        P_hat=c(d["P_hat"]),
    )
    return sc


def load_golden(path=GOLDEN_PATH) -> dict:
    return json.loads(Path(path).read_text())


def lockstep(
    seed: int,
    n_elements: int = 8,
    n_sources: int = 2,
    n_snapshots: int = 27,
    snr_db=10.0,
    coherent: bool = False,
    libraries=None,
) -> dict:
    """Port against library on one fresh scenario: ``{"mismatches": [...], "checked": n, "results": {...}}``.
    ``snr_db`` may be one value or one per source; ``libraries`` defaults to those importable."""
    sc = make_scenario(seed, n_elements, n_sources, n_snapshots, snr_db, coherent)
    avail = reference_available()
    libs = tuple(n for n, ok in avail.items() if ok) if libraries is None else tuple(libraries)
    res = compare(port_outputs(sc), reference_outputs(sc, libs))
    return {"mismatches": [k for k, v in res.items() if not v[2]], "checked": len(res), "results": res}


def scenario_from_snapshots(X, n_sources: int, angles_deg, spacing: float = 0.5) -> dict:
    """A scenario built from recorded snapshots ``X`` (T, M) (e.g. the TI pair snapshots), so the ports
    and the libraries can be compared on real data. ``angles_deg`` (e.g. the camera truth) set the CRB
    evaluation point and, offset by 0.5 deg, the ML start; the CRB uses a nominal 10 dB."""
    X = np.atleast_2d(np.asarray(X))
    T, m = X.shape
    th = np.sort(np.asarray(angles_deg, dtype=float))
    return {
        "seed": None,
        "m": m,
        "k": n_sources,
        "T": T,
        "snr_db": 10.0,
        "coherent": False,
        "d": spacing,
        "wavelength": 1.0,
        "angles_deg": th,
        "X": X,
        "R": X.T @ X.conj() / T,
        "P_hat": np.eye(n_sources) * 10.0,
        "x0_deg": th + 0.5,
    }
