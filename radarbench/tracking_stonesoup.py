"""Optional backend: run Stone Soup's trackers on RadarBench detections.

Stone Soup is an open-source tracking framework (Dstl, MIT licence;
https://github.com/dstl/Stone-Soup). It is *not* a RadarBench dependency: install it
with ``pip install radarbench[stonesoup]`` (or ``pip install stonesoup``). This module
imports it only when a :class:`StoneSoupTracker` is created.

What it is for
--------------
A second, independently written tracker to cross-check RadarBench's own
:class:`radarbench.Tracker` on the same detections: if both give the same tracks,
differences in a result come from the detections; if they differ, from the tracker.
It is also a way to try Stone Soup's components (data associators, filters,
initiators and deleters) on real radar data without writing glue code.

First principles
----------------
A tracker needs four things: a *motion model* (how an object's state can change
between frames: here constant velocity plus random acceleration), a *measurement
model* (what the radar would measure for a given state: range, bearing and
range rate, i.e. Doppler), a *data associator* (which detection belongs to which
track) and *track management* (when a new run of detections becomes a track, and
when a track that stops getting detections ends). This adapter wires Stone Soup's
pieces for each:

* motion: two ``ConstantVelocity`` models (one per axis), ``sigma_a`` m/s^2 of
  random acceleration; with ``use_angle=False`` (range-Doppler maps, no angle) one
  ``ConstantVelocity`` model in range, state [range, range rate].
* measurement: ``CartesianToBearingRangeRate2D`` (bearing, range, range rate), with
  each detection's own uncertainties when it carries them; with ``use_angle=False``
  a linear model that measures [range, range rate] directly.
* filter: extended (``"ekf"``) or unscented (``"ukf"``) Kalman filter.
* association: ``"gnn"`` (``GNNWith2DAssignment``: the best one-to-one assignment,
  Mahalanobis distance, gate ``gate`` (chi-square, 3 components)) or ``"jpda"``
  (``JPDA`` with ``PDAHypothesiser``: each track is updated with a weighted mix of
  all detections in its gate, weights from the detection probability ``pd`` and the
  clutter density).
* initiation: ``MultiMeasurementInitiator``: a detection that no track took starts
  a *held* track, which is released (reported) once it has ``min_points``
  updates, and dropped if it goes ``init_max_misses`` frames without one.
  Unlike RadarBench's M-of-N rule the hits need not fall in a fixed window.
* deletion: ``UpdateTimeStepsDeleter``: a track ends after ``max_misses + 1``
  frames without a detection.

Coordinates: RadarBench measures angle from boresight towards +x (``x`` to the
side, ``y`` along boresight); Stone Soup's bearing is ``atan2(y, x)``. The state
here is ordered [boresight, its rate, side, its rate], so Stone Soup's bearing is
exactly RadarBench's ``angle_deg`` and no sign flips are needed. Returned tracks
are :class:`StoneSoupTrack` views with RadarBench's names (``range``,
``radial_velocity``, ``angle_deg``, ``state`` = [x, y, vx, vy]).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

_EPOCH = datetime(2000, 1, 1)


def _require():
    try:
        import stonesoup  # noqa: F401
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("StoneSoupTracker needs Stone Soup: pip install radarbench[stonesoup]") from e


@dataclass
class StoneSoupTrack:
    """A confirmed Stone Soup track with RadarBench's names.

    ``state`` is [x, y, vx, vy] (m, m/s; x to the side, y along boresight) for
    tracks with angle and NaN without; ``range``, ``radial_velocity`` (m/s,
    positive = receding) and ``angle_deg`` as in :class:`radarbench.Track`.
    ``age`` counts frames since the track's first detection.
    """

    id: int
    range: float
    radial_velocity: float
    angle_deg: float
    state: np.ndarray
    cov: np.ndarray
    age: int
    confirmed: bool = True
    kind: str = "xy"
    source: object = field(default=None, repr=False)


class StoneSoupTracker:
    """Stone Soup multi-target tracker with :class:`radarbench.Tracker`'s ``update`` interface.

    ``update(detections, t)`` takes a list of :class:`radarbench.Detection` and a time
    in seconds and returns the confirmed tracks as :class:`StoneSoupTrack`. Parameters
    with the same name as :class:`radarbench.Tracker`'s mean the same thing; see the
    module notes for the Stone Soup component behind each one.
    """

    def __init__(
        self,
        sigma_a: float = 2.0,
        range_std: float = 1.0,
        angle_std_deg: float = 1.5,
        velocity_std: float = 0.3,
        *,
        association: str = "gnn",
        filter: str = "ekf",
        use_angle: bool = True,
        gate: float = 11.34,
        min_points: int = 3,
        init_max_misses: int = 2,
        max_misses: int = 3,
        pd: float = 0.9,
        clutter_density: float = 1e-3,
        cross_velocity_std: float = 15.0,
    ):
        _require()
        if association not in ("gnn", "jpda"):
            raise ValueError("association must be 'gnn' or 'jpda'")
        if filter not in ("ekf", "ukf"):
            raise ValueError("filter must be 'ekf' or 'ukf'")
        self.sigma_a, self.range_std, self.angle_std, self.velocity_std = (
            sigma_a,
            range_std,
            math.radians(angle_std_deg),
            velocity_std,
        )
        self.association, self.filter, self.use_angle = association, filter, use_angle
        self.gate, self.min_points, self.init_max_misses, self.max_misses = (
            gate,
            min_points,
            init_max_misses,
            max_misses,
        )
        self.pd, self.clutter_density, self.cross_velocity_std = pd, clutter_density, cross_velocity_std
        self._build()
        self.tracks: set = set()
        self._ids: dict[str, int] = {}
        self._first: dict[str, datetime] = {}
        self._frames = 0
        self._born: dict[str, int] = {}

    # ---- wiring ---------------------------------------------------------------
    def _build(self) -> None:
        from stonesoup.dataassociator.neighbour import GNNWith2DAssignment
        from stonesoup.dataassociator.probability import JPDAwithEHM
        from stonesoup.deleter.time import UpdateTimeStepsDeleter
        from stonesoup.hypothesiser.distance import DistanceHypothesiser
        from stonesoup.hypothesiser.probability import PDAHypothesiser
        from stonesoup.initiator.simple import MultiMeasurementInitiator
        from stonesoup.measures import Mahalanobis
        from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
        from stonesoup.predictor.kalman import ExtendedKalmanPredictor, UnscentedKalmanPredictor
        from stonesoup.types.state import GaussianState
        from stonesoup.updater.kalman import ExtendedKalmanUpdater, UnscentedKalmanUpdater

        q = self.sigma_a**2
        if self.use_angle:
            self.transition = CombinedLinearGaussianTransitionModel([ConstantVelocity(q), ConstantVelocity(q)])
        else:
            self.transition = CombinedLinearGaussianTransitionModel([ConstantVelocity(q)])
        self.measurement_model = self._model(None)
        pred_cls, upd_cls = (
            (ExtendedKalmanPredictor, ExtendedKalmanUpdater)
            if self.filter == "ekf"
            else (UnscentedKalmanPredictor, UnscentedKalmanUpdater)
        )
        self.predictor = pred_cls(self.transition)
        self.updater = upd_cls(self.measurement_model)
        dof = 3 if self.use_angle else 2
        from .tracking import chi2_cdf, chi2_ppf

        p_gate = min(max(chi2_cdf(self.gate, 3), 1e-9), 1 - 1e-9)
        missed = math.sqrt(chi2_ppf(p_gate, dof))
        gnn_hyp = DistanceHypothesiser(self.predictor, self.updater, measure=Mahalanobis(), missed_distance=missed)
        gnn = GNNWith2DAssignment(gnn_hyp)
        if self.association == "gnn":
            self.associator = gnn
        else:
            hyp = PDAHypothesiser(
                self.predictor,
                self.updater,
                clutter_spatial_density=self.clutter_density,
                prob_detect=self.pd,
                prob_gate=p_gate,
            )
            self.associator = JPDAwithEHM(hyp)  # exact JPDA, efficient hypothesis management
        self.deleter = UpdateTimeStepsDeleter(time_steps_since_update=self.max_misses + 1)
        n = 4 if self.use_angle else 2
        prior = GaussianState(np.zeros((n, 1)), np.eye(n))
        self.initiator = MultiMeasurementInitiator(
            prior_state=prior,
            deleter=UpdateTimeStepsDeleter(time_steps_since_update=self.init_max_misses),
            data_associator=gnn,
            updater=self.updater,
            measurement_model=self.measurement_model,
            min_points=self.min_points,
            initiator=_RadarInitiator(self),
        )

    def _model(self, det):
        from stonesoup.models.measurement.linear import LinearGaussian
        from stonesoup.models.measurement.nonlinear import CartesianToBearingRangeRate2D

        rs = det.range_std if det is not None and det.range_std else self.range_std
        vs = det.velocity_std if det is not None and det.velocity_std else self.velocity_std
        if not self.use_angle:
            return LinearGaussian(ndim_state=2, mapping=(0, 1), noise_covar=np.diag([rs**2, vs**2]))
        a = math.radians(det.angle_std_deg) if det is not None and det.angle_std_deg else self.angle_std
        return CartesianToBearingRangeRate2D(
            ndim_state=4, mapping=(0, 2), velocity_mapping=(1, 3), noise_covar=np.diag([a**2, rs**2, vs**2])
        )

    def _to_ss(self, dets, when):
        from stonesoup.types.angle import Bearing
        from stonesoup.types.detection import Detection as SSDetection

        out = []
        for d in dets:
            if not (math.isfinite(d.range) and math.isfinite(d.velocity)):
                continue
            if self.use_angle:
                if not math.isfinite(d.angle_deg):
                    continue
                z = np.array([[Bearing(math.radians(d.angle_deg))], [d.range], [d.velocity]], dtype=object)
            else:
                z = np.array([[d.range], [d.velocity]], float)
            out.append(SSDetection(z, timestamp=when, measurement_model=self._model(d), metadata={"rb": d}))
        return set(out)

    # ---- public -----------------------------------------------------------------
    def update(self, detections, t: float) -> list[StoneSoupTrack]:
        """Advance to time ``t`` (s), ingest ``detections``, return the confirmed tracks."""
        from stonesoup.functions import gm_reduce_single
        from stonesoup.types.array import StateVectors
        from stonesoup.types.update import GaussianStateUpdate

        when = _EPOCH + timedelta(seconds=float(t))
        dets = self._to_ss(detections, when)
        self._frames += 1
        assoc = self.associator.associate(self.tracks, dets, when)
        unused = set(dets)
        for track, hyp in assoc.items():
            if self.association == "gnn":
                if hyp:
                    track.append(self.updater.update(hyp))
                    unused.discard(hyp.measurement)
                else:
                    track.append(hyp.prediction)
                continue
            # JPDA: Stone Soup's MultiTargetMixtureTracker step (Gaussian-mixture reduction)
            states, weights = [], []
            for h in hyp:
                states.append(self.updater.update(h) if h else h.prediction)
                weights.append(h.probability)
            mean, cov = gm_reduce_single(
                StateVectors([s.state_vector for s in states]),
                np.stack([s.covar for s in states], axis=2),
                np.asarray(weights, float),
            )
            miss_w = next(h.weight for h in hyp if not h)
            if any(h.weight > miss_w for h in hyp):
                track.append(GaussianStateUpdate(mean, cov, hyp, when))
            else:
                from stonesoup.types.prediction import GaussianStatePrediction

                track.append(GaussianStatePrediction(mean, cov, when))
            for h in hyp:
                if h and h.weight > miss_w:
                    unused.discard(h.measurement)
        self.tracks -= self.deleter.delete_tracks(self.tracks)
        new = self.initiator.initiate(unused, when)
        self.tracks |= new
        return [self._view(tr) for tr in self._ordered()]

    @property
    def confirmed_tracks(self) -> list[StoneSoupTrack]:
        return [self._view(tr) for tr in self._ordered()]

    def _ordered(self) -> list:
        """The tracks in a fixed order (first timestamp, then first state), so ids do not depend on the
        memory addresses that order a Python set."""
        return sorted(
            self.tracks,
            key=lambda tr: (
                tr.states[0].timestamp,
                tuple(np.asarray(tr.states[0].state_vector, float).ravel()),
                len(tr.states),
            ),
        )

    def _view(self, tr) -> StoneSoupTrack:
        if tr.id not in self._ids:
            self._ids[tr.id] = len(self._ids) + 1
            self._first[tr.id] = tr.states[0].timestamp
        x = np.asarray(tr.state_vector, float).ravel()
        p = np.asarray(tr.covar, float)
        age = len(tr.states)
        if not self.use_angle:
            return StoneSoupTrack(
                self._ids[tr.id],
                float(x[0]),
                float(x[1]),
                float("nan"),
                np.full(4, np.nan),
                p,
                age,
                kind="range",
                source=tr,
            )
        b, vb, s, vs = x  # boresight, its rate, side, its rate
        r = math.hypot(b, s)
        rv = float((b * vb + s * vs) / max(r, 1e-9))
        state = np.array([s, b, vs, vb])  # RadarBench order [x (side), y (boresight), vx, vy]
        perm = [2, 0, 3, 1]
        return StoneSoupTrack(
            self._ids[tr.id], r, rv, math.degrees(math.atan2(s, b)), state, p[np.ix_(perm, perm)], age, source=tr
        )


class _RadarInitiator:
    """Start a held track from one radar detection (Stone Soup ``Initiator`` interface).

    Position from range and bearing; velocity along the line of sight from the Doppler,
    across it 0 +- ``cross_velocity_std`` (Doppler cannot see it), as RadarBench's own
    tracker does. Used inside Stone Soup's ``MultiMeasurementInitiator``.
    """

    def __init__(self, owner: StoneSoupTracker):
        self.o = owner

    def initiate(self, detections, timestamp, **kwargs):
        from stonesoup.types.hypothesis import SingleHypothesis
        from stonesoup.types.track import Track
        from stonesoup.types.update import GaussianStateUpdate

        o, out = self.o, set()
        for det in detections:
            d = det.metadata["rb"]
            rs = d.range_std if d.range_std else o.range_std
            vs = d.velocity_std if d.velocity_std else o.velocity_std
            if not o.use_angle:
                x, p = np.array([[d.range], [d.velocity]]), np.diag([rs**2, vs**2])
            else:
                a = math.radians(d.angle_std_deg) if d.angle_std_deg else o.angle_std
                th = math.radians(d.angle_deg)
                u = np.array([math.cos(th), math.sin(th)])  # line of sight in (boresight, side)
                w = np.array([-math.sin(th), math.cos(th)])  # across it
                pos = d.range * u
                vel = d.velocity * u
                jp = np.column_stack([u, d.range * w])
                pp = jp @ np.diag([rs**2, a**2]) @ jp.T
                pv = np.column_stack([u, w]) @ np.diag([vs**2, o.cross_velocity_std**2]) @ np.column_stack([u, w]).T
                x = np.array([[pos[0]], [vel[0]], [pos[1]], [vel[1]]])
                p = np.zeros((4, 4))
                p[np.ix_([0, 2], [0, 2])] = pp
                p[np.ix_([1, 3], [1, 3])] = pv
            out.add(Track([GaussianStateUpdate(x, p, SingleHypothesis(None, det), timestamp)]))
        return out
