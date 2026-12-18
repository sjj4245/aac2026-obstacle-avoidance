"""Lateral-offset candidate planner validated on the predicted pure pursuit trajectory.

For every relevant obstacle a side (left/right of it) is chosen and the commanded
line is shifted with raised-cosine ramps (optionally overshooting to compensate for
pure pursuit lag). Each candidate is driven through the pure pursuit prediction
(tracking.simulate_pure_pursuit) from the current vehicle pose and the predicted
footprint is checked against the road boundaries and the obstacles.

Hard limits make a candidate infeasible; soft margins only add cost. The proxy cost
and the soft terms are the place to add a lap-time term later.
"""
from dataclasses import dataclass, field
import itertools
import math

import numpy as np

from .reference_line import menger_curvature


@dataclass
class FrenetObstacle:
    track_id: int
    s0: float  # relative to reference sample i0
    s1: float
    d_lo: float
    d_hi: float


@dataclass
class PlanResult:
    s: np.ndarray
    idx: np.ndarray
    d: np.ndarray
    xy: np.ndarray
    predicted: np.ndarray
    sides: dict = field(default_factory=dict)
    ramp: float = 0.0
    overshoot: float = 0.0
    cost: float = 0.0
    boundary_gap: float = math.inf
    obstacle_gap: float = math.inf
    max_curvature: float = 0.0
    simulated: int = 0


class AvoidancePlanner:
    def __init__(self, ref, params, simulate):
        self.ref = ref
        self.p = params
        self.simulate = simulate  # simulate(path_xy, pose, max_dist) -> (K, 3)
        self.half_len = 0.5 * params['vehicle_length']
        self.half_wid = 0.5 * params['vehicle_width']
        self.last_reasons = {}

    # ------------------------------------------------------------------ public
    def plan(self, i0, pose, s_vehicle, obstacles, previous_sides):
        p = self.p
        ref = self.ref
        k, idx = ref.window(i0, p['plan_back'], p['horizon'] + s_vehicle)
        s = k * ref.ds
        d_cmd = ref.d_cmd[idx]
        d_des = ref.d_line[idx]

        lon_pad = self.half_len + p['obstacle_clearance']
        relevant = [o for o in obstacles
                    if o.s1 + lon_pad > s_vehicle and o.s0 - lon_pad < s[-1]]
        relevant.sort(key=lambda o: o.s0)
        relevant = relevant[:p['max_obstacles']]

        candidates = []
        if relevant:
            for combo in itertools.product(('left', 'right'), repeat=len(relevant)):
                sides = {o.track_id: side for o, side in zip(relevant, combo)}
                switches = sum(1 for tid, side in sides.items()
                               if previous_sides.get(tid, side) != side)
                for ramp in p['ramp_lengths']:
                    for extra in p['overshoot_offsets']:
                        shift = self._shift(s, d_des, relevant, combo, ramp, extra)
                        proxy = (p['w_deviation'] * float(np.mean(np.abs(shift)))
                                 + p['w_switch'] * switches
                                 + p['w_short_ramp'] / ramp
                                 + p['w_overshoot'] * extra)
                        candidates.append((proxy, sides, ramp, extra, d_cmd + shift))
        else:
            candidates.append((0.0, {}, 0.0, 0.0, d_cmd))
        candidates.sort(key=lambda c: c[0])

        best = None
        self.last_reasons = {}
        start = int(np.searchsorted(s, s_vehicle - 0.3))
        simulated = 0
        for proxy, sides, ramp, extra, d in candidates[:p['max_simulations']]:
            xy = ref.C[idx] + ref.N[idx] * d[:, None]
            predicted = self.simulate(xy[start:], pose, p['predict_distance'])
            simulated += 1
            ok, reason, m = self._check(predicted, i0, relevant)
            if not ok:
                self.last_reasons[reason] = self.last_reasons.get(reason, 0) + 1
                continue
            soft = (p['w_soft_boundary'] * max(0.0, p['boundary_margin'] - m['boundary_gap'])
                    + p['w_soft_obstacle'] * max(0.0, p['obstacle_clearance'] - m['obstacle_gap']))
            cost = proxy + soft
            if best is None or cost < best.cost:
                fwd = xy[start:][::max(1, int(round(p['output_spacing'] / ref.ds)))]
                kappa = float(menger_curvature(fwd).max()) if len(fwd) >= 3 else 0.0
                best = PlanResult(s=s, idx=idx, d=d, xy=xy, predicted=predicted, sides=sides,
                                  ramp=ramp, overshoot=extra, cost=cost,
                                  boundary_gap=m['boundary_gap'], obstacle_gap=m['obstacle_gap'],
                                  max_curvature=kappa)
            if soft == 0.0:
                break  # remaining candidates have a higher proxy cost
        if best is not None:
            best.simulated = simulated
        return best

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _ramp(s, a, b, length):
        """1 inside [a, b], raised-cosine to 0 over `length` on both sides."""
        w = np.zeros_like(s)
        w[(s >= a) & (s <= b)] = 1.0
        before = (s < a) & (s > a - length)
        after = (s > b) & (s < b + length)
        w[before] = 0.5 * (1.0 + np.cos(np.pi * (a - s[before]) / length))
        w[after] = 0.5 * (1.0 + np.cos(np.pi * (s[after] - b) / length))
        return w

    def _shift(self, s, d_des, relevant, combo, ramp, extra):
        """Lateral shift of the commanded line so the desired line clears each obstacle."""
        p = self.p
        pad = self.half_len + p['obstacle_clearance'] + p['hold_extra']
        gap = self.half_wid + p['obstacle_clearance'] + extra
        pos = np.zeros_like(s)
        neg = np.zeros_like(s)
        for o, side in zip(relevant, combo):
            a, b = o.s0 - pad, o.s1 + pad
            hold = (s >= a) & (s <= b)
            if not hold.any():
                continue
            if side == 'left':
                need = float((o.d_hi + gap - d_des[hold]).max())
                if need > 0.0:
                    pos = np.maximum(pos, need * self._ramp(s, a, b, ramp))
            else:
                need = float((d_des[hold] - (o.d_lo - gap)).max())
                if need > 0.0:
                    neg = np.minimum(neg, -need * self._ramp(s, a, b, ramp))
        return pos + neg

    def _check(self, predicted, i0, relevant):
        """Footprint of the predicted trajectory vs. road boundary and obstacles.

        Gaps are exact polygon-style distances: body perimeter samples against the
        road / obstacle boxes (in Frenet) and obstacle corners against the body.
        """
        p = self.p
        ref = self.ref
        if len(predicted) < 2:
            return False, 'prediction', {}
        pts = ref.footprint_points(predicted).reshape(-1, 2)
        s, d, idx, ok = ref.project(pts, i0, p['plan_back'] + 1.5,
                                    p['horizon'] + p['predict_distance'] + 2.0)
        if not ok.all():
            return False, 'prediction', {}
        boundary_gap = float(min((d - ref.lo[idx]).min(), (ref.hi[idx] - d).min()))
        if boundary_gap < p['boundary_hard_margin']:
            return False, 'boundary', {}

        obstacle_gap = math.inf
        cos_y, sin_y = np.cos(predicted[:, 2])[:, None], np.sin(predicted[:, 2])[:, None]
        for o in relevant:
            gs = np.maximum(np.maximum(o.s0 - s, s - o.s1), 0.0)
            gd = np.maximum(np.maximum(o.d_lo - d, d - o.d_hi), 0.0)
            gap = float(np.hypot(gs, gd).min())
            corners = ref.to_xy(i0, [o.s0, o.s1, o.s1, o.s0], [o.d_lo, o.d_lo, o.d_hi, o.d_hi])
            rx = corners[None, :, 0] - predicted[:, 0:1]
            ry = corners[None, :, 1] - predicted[:, 1:2]
            lx = np.maximum(np.abs(cos_y * rx + sin_y * ry) - self.half_len, 0.0)
            ly = np.maximum(np.abs(-sin_y * rx + cos_y * ry) - self.half_wid, 0.0)
            gap = min(gap, float(np.hypot(lx, ly).min()))
            obstacle_gap = min(obstacle_gap, gap)
        if obstacle_gap < p['obstacle_hard_clearance']:
            return False, 'obstacle', {}
        return True, '', {'boundary_gap': boundary_gap, 'obstacle_gap': obstacle_gap}
