"""Closed-loop reference line in Frenet form: centerline C(s), normal N(s), offset d(s).

All geometry is expressed as a lateral offset d along the left normal N of the
smoothed centerline. The road is lo(s) <= d <= hi(s).

* d_line: desired driving line (center or inside), i.e. where the vehicle should be.
* d_cmd : commanded line published to pure pursuit. It is pre-compensated so the
          predicted pure pursuit trajectory follows d_line, and d_line itself is
          pushed away from a boundary wherever the predicted footprint gets too close.
"""
import math

import numpy as np

# Body perimeter samples (corners + long sides) in units of (half length, half width).
BODY_SAMPLES = np.array([(x, y) for y in (-1.0, 1.0) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)])


def resample_closed(points, spacing):
    pts = np.asarray(points, dtype=float)
    if len(pts) > 2 and np.hypot(*(pts[-1] - pts[0])) < 1e-6:
        pts = pts[:-1]
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    count = max(int(round(s[-1] / spacing)), 8)
    t = np.linspace(0.0, s[-1], count, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def smooth_closed(values, iterations):
    for _ in range(int(iterations)):
        values = 0.25 * np.roll(values, 1, 0) + 0.5 * values + 0.25 * np.roll(values, -1, 0)
    return values


def running_extreme_closed(values, half_window, fn):
    stacked = np.stack([np.roll(values, k) for k in range(-half_window, half_window + 1)])
    return fn(stacked, axis=0)


def menger_curvature(points):
    """Unsigned (Menger) curvature of consecutive triples.

    Note: pure_pursuit_node's pointCurvature divides by the two-segment chord and so
    reports about half of this value; its speed limit is sqrt(a_lat / (0.5 * kappa)).
    """
    a, b, c = points[:-2], points[1:-1], points[2:]
    ab = np.hypot(*(b - a).T)
    bc = np.hypot(*(c - b).T)
    ac = np.hypot(*(c - a).T)
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    return np.abs(2.0 * cross) / np.maximum(ab * bc * ac, 1e-9)


def normal_intersections(center, normal, boundary):
    """Signed distance along each normal ray to the closest crossing of a closed polyline."""
    a = np.asarray(boundary, dtype=float)
    b = np.roll(a, -1, 0)
    ab = b - a
    out = np.full(len(center), np.nan)
    for i, (c, n) in enumerate(zip(center, normal)):
        ac = a - c
        denom = n[0] * ab[:, 1] - n[1] * ab[:, 0]
        valid = np.abs(denom) > 1e-9
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (ac[:, 0] * ab[:, 1] - ac[:, 1] * ab[:, 0]) / denom
            u = (ac[:, 0] * n[1] - ac[:, 1] * n[0]) / denom
        valid &= (u >= 0.0) & (u <= 1.0) & (np.abs(t) < 5.0)
        if valid.any():
            ts = t[valid]
            out[i] = ts[np.argmin(np.abs(ts))]
    if np.isnan(out).any():
        good = ~np.isnan(out)
        if good.sum() < 3:
            raise ValueError('Track boundary does not cross the centerline normals')
        idx = np.arange(len(out))
        out = np.interp(idx, idx[good], out[good], period=len(out))
    return out


class ReferenceLine:
    def __init__(self, center, left, right, params):
        self.p = params
        spacing = params['ref_spacing']
        self.half_len = 0.5 * params['vehicle_length']
        self.half_wid = 0.5 * params['vehicle_width']
        self.C = smooth_closed(resample_closed(center, spacing), params['center_smooth_iters'])
        self.n = len(self.C)
        seg = np.hypot(*(np.roll(self.C, -1, 0) - self.C).T)
        self.length = float(seg.sum())
        self.ds = self.length / self.n

        tangent = np.roll(self.C, -1, 0) - np.roll(self.C, 1, 0)
        self.T = tangent / np.linalg.norm(tangent, axis=1)[:, None]
        self.N = np.column_stack([-self.T[:, 1], self.T[:, 0]])  # left normal

        d_left = normal_intersections(self.C, self.N, resample_closed(left, spacing))
        d_right = normal_intersections(self.C, self.N, resample_closed(right, spacing))
        # Boundary CSV is pixel quantized: erode the road conservatively.
        half = max(1, int(round(0.2 / self.ds)))
        lo_raw, hi_raw = np.minimum(d_left, d_right), np.maximum(d_left, d_right)
        self.lo = running_extreme_closed(lo_raw, half, np.max)
        self.hi = running_extreme_closed(hi_raw, half, np.min)
        # Inner boundary side: the CSV "left" boundary is the inner one.
        self.inner_sign = 1.0 if np.median(d_left) > 0.0 else -1.0

        self.car_lo = self.lo + self.half_wid + params['boundary_margin']
        self.car_hi = self.hi - self.half_wid - params['boundary_margin']
        if np.any(self.car_lo > self.car_hi):
            raise ValueError('Road is narrower than the vehicle plus boundary margin')

        self.d_line = self._build_line(self._initial_line())
        self.d_cmd = self.d_line.copy()
        self.min_boundary_gap = math.nan
        self.tracking_error = math.nan

    # ----------------------------------------------------------- construction
    def _initial_line(self):
        p = self.p
        if p['line_type'] == 'center':
            return np.zeros(self.n)
        if p['line_type'] == 'inside':
            gap = self.half_wid + p['boundary_margin'] + p['inside_margin']
            d_in = self.hi - gap if self.inner_sign > 0 else self.lo + gap
            return p['inside_ratio'] * d_in
        raise ValueError(f"line_type must be 'inside' or 'center', got {p['line_type']}")

    def _build_line(self, d):
        p = self.p
        rounds = 20
        per_round = max(1, int(p['line_smooth_iters']) // rounds)
        for _ in range(rounds):
            d = np.clip(smooth_closed(d, per_round), self.car_lo, self.car_hi)
        for _ in range(60):  # bounded extra smoothing for the curvature limit
            if self.line_curvature(d).max() <= p['max_curvature']:
                break
            d = np.clip(smooth_closed(d, per_round), self.car_lo, self.car_hi)
        return d

    def line_curvature(self, d):
        xy = self.C + self.N * d[:, None]
        return menger_curvature(np.vstack([xy[-1:], xy, xy[:1]]))

    def fit_to_tracking(self, simulate, outer_iters, precomp_iters, gain):
        """Pre-compensate for pure pursuit and keep the predicted footprint off the boundary.

        Returns a list of (max tracking error, min footprint boundary gap) per outer step.
        """
        margin = self.p['boundary_margin']
        history = []
        d_line = self.d_line.copy()
        for outer in range(outer_iters + 1):
            self.d_line = d_line
            d_cmd = d_line.copy()
            for _ in range(precomp_iters):
                err, _ = self._loop_tracking(simulate, d_cmd)
                d_cmd = np.clip(d_cmd - gain * smooth_closed(err, 5), self.lo, self.hi)
            err, poses = self._loop_tracking(simulate, d_cmd)
            self.d_cmd = d_cmd
            # Footprint vs boundary along the predicted steady lap.
            pts = self.footprint_points(poses).reshape(-1, 2)
            j_pose = np.repeat(self._nearest_global(poses[:, :2]), len(BODY_SAMPLES))
            j_pt = self._nearest_global(pts)
            d_pt = ((pts - self.C[j_pt]) * self.N[j_pt]).sum(1)
            gap_lo = d_pt - self.lo[j_pt]
            gap_hi = self.hi[j_pt] - d_pt
            min_gap = float(min(gap_lo.min(), gap_hi.min()))
            history.append((float(np.abs(err).max()), min_gap))
            self.tracking_error, self.min_boundary_gap = history[-1]
            if min_gap >= margin or outer == outer_iters:
                break
            push = np.zeros(self.n)
            np.maximum.at(push, j_pose, np.maximum(margin - gap_lo, 0.0))   # move toward +d
            neg = np.zeros(self.n)
            np.minimum.at(neg, j_pose, -np.maximum(margin - gap_hi, 0.0))  # move toward -d
            half = max(1, int(round(0.5 / self.ds)))
            push = running_extreme_closed(push, half, np.max)
            neg = running_extreme_closed(neg, half, np.min)
            d_line = self._build_line(d_line + 1.2 * (push + neg))
        return history

    def _loop_tracking(self, simulate, d_cmd):
        """Predicted steady-state lap on d_cmd: (error vs d_line per sample, poses)."""
        xy = self.C + self.N * d_cmd[:, None]
        path = np.vstack([xy, xy, xy])
        yaw0 = math.atan2(*(xy[1] - xy[-1])[::-1])
        laps = 2.2
        traj = simulate(path, (xy[0, 0], xy[0, 1], yaw0), laps * self.length)
        steady = traj[int(len(traj) / laps):]  # skip the first lap (start transient)
        j = self._nearest_global(steady[:, :2])
        d_tr = ((steady[:, :2] - self.C[j]) * self.N[j]).sum(1)
        sums = np.bincount(j, weights=d_tr - self.d_line[j], minlength=self.n)
        counts = np.bincount(j, minlength=self.n)
        idx = np.arange(self.n)
        seen = counts > 0
        err = np.interp(idx, idx[seen], sums[seen] / counts[seen], period=self.n)
        return err, steady

    # ----------------------------------------------------------------- queries
    def footprint_points(self, poses):
        """(K, 10, 2) body perimeter samples for poses (K, 3) [x, y, yaw]."""
        poses = np.asarray(poses, dtype=float).reshape(-1, 3)
        local = BODY_SAMPLES * np.array([self.half_len, self.half_wid])
        c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
        x = poses[:, 0:1] + c * local[:, 0] - s * local[:, 1]
        y = poses[:, 1:2] + s * local[:, 0] + c * local[:, 1]
        return np.stack([x, y], axis=-1)

    def _nearest_global(self, pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        out = np.empty(len(pts), dtype=int)
        for a in range(0, len(pts), 2000):  # bound memory
            chunk = pts[a:a + 2000]
            out[a:a + 2000] = np.argmin(
                ((chunk[:, None, :] - self.C[None, :, :]) ** 2).sum(-1), axis=1)
        return out

    def window(self, i0, back, ahead):
        nb = int(math.ceil(back / self.ds))
        na = int(math.ceil(ahead / self.ds))
        k = np.arange(-nb, na + 1)
        return k, (i0 + k) % self.n

    def nearest_index(self, xy, hint=None):
        xy = np.asarray(xy, dtype=float)
        if hint is not None:
            k, idx = self.window(hint, 3.0, 3.0)
            dist = np.hypot(*(self.C[idx] - xy).T)
            j = int(np.argmin(dist))
            if dist[j] < 1.5 and 0 < j < len(idx) - 1:
                return int(idx[j])
        return int(np.argmin(np.hypot(*(self.C - xy).T)))

    def project(self, points, i0, back, ahead):
        """Project map points onto the window around i0.

        Returns s (relative to sample i0), d, sample index, and a validity mask
        (points whose nearest sample is the window edge are outside the window).
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        k, idx = self.window(i0, back, ahead)
        if len(pts) == 0:
            empty = np.zeros(0)
            return empty, empty, np.zeros(0, dtype=int), np.zeros(0, dtype=bool)
        diff = pts[:, None, :] - self.C[idx][None, :, :]
        j = np.argmin((diff ** 2).sum(-1), axis=1)
        v = pts - self.C[idx[j]]
        along = (v * self.T[idx[j]]).sum(1)
        d = (v * self.N[idx[j]]).sum(1)
        s = k[j] * self.ds + along
        valid = (j > 0) & (j < len(idx) - 1)
        return s, d, idx[j], valid

    def to_xy(self, i0, s, d):
        """Map Frenet (s relative to sample i0, d) back to map coordinates."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        d = np.atleast_1d(np.asarray(d, dtype=float))
        kf = s / self.ds
        k0 = np.floor(kf).astype(int)
        w = (kf - k0)[:, None]
        a, b = (i0 + k0) % self.n, (i0 + k0 + 1) % self.n
        c = (1 - w) * self.C[a] + w * self.C[b]
        nrm = (1 - w) * self.N[a] + w * self.N[b]
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        return c + nrm * d[:, None]
