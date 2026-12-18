"""On-body LiDAR obstacle detection and short-term tracking.

Scan points are converted into the vehicle body frame first (sensor extrinsic),
then placed in the map with the vehicle pose at the scan time so that a track
survives the 5.5 Hz scan period and short occlusions.
"""
import math

import numpy as np


def scan_to_body(scan, max_range, extrinsic):
    """Return valid scan points in the body frame, ordered by beam angle.

    NaN/Inf and values outside [range_min, range_max] (and beyond max_range)
    are dropped. `extrinsic` is (x, y, yaw) of the scan frame in the body frame.
    """
    ranges = np.asarray(scan.ranges, dtype=float)
    angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges))
    upper = min(float(scan.range_max), float(max_range))
    valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= upper)
    r, a = ranges[valid], angles[valid]
    ex, ey, eyaw = extrinsic
    local = np.column_stack([r * np.cos(a), r * np.sin(a)])
    c, s = math.cos(eyaw), math.sin(eyaw)
    body = local @ np.array([[c, s], [-s, c]]) + np.array([ex, ey])
    return body


def body_to_map(points, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def map_to_body(points, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.asarray(points) - np.array([x, y])) @ np.array([[c, -s], [s, c]])


def cluster_ordered(points, gap, min_points):
    """Split angle-ordered points where consecutive points are farther than `gap`."""
    if len(points) == 0:
        return []
    jumps = np.hypot(*np.diff(points, axis=0).T) > gap
    starts = np.concatenate([[0], np.nonzero(jumps)[0] + 1])
    ends = np.concatenate([starts[1:], [len(points)]])
    clusters = [points[a:b] for a, b in zip(starts, ends)]
    # 360 deg scan: merge the last and first clusters when they touch.
    if len(clusters) > 1 and np.hypot(*(points[-1] - points[0])) <= gap:
        clusters[0] = np.vstack([clusters[-1], clusters[0]])
        clusters.pop()
    return [c for c in clusters if len(c) >= min_points]


class Track:
    _next_id = 0

    def __init__(self, points, stamp):
        self.id = Track._next_id
        Track._next_id += 1
        self.points = np.empty((0, 2))
        self.hits = 0
        self.first_seen = stamp
        self.last_seen = stamp
        self.centroid = points.mean(0)
        self.confirmed = False
        self.add(points, stamp)

    def add(self, points, stamp, grid=0.03, max_points=400):
        merged = np.vstack([self.points, points])
        keys = np.round(merged / grid).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        self.points = merged[np.sort(keep)][-max_points:]
        self.centroid = points.mean(0)
        self.hits += 1
        self.last_seen = stamp


class ObstacleTracker:
    def __init__(self, assoc_dist, confirm_hits, tentative_timeout, forget_timeout):
        self.assoc_dist = assoc_dist
        self.confirm_hits = confirm_hits
        self.tentative_timeout = tentative_timeout
        self.forget_timeout = forget_timeout
        self.tracks = []

    def update(self, clusters, stamp):
        """Associate clusters to tracks. Returns (new_tracks, newly_confirmed)."""
        created, confirmed = [], []
        for cluster in clusters:
            centroid = cluster.mean(0)
            best, best_dist = None, self.assoc_dist
            for track in self.tracks:
                dist = float(np.hypot(*(track.centroid - centroid)))
                if dist < best_dist:
                    best, best_dist = track, dist
            if best is None:
                best = Track(cluster, stamp)
                self.tracks.append(best)
                created.append(best)
            else:
                best.add(cluster, stamp)
            if not best.confirmed and best.hits >= self.confirm_hits:
                best.confirmed = True
                confirmed.append(best)
        return created, confirmed

    def prune(self, stamp, is_behind):
        """Drop tracks that are behind the vehicle or have not been seen for too long."""
        kept, removed = [], []
        for track in self.tracks:
            age = stamp - track.last_seen
            stale = age > (self.forget_timeout if track.confirmed else self.tentative_timeout)
            if stale or is_behind(track):
                removed.append(track)
            else:
                kept.append(track)
        self.tracks = kept
        return removed

    def confirmed_tracks(self):
        return [t for t in self.tracks if t.confirmed]
