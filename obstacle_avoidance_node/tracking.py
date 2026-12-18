"""Prediction of how pure_pursuit_node will actually drive a published path.

Mirrors pure_pursuit_node: the path is expressed in base_footprint, the target is
the first point with x >= min_forward_x and distance >= lookahead (else the last
forward point), curvature = 2y/L^2, steering = clamp(atan(wheel_base * curvature)).
The vehicle is integrated as a kinematic bicycle whose rear axle is `rear_offset`
behind base_footprint (base_footprint is the midpoint between the axles).
"""
import math

import numpy as np


def simulate_pure_pursuit(path_xy, pose, lookahead, wheel_base, max_steer, min_forward_x,
                          rear_offset, step, max_dist):
    """Return (K, 3) base_footprint poses [x, y, yaw] while following `path_xy` (map)."""
    path_xy = np.asarray(path_xy, dtype=float)
    x, y, yaw = pose
    rx, ry = x - rear_offset * math.cos(yaw), y - rear_offset * math.sin(yaw)
    out = []
    travelled = 0.0
    j0 = 0
    window = max(8, int(4.0 * lookahead / max(step, 1e-3)))
    while travelled < max_dist:
        bx, by = rx + rear_offset * math.cos(yaw), ry + rear_offset * math.sin(yaw)
        out.append((bx, by, yaw))
        c, s = math.cos(yaw), math.sin(yaw)
        seg = path_xy[j0:j0 + window]
        if len(seg) == 0:
            break
        dx, dy = seg[:, 0] - bx, seg[:, 1] - by
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        forward = lx >= min_forward_x
        if not forward.any():
            break
        reach = forward & (np.hypot(lx, ly) >= lookahead)
        k = int(np.argmax(reach)) if reach.any() else int(np.nonzero(forward)[0][-1])
        if not reach.any() and k == len(seg) - 1 and j0 + window >= len(path_xy):
            # End of the path: pure_pursuit would keep aiming at the last point.
            if math.hypot(lx[k], ly[k]) < 0.5 * lookahead:
                break
        tx, ty = lx[k], ly[k]
        l2 = tx * tx + ty * ty
        steer = 0.0 if l2 < 1e-9 else math.atan(wheel_base * 2.0 * ty / l2)
        steer = max(-max_steer, min(max_steer, steer))
        yaw += step * math.tan(steer) / wheel_base
        rx += step * math.cos(yaw)
        ry += step * math.sin(yaw)
        travelled += step
        ahead = lx >= -1.0  # drop path points well behind the vehicle
        j0 = min(j0 + (int(np.argmax(ahead)) if ahead.any() else len(lx)), len(path_xy) - 1)
    return np.array(out)
