"""ROS-free tests on a synthetic ring track (inner radius 4 m, outer 5.8 m)."""
import math

import numpy as np

from obstacle_avoidance_node.node import PARAMS
from obstacle_avoidance_node.planner import AvoidancePlanner, FrenetObstacle
from obstacle_avoidance_node.reference_line import ReferenceLine
from obstacle_avoidance_node.tracking import simulate_pure_pursuit


def ring(radius, count=240):
    t = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])  # counter-clockwise


def make():
    p = dict(PARAMS)
    p['ramp_lengths'] = sorted(p['ramp_lengths'], reverse=True)
    p['overshoot_offsets'] = sorted(p['overshoot_offsets'])

    def sim(path, pose, dist):
        return simulate_pure_pursuit(path, pose, p['pp_lookahead'], p['pp_wheel_base'],
                                     p['pp_max_steer'], p['pp_min_forward_x'],
                                     p['rear_axle_offset'], p['predict_step'], dist)

    ref = ReferenceLine(ring(4.9), ring(4.0), ring(5.8), p)
    ref.fit_to_tracking(sim, p['fit_outer_iters'], p['precomp_iters'], p['precomp_gain'])
    return p, ref, AvoidancePlanner(ref, p, sim)


def pose_on_line(ref, i0):
    xy = ref.C + ref.N * ref.d_line[:, None]
    nxt, prv = xy[(i0 + 1) % ref.n], xy[i0 - 1]
    return (xy[i0, 0], xy[i0, 1], math.atan2(nxt[1] - prv[1], nxt[0] - prv[0]))


def test_inside_line_is_on_inner_side_and_inside_road():
    p, ref, _ = make()
    assert ref.inner_sign > 0  # CCW ring: inner boundary on the left (+d)
    assert np.all(ref.d_line > 0.0)
    assert ref.min_boundary_gap >= 0.0


def test_no_obstacle_plan_is_feasible():
    p, ref, planner = make()
    result = planner.plan(0, pose_on_line(ref, 0), 0.0, [], {})
    assert result is not None
    assert result.boundary_gap >= 0.0


def test_inner_lane_obstacle_is_passed_on_the_outer_side_with_clearance():
    p, ref, planner = make()
    obstacle = FrenetObstacle(7, s0=4.0, s1=4.55, d_lo=0.15, d_hi=0.65)
    result = planner.plan(0, pose_on_line(ref, 0), 0.0, [obstacle], {})
    assert result is not None
    assert result.sides[7] == 'right'
    assert result.obstacle_gap >= p['obstacle_hard_clearance']


def test_blocked_road_returns_no_plan():
    p, ref, planner = make()
    wall = FrenetObstacle(1, s0=3.0, s1=3.6, d_lo=-1.0, d_hi=1.0)
    assert planner.plan(0, pose_on_line(ref, 0), 0.0, [wall], {}) is None
