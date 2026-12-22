"""Static obstacle avoidance on an inside driving line.

Inputs : /scan, /odom_gt, /path/left|center|right, /local_path/body (publish trigger)
Outputs: /avoidance/local_path/body (Pure Pursuit input), /avoidance/local_path/global,
         /avoidance/obstacles (RViz markers)
An empty Path is published whenever the reference, odometry, scan or plan is invalid
so that Pure Pursuit commands a stop.
"""
import bisect
from collections import deque
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from .detector import ObstacleTracker, body_to_map, cluster_ordered, map_to_body, scan_to_body
from .planner import AvoidancePlanner, FrenetObstacle
from .reference_line import ReferenceLine
from .tracking import simulate_pure_pursuit

PARAMS = {
    'scan_topic': '/scan',
    'odom_topic': '/odom_gt',
    'center_path_topic': '/path/center',
    'left_path_topic': '/path/left',
    'right_path_topic': '/path/right',
    'trigger_topic': '/local_path/body',
    'output_body_topic': '/avoidance/local_path/body',
    'output_global_topic': '/avoidance/local_path/global',
    'marker_topic': '/avoidance/obstacles',
    'predicted_topic': '/avoidance/predicted_path',
    'body_frame': 'base_footprint',
    'global_frame': 'map',
    'vehicle_length': 0.99,
    'vehicle_width': 0.55,
    'line_type': 'inside',
    'inside_ratio': 1.0,
    'inside_margin': 0.10,
    'boundary_margin': 0.05,
    'ref_spacing': 0.10,
    'center_smooth_iters': 30,
    'line_smooth_iters': 200,
    'max_curvature': 0.65,
    # Mirror of pure_pursuit.yaml (read-only copy, used for tracking prediction)
    'pp_lookahead': 2.0,
    'pp_wheel_base': 0.80,
    'pp_max_steer': 0.524,
    'pp_min_forward_x': 0.05,
    'rear_axle_offset': 0.40,
    'predict_step': 0.10,
    'predict_distance': 6.0,
    'precomp_iters': 6,
    'precomp_gain': 0.7,
    'fit_outer_iters': 4,
    'max_scan_range': 8.0,
    'road_edge_margin': 0.05,
    'cluster_gap': 0.30,
    'min_cluster_points': 2,
    'assoc_dist': 0.6,
    'confirm_hits': 2,
    'tentative_timeout': 0.6,
    'forget_timeout': 4.0,
    'min_obstacle_length': 0.55,
    'min_obstacle_width': 0.30,
    'obstacle_inflation': 0.03,
    'plan_rate': 20.0,
    'plan_back': 1.5,
    'horizon': 8.0,
    'output_length': 5.0,
    'output_spacing': 0.2,
    'obstacle_clearance': 0.10,
    'obstacle_hard_clearance': 0.05,
    'boundary_hard_margin': 0.0,
    'hold_extra': 0.10,
    'max_obstacles': 3,
    'ramp_lengths': [3.0, 2.4, 1.8, 1.4],
    'overshoot_offsets': [0.0, 0.1, 0.2, 0.3],
    'max_simulations': 40,
    'w_deviation': 1.0,
    'w_switch': 2.0,
    'w_short_ramp': 0.3,
    'w_overshoot': 1.0,
    'w_soft_boundary': 20.0,
    'w_soft_obstacle': 20.0,
    'scan_timeout': 1.0,
    'odom_timeout': 0.5,
    'watchdog_period': 0.1,
}


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ObstacleAvoidanceNode(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance_node')
        for name, default in PARAMS.items():
            self.declare_parameter(name, default)
        self.p = {name: self.get_parameter(name).value for name in PARAMS}
        self.p['ramp_lengths'] = sorted((float(v) for v in self.p['ramp_lengths']), reverse=True)
        self.p['overshoot_offsets'] = sorted(float(v) for v in self.p['overshoot_offsets'])

        self.paths = {}
        self.ref = None
        self.planner = None
        self.tracker = ObstacleTracker(
            self.p['assoc_dist'], self.p['confirm_hits'],
            self.p['tentative_timeout'], self.p['forget_timeout'])
        self.odom_hist = deque(maxlen=600)  # (t, x, y, yaw)
        self.last_odom_rx = None
        self.last_scan_rx = None
        self.extrinsic = {}
        self.vehicle_idx = None
        self.plan = None
        self.plan_status = 'waiting for reference paths'
        self.previous_sides = {}
        self.last_publish_wall = 0.0
        self.plan_times = deque(maxlen=100)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for key in ('center', 'left', 'right'):
            self.create_subscription(
                Path, self.p[f'{key}_path_topic'],
                lambda msg, key=key: self.on_reference(key, msg), latched)
        self.create_subscription(Odometry, self.p['odom_topic'], self.on_odom,
                                 qos_profile_sensor_data)
        self.create_subscription(LaserScan, self.p['scan_topic'], self.on_scan,
                                 qos_profile_sensor_data)
        self.create_subscription(Path, self.p['trigger_topic'], self.on_trigger, 10)

        self.pub_body = self.create_publisher(Path, self.p['output_body_topic'], 10)
        self.pub_global = self.create_publisher(Path, self.p['output_global_topic'], 10)
        self.pub_markers = self.create_publisher(MarkerArray, self.p['marker_topic'], 10)
        self.pub_predicted = self.create_publisher(Path, self.p['predicted_topic'], 10)

        self.create_timer(1.0 / self.p['plan_rate'], self.on_plan_timer)
        self.create_timer(self.p['watchdog_period'], self.on_watchdog)
        self.get_logger().info(
            f"obstacle_avoidance_node ready: line={self.p['line_type']} "
            f"out={self.p['output_body_topic']}")

    # ----------------------------------------------------------------- inputs
    def on_reference(self, key, msg):
        if len(msg.poses) < 3:
            return
        self.paths[key] = np.array([[ps.pose.position.x, ps.pose.position.y]
                                    for ps in msg.poses])
        if self.ref is None and len(self.paths) == 3:
            try:
                start = time.monotonic()
                self.ref = ReferenceLine(self.paths['center'], self.paths['left'],
                                         self.paths['right'], self.p)
                history = self.ref.fit_to_tracking(
                    self.simulate, self.p['fit_outer_iters'], self.p['precomp_iters'],
                    self.p['precomp_gain'])
                self.planner = AvoidancePlanner(self.ref, self.p, self.simulate)
                d = self.ref.d_line
                self.get_logger().info(
                    f'Reference line built in {time.monotonic() - start:.2f}s: '
                    f'length={self.ref.length:.2f} m, samples={self.ref.n}, '
                    f'inner side={"left(+d)" if self.ref.inner_sign > 0 else "right(-d)"}, '
                    f'd range=[{d.min():+.2f},{d.max():+.2f}] m, '
                    f'max curvature={self.ref.line_curvature(d).max():.2f} 1/m, '
                    f'predicted tracking error max {self.ref.tracking_error:.3f} m, '
                    f'predicted footprint boundary gap min {self.ref.min_boundary_gap:+.3f} m '
                    f'({len(history)} fit steps)')
            except ValueError as exc:
                self.ref = None
                self.plan_status = f'reference build failed: {exc}'
                self.get_logger().error(self.plan_status)

    def simulate(self, path_xy, pose, max_dist):
        p = self.p
        return simulate_pure_pursuit(
            path_xy, pose, p['pp_lookahead'], p['pp_wheel_base'], p['pp_max_steer'],
            p['pp_min_forward_x'], p['rear_axle_offset'], p['predict_step'], max_dist)

    def on_odom(self, msg):
        t = stamp_to_sec(msg.header.stamp)
        pose = msg.pose.pose
        if self.odom_hist and t < self.odom_hist[-1][0]:
            self.odom_hist.clear()  # simulation time jumped backwards (reset)
            self.tracker.tracks.clear()
        self.odom_hist.append((t, pose.position.x, pose.position.y,
                               yaw_from_quat(pose.orientation)))
        self.last_odom_rx = self.get_clock().now()

    def pose_at(self, t):
        if not self.odom_hist:
            return None
        times = [h[0] for h in self.odom_hist]
        i = bisect.bisect_left(times, t)
        if i <= 0:
            h = self.odom_hist[0]
            return None if times[0] - t > 0.2 else h[1:]
        if i >= len(times):
            h = self.odom_hist[-1]
            return None if t - times[-1] > 0.2 else h[1:]
        a, b = self.odom_hist[i - 1], self.odom_hist[i]
        w = (t - a[0]) / max(b[0] - a[0], 1e-9)
        dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
        return (a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), a[3] + w * dyaw)

    def sensor_extrinsic(self, frame):
        if frame in self.extrinsic:
            return self.extrinsic[frame]
        try:
            tf = self.tf_buffer.lookup_transform(self.p['body_frame'], frame, Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            self.get_logger().warn(f'No TF {self.p["body_frame"]} <- {frame}: {exc}',
                                   throttle_duration_sec=2.0)
            return None
        tr = tf.transform.translation
        ext = (tr.x, tr.y, yaw_from_quat(tf.transform.rotation))
        self.extrinsic[frame] = ext
        self.get_logger().info(f'LiDAR extrinsic {frame}: x={ext[0]:.3f} y={ext[1]:.3f} '
                               f'yaw={ext[2]:.3f}')
        return ext

    def on_scan(self, msg):
        if self.ref is None:
            return
        ext = self.sensor_extrinsic(msg.header.frame_id)
        if ext is None:
            return
        t = stamp_to_sec(msg.header.stamp)
        pose = self.pose_at(t)
        if pose is None:
            self.get_logger().warn('No odometry at scan time', throttle_duration_sec=2.0)
            return
        body = scan_to_body(msg, self.p['max_scan_range'], ext)
        self.last_scan_rx = self.get_clock().now()
        i0 = self.ref.nearest_index(pose[:2], self.vehicle_idx)
        if len(body) == 0:
            self.tracker.prune(t, lambda tr: False)
            return
        points = body_to_map(body, pose)
        s, d, idx, valid = self.ref.project(points, i0, 2.0, self.p['max_scan_range'] + 1.0)
        margin = self.p['road_edge_margin']
        on_road = valid & (d > self.ref.lo[idx] + margin) & (d < self.ref.hi[idx] - margin)
        clusters = cluster_ordered(points[on_road], self.p['cluster_gap'],
                                   self.p['min_cluster_points'])
        created, confirmed = self.tracker.update(clusters, t)
        _, v_along = self._vehicle_frenet(pose, i0)
        for track in created:
            ts, td, _, _ = self.ref.project(track.points, i0, 2.0, self.p['max_scan_range'] + 1)
            self.get_logger().info(
                f'Obstacle #{track.id} first seen: {ts.min() - v_along:.2f} m ahead, '
                f'd=[{td.min():+.2f},{td.max():+.2f}] m')
        for track in confirmed:
            ts, td, _, _ = self.ref.project(track.points, i0, 2.0, self.p['max_scan_range'] + 1)
            self.get_logger().info(
                f'Obstacle #{track.id} confirmed: {ts.min() - v_along:.2f} m ahead, '
                f'd=[{td.min():+.2f},{td.max():+.2f}] m, points={len(track.points)}')

        rear = self.half_len() + 1.0

        def is_behind(track):
            ts, _, _, ok = self.ref.project(track.points, i0, 4.0, self.p['horizon'] + 2.0)
            return (not ok.any()) or (ts[ok].max() - v_along < -rear)

        for track in self.tracker.prune(t, is_behind):
            self.previous_sides.pop(track.id, None)
            self.get_logger().info(f'Obstacle #{track.id} released')

    # ---------------------------------------------------------------- planning
    def half_len(self):
        return 0.5 * self.p['vehicle_length']

    def _vehicle_frenet(self, pose, i0):
        v = np.array(pose[:2]) - self.ref.C[i0]
        return float(v @ self.ref.N[i0]), float(v @ self.ref.T[i0])

    def latest_pose(self):
        return self.odom_hist[-1][1:] if self.odom_hist else None

    def health(self):
        now = self.get_clock().now()
        if self.ref is None:
            return self.plan_status
        if self.last_odom_rx is None or \
                (now - self.last_odom_rx).nanoseconds * 1e-9 > self.p['odom_timeout']:
            return 'odometry missing or stale'
        if self.last_scan_rx is None or \
                (now - self.last_scan_rx).nanoseconds * 1e-9 > self.p['scan_timeout']:
            return 'LiDAR scan missing or stale'
        return None

    def on_plan_timer(self):
        problem = self.health()
        if problem:
            self.plan, self.plan_status = None, problem
            return
        start = time.monotonic()
        pose = self.latest_pose()
        i0 = self.ref.nearest_index(pose[:2], self.vehicle_idx)
        self.vehicle_idx = i0
        _, v_along = self._vehicle_frenet(pose, i0)

        obstacles = []
        for track in self.tracker.confirmed_tracks():
            ts, td, _, ok = self.ref.project(track.points, i0, 4.0, self.p['horizon'] + 2.0)
            if not ok.any():
                continue
            ts, td = ts[ok], td[ok]
            infl = self.p['obstacle_inflation']
            s0, s1 = ts.min() - infl, ts.max() + infl
            d_lo, d_hi = td.min() - infl, td.max() + infl
            # Only the faces toward the vehicle are visible: assume a minimum extent
            # beyond them (away from the vehicle / toward the far side of the box).
            s1 = max(s1, s0 + self.p['min_obstacle_length'])
            # Unknown lateral extent while only a narrow part is visible: extend both ways.
            short = self.p['min_obstacle_width'] - (d_hi - d_lo)
            if short > 0.0:
                d_lo, d_hi = d_lo - short, d_hi + short
            obstacles.append(FrenetObstacle(track.id, s0, s1, d_lo, d_hi))

        plan = self.planner.plan(i0, pose, v_along, obstacles, self.previous_sides)
        if plan is None:                      # ← 여기부터 추가
            # Retry with smaller margins before giving up and stopping.
            keys = ('obstacle_hard_clearance', 'boundary_hard_margin')
            saved = [self.p[k] for k in keys]
            self.p[keys[0]], self.p[keys[1]] = 0.01, -0.05
            plan = self.planner.plan(i0, pose, v_along, obstacles, self.previous_sides)
            self.p[keys[0]], self.p[keys[1]] = saved  
         
        self.plan_times.append(time.monotonic() - start)
        if plan is None:
            reasons = ', '.join(f'{k}:{v}' for k, v in self.planner.last_reasons.items())
            self.plan, self.plan_status = None, f'no safe candidate ({reasons})'
            self.get_logger().warn(f'STOP - {self.plan_status}', throttle_duration_sec=1.0)
        else:
            changed = {tid: side for tid, side in plan.sides.items()
                       if self.previous_sides.get(tid) != side}
            for tid, side in changed.items():
                self.get_logger().info(
                    f'Obstacle #{tid}: pass on the {side} (ramp {plan.ramp:.1f} m, overshoot '
                    f'{plan.overshoot:.1f} m, predicted gap obstacle {plan.obstacle_gap:.2f} m / '
                    f'boundary {plan.boundary_gap:.2f} m, simulated {plan.simulated})')
            self.previous_sides.update(plan.sides)
            self.plan, self.plan_status = (plan, v_along), None
        self.publish_markers(i0, obstacles)
        if plan is not None:
            self.publish_predicted(plan.predicted)
        self.get_logger().info(
            f'plan {np.mean(self.plan_times) * 1000:.1f} ms avg, tracks='
            f'{len(self.tracker.tracks)} confirmed={len(obstacles)}',
            throttle_duration_sec=10.0)

    # ---------------------------------------------------------------- outputs
    def on_trigger(self, _msg):
        self.publish_paths()

    def on_watchdog(self):
        # Keep commanding (or stopping) even if the 100 Hz trigger topic disappears.
        if time.monotonic() - self.last_publish_wall > self.p['watchdog_period']:
            self.publish_paths()

    def publish_paths(self):
        self.last_publish_wall = time.monotonic()
        stamp = self.get_clock().now().to_msg()
        body = Path()
        body.header.stamp = stamp
        body.header.frame_id = self.p['body_frame']
        glob = Path()
        glob.header.stamp = stamp
        glob.header.frame_id = self.p['global_frame']

        pose = self.latest_pose()
        problem = self.health()
        if problem is None and self.plan is None:
            problem = self.plan_status or 'no plan yet'
        if problem is not None or pose is None:
            self.get_logger().warn(f'Publishing empty path (stop): {problem}',
                                   throttle_duration_sec=2.0)
            self.pub_body.publish(body)
            self.pub_global.publish(glob)
            return

        plan, _ = self.plan
        i_now = self.ref.nearest_index(pose[:2], self.vehicle_idx)
        _, along = self._vehicle_frenet(pose, i_now)
        # Vehicle position expressed in the plan's s coordinate.
        offset = plan.s[0] + ((i_now - plan.idx[0]) % self.ref.n) * self.ref.ds + along
        step = max(1, int(round(self.p['output_spacing'] / self.ref.ds)))
        start = int(np.searchsorted(plan.s, offset))
        end = int(np.searchsorted(plan.s, offset + self.p['output_length'])) + 1
        xy = plan.xy[start:end:step]
        if len(xy) < 3:
            self.get_logger().warn('Plan too short for current position (stop)',
                                   throttle_duration_sec=2.0)
            self.pub_body.publish(body)
            self.pub_global.publish(glob)
            return

        heading = np.arctan2(*np.gradient(xy, axis=0)[:, ::-1].T)
        local = map_to_body(xy, pose)
        for (gx, gy), (bx, by), yaw in zip(xy, local, heading):
            gp = PoseStamped()
            gp.header = glob.header
            gp.pose.position.x, gp.pose.position.y = float(gx), float(gy)
            gp.pose.orientation.z, gp.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            glob.poses.append(gp)
            bp = PoseStamped()
            bp.header = body.header
            bp.pose.position.x, bp.pose.position.y = float(bx), float(by)
            byaw = yaw - pose[2]
            bp.pose.orientation.z, bp.pose.orientation.w = math.sin(byaw / 2), math.cos(byaw / 2)
            body.poses.append(bp)
        self.pub_body.publish(body)
        self.pub_global.publish(glob)

    def publish_predicted(self, poses):
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.p['global_frame']
        for x, y, yaw in poses[::2]:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            msg.poses.append(ps)
        self.pub_predicted.publish(msg)

    def publish_markers(self, i0, obstacles):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        for o in obstacles:
            m = Marker()
            m.header.frame_id = self.p['global_frame']
            m.header.stamp = stamp
            m.ns = 'avoidance_obstacles'
            m.id = o.track_id
            m.type = Marker.LINE_STRIP
            m.scale.x = 0.05
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.1, 0.1, 1.0
            corners = self.ref.to_xy(i0, [o.s0, o.s1, o.s1, o.s0, o.s0],
                                     [o.d_lo, o.d_lo, o.d_hi, o.d_hi, o.d_lo])
            m.points = [Point(x=float(x), y=float(y), z=0.1) for x, y in corners]
            markers.markers.append(m)
        self.pub_markers.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
