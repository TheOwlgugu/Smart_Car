"""Single-writer fusion. Odometry input is absolute and never GPS-corrected."""
import math
import time
from collections import namedtuple

Pose = namedtuple('Pose', 'x y yaw')
State = namedtuple('State', 'pose cell odom_pose gps_pose fix status gps_age in_bounds reason')
DEFAULTS = dict(min_sat=5, max_hdop=2.5, timeout=3., gain=.1,
                max_step=.2, jump=10., hysteresis=.15)


class Localization:
    def __init__(self, projection, config=None):
        self.geo = projection
        self.cfg = {k: (config or {}).get(k, v) for k, v in DEFAULTS.items()}
        if (not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                    for v in self.cfg.values()) or self.cfg['gain'] > 1
                or self.cfg['hysteresis'] >= .5):
            raise ValueError('invalid GPS thresholds')
        self.reset(None)

    def reset(self, pose):
        self.pose = self.odom = Pose(*pose) if pose is not None else None
        self.cell = self.fix = self.xy = self.moved = None
        self.good = self.bad = 0
        self.locked = False
        self.reason = 'waiting'
        self._cell()

    def _cell(self):
        if self.pose is None:
            return
        new = self.geo.world_to_cell(*self.pose[:2])
        if new and self.cell:
            h = self.cfg['hysteresis']
            new = tuple(old if old-h <= p/self.geo.size < old+1+h else nxt
                        for old, nxt, p in zip(self.cell, new, self.pose))
        self.cell = new

    def update_odometry(self, pose, now):
        if self.pose is None:
            raise ValueError('reset with a start pose first')
        x, y, yaw = pose
        dx, dy = x-self.odom.x, y-self.odom.y
        if math.hypot(dx, dy) > 1e-6:
            self.moved = now
        self.pose = Pose(self.pose.x+dx, self.pose.y+dy, yaw)
        self.odom = Pose(*pose)
        self._cell()

    def update_gps(self, fix, now=None):
        now = time.monotonic() if now is None else now
        if fix is None or (self.fix and fix.ts <= self.fix.ts):
            return
        c = self.cfg
        if self.fix and fix.ts-self.fix.ts >= c['timeout']:
            self.good = self.bad = 0
        self.fix, self.xy = fix, None
        if not self.geo.bounds or self.pose is None:
            self.reason = 'no_geo' if not self.geo.bounds else 'waiting_start'
        elif not 0 <= now-fix.ts < c['timeout']:
            self.reason = 'stale'
        elif (not fix.valid or fix.kind != 'GGA' or fix.num_sat < c['min_sat']
              or fix.hdop > c['max_hdop']):
            self.reason = 'quality'
        else:
            self.xy = self.geo.gps_to_world(fix.lat, fix.lon)
            dx, dy = self.xy[0]-self.pose.x, self.xy[1]-self.pose.y
            d = math.hypot(dx, dy)
            if d > c['jump']:
                self.bad += 1
                self.locked |= self.bad >= 3
                self.good, self.reason = 0, 'jump'
                return
            if self.geo.world_to_cell(*self.xy) is None:
                self.reason = 'outside'
            elif not self.locked:
                self.bad = 0
                self.good += 1
                if self.good < 2:
                    self.reason = 'recovering'
                elif self.moved is None or not 0 <= now-self.moved <= .15:
                    self.reason = 'stationary'
                else:
                    scale = min(c['gain'], c['max_step']/max(d, 1e-12))
                    self.pose = Pose(self.pose.x+scale*dx, self.pose.y+scale*dy,
                                     self.pose.yaw)
                    self.reason = 'corrected'
                    self._cell()
                return
        self.good = self.bad = 0

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        age = now-self.fix.ts if self.fix else None
        reason = self.reason
        if self.locked:
            reason = 'jump_locked'
        elif reason not in ('no_geo', 'waiting_start') and age is not None and age >= self.cfg['timeout']:
            reason = 'timeout'
        status = 'ok' if reason in ('stationary', 'corrected') else 'degraded'
        return State(self.pose, self.cell, self.odom, self.xy, self.fix, status,
                     age, self.cell is not None, reason)
