"""Read-only telemetry adapter until Motion supplies absolute odometry."""
import math

from app.geo import Projection
from app.localization import Localization, Pose


class PositionTracker:
    def __init__(self, reader, size, config):
        self.reader, self.size, self.config = reader, size, config
        self.key = self.location = None
        self.yaw = config.get('initial_yaw_rad')
        if self.yaw is not None and not math.isfinite(self.yaw):
            raise ValueError('invalid initial yaw')
        Localization(Projection(1, 1, size), config)

    def tick(self, session, sample, now):
        grid = session.grid
        key = (grid.map_id(), grid.geo, grid.start, session.round_state.round_index)
        if key != self.key:
            self.location = None
            self.last = None
            self.since = now
            if grid.ready and grid.start is not None:
                geo = Projection(grid.width, grid.height, self.size, grid.geo)
                self.location = Localization(geo, self.config)
                if self.yaw is not None:
                    self.location.reset(Pose(*geo.center(*grid.start), self.yaw))
            self.key = key
        loc = self.location
        if loc is None:
            return
        if sample and loc.pose:
            msg, ts = sample
            if self.last is not None and 0 < ts-self.last < .5 and 0 <= now-ts < .5:
                dt = ts-self.last
                x, y, a = loc.odom
                c, s = math.cos(a), math.sin(a)
                loc.update_odometry(Pose(x+(msg.vx*c-msg.vy*s)*dt,
                                         y+(msg.vx*s+msg.vy*c)*dt,
                                         a+msg.wz*dt), now)
            self.last = ts
        fix = self.reader.latest
        if fix and fix.ts >= self.since and self.reader.connected:
            loc.update_gps(fix, now)

    def snapshot(self, now=None):
        return self.location.snapshot(now) if self.location else None

    def summary(self):
        state = self.snapshot()
        return 'uart={} lines={} state={} cell={} odom={} fused={} error={}'.format(
            self.reader.connected, self.reader.lines,
            state.reason if state and self.location.pose else 'waiting_map_start_yaw',
            state.cell if state else None, state.odom_pose if state else None,
            state.pose if state else None, self.reader.error)
