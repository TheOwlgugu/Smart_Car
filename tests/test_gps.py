import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.geo import Geo, Projection
from app.localization import Localization, Pose
from app.session import Session
from driver.gps import GpsReader, check_port
from driver.nmea import GpsFix, Observations, parse
from driver.storage import format_map_doc
from runtime.position import PositionTracker
from tests.test_session import MAP_FRAME, META_FRAME
from user.bootstrap import start_gps

GGA = '$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47'


def sentence(body):
    check = 0
    for b in body.encode():
        check ^= b
    return '${}*{:02X}'.format(body, check)


def fix(t, x=4, y=.5):
    return GpsFix(t, y, x, True, 1, 8, 1., t, 'GGA')


class ParserTests(unittest.TestCase):
    def test_known_vector(self):
        data = parse(GGA.encode(), 7)
        self.assertAlmostEqual(data.lat, 48.1173)
        self.assertAlmostEqual(data.lon, 11+31/60)
        self.assertEqual(data.ts, 7)

    def test_bad_data(self):
        for line in (GGA[:-1]+'1', b'\xff', '$', '', sentence('GPGGA,123519'),
                     sentence('GPGGA,123519,4960,N,01100,E,1,08,1')):
            self.assertIsNone(parse(line, 0))

    def test_no_fix(self):
        self.assertFalse(parse(sentence('GPGGA,123519,,,,,0,00,99.9'), 0).valid)

    def test_rmc(self):
        msg = parse(sentence('GNRMC,123519.00,A,1230,S,00330,W,0,0'), 1)
        self.assertEqual((msg.lat, msg.lon), (-12.5, -3.5))

    def test_void_and_duplicate(self):
        obs = Observations()
        obs.feed(sentence('GPRMC,123519.00,V,,,,,'), 1)
        self.assertFalse(obs.feed(GGA, 1.1).valid)
        self.assertIsNone(obs.feed(GGA, 1.2))

    def test_shared_port(self):
        with self.assertRaises(ValueError):
            check_port('/dev/ttycar', '/dev/ttycar')

    def test_disabled(self):
        with patch('user.bootstrap.GpsReader') as maker:
            self.assertIsNone(start_gps({}, {}, Mock()))
            maker.assert_not_called()

    def test_reconnect_partial_reads_shutdown(self):
        done = threading.Event()
        chunks = iter([GGA[:8].encode(), GGA[8:].encode()+b'\r\n'])

        class Port:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True

            def readline(self, size):
                time.sleep(.002)
                return next(chunks, b'')

        port = Port()
        factory = Mock(side_effect=[OSError('offline'), port])
        reader = GpsReader(factory=factory, retry=.001, on_line=lambda *_: done.set())
        reader.start()
        try:
            self.assertTrue(done.wait(2))
            self.assertTrue(reader.latest.valid)
        finally:
            reader.stop()
        self.assertTrue(port.closed)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.geo = Projection(30, 30, 1., Geo(0, 0, 30, 30))
        self.loc = Localization(self.geo)
        self.loc.reset((.5, .5, 1))

    def test_conversion(self):
        p = Projection(6, 5, .5, Geo(30, 120, 31, 122))
        self.assertEqual(p.gps_to_world(31, 122), (3, 2.5))
        self.assertEqual(p.gps_to_cell(*p.cell_to_gps(4, 2)), (4, 2))
        self.assertIsNone(p.gps_to_cell(31, 122))
        self.assertIsNone(p.gps_to_cell(29, 120))

    def test_invalid_geo(self):
        for g in (None, {}, Geo(1, 2, 1, 3).as_dict(), Geo(0, False, 1, 1).as_dict()):
            self.assertIsNone(Geo.parse(g))

    def test_still(self):
        for i in range(10):
            self.loc.update_gps(fix(i), i)
        self.assertEqual(self.loc.pose, (.5, .5, 1))
        self.assertEqual(self.loc.snapshot(9).reason, 'stationary')

    def test_increment_and_cap(self):
        l = self.loc
        l.update_gps(fix(1), 1)
        l.update_odometry((1, .5, 2), 2)
        l.update_gps(fix(2), 2)
        l.update_gps(fix(2), 2.1)
        self.assertEqual(l.pose, (1.2, .5, 2))
        l.update_odometry((2, .5, 3), 3)
        self.assertAlmostEqual(l.pose.x, 2.2)
        self.assertEqual(l.pose.yaw, 3)

    def test_timeout_recovery(self):
        for t in (1, 2, 6, 7):
            self.loc.update_gps(fix(t), t)
            if t == 2:
                self.assertEqual(self.loc.snapshot(5).reason, 'timeout')
            if t == 6:
                self.assertEqual(self.loc.snapshot(t).reason, 'recovering')
        self.assertEqual(self.loc.snapshot(7).status, 'ok')

    def test_low_quality(self):
        for f in (fix(1)._replace(num_sat=4), fix(2)._replace(hdop=3)):
            self.loc.update_gps(f, f.ts)
            self.assertEqual(self.loc.snapshot(f.ts).reason, 'quality')

    def test_lock(self):
        for t in range(3):
            self.loc.update_gps(fix(t, 15), t)
        self.loc.update_odometry((2, .5, 1), 4)
        self.loc.update_gps(fix(4), 4)
        self.assertEqual(self.loc.snapshot(4).reason, 'jump_locked')
        self.assertEqual(self.loc.pose.x, 2)
        self.loc.reset((.5, .5, 0))
        self.assertFalse(self.loc.locked)

    def test_hysteresis(self):
        for x, expected in [(1.1, (0, 0)), (1.2, (1, 0)), (.9, (1, 0)), (-1, None)]:
            self.loc.update_odometry((x, .5, 0), 1)
            self.assertEqual(self.loc.cell, expected)

    def test_session_projection_and_telemetry(self):
        s = Session('gps')
        g = Geo(0, 0, 3, 3).as_dict()
        s.on_text(json.dumps(dict(json.loads(MAP_FRAME), Geo=g)), 0)
        s.on_text(META_FRAME, 0)
        for d in (s.grid.to_terrain_dict(), s.grid.to_tmap_dict()):
            self.assertEqual(json.loads(format_map_doc(d))['Geo'], g)
        reader = SimpleNamespace(latest=None, connected=True)
        tracker = PositionTracker(reader, 1., {'initial_yaw_rad': 0})
        msg = SimpleNamespace(vx=1., vy=0., wz=0.)
        for t in (1, 1.1, 1.1):
            tracker.tick(s, (msg, t), t)
        self.assertAlmostEqual(tracker.snapshot().pose.x, .6)
        s.on_text(MAP_FRAME, 2)
        reader.latest = fix(2)
        tracker.tick(s, None, 2)
        self.assertEqual(tracker.snapshot().pose, Pose(.5, .5, 0))
        self.assertEqual(tracker.snapshot(2).reason, 'no_geo')
