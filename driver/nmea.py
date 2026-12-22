"""Checked NMEA-0183 observations. No serial or wall clock dependencies."""
import math
import re
from collections import namedtuple

GpsFix = namedtuple('GpsFix', 'utc lat lon valid quality num_sat hdop ts kind')


def _degrees(value, side, digits, signs, limit):
    if side not in tuple(signs) or not re.fullmatch(
            r'[0-9]{%d}(?:\.[0-9]+)?' % (digits + 2), value):
        raise ValueError
    minutes = float(value[digits:])
    result = int(value[:digits]) + minutes / 60
    if minutes >= 60 or result > limit:
        raise ValueError
    return result if side == signs[0] else -result


def parse(line, ts):
    """None = corrupt/unsupported. A receiver reporting no fix is explicit."""
    try:
        if isinstance(line, bytes):
            line = line.decode('ascii')
        body, check = line.strip().split('*')
        if not re.fullmatch(r'\$[A-Z]{2}(GGA|RMC),[ -~]+', body):
            return None
        xor = 0
        for byte in body[1:].encode('ascii'):
            xor ^= byte
        if check.upper() != '%02X' % xor:
            return None
        f = body[1:].split(',')
        kind = f[0][2:]
        utc = f[1]
        if not re.fullmatch(r'(?:[01]\d|2[0-3])[0-5]\d[0-5]\d(?:\.\d+)?', utc):
            return None
        utc = float(utc)
        if kind == 'GGA':
            q, sats, hdop = int(f[6]), int(f[7] or 0), float(f[8] or 'inf')
            valid = q in (1, 2) and math.isfinite(hdop) and hdop > 0
            i = 2
        else:
            q = sats = hdop = None
            valid = f[2] == 'A'
            i = 3
        lat = lon = None
        if valid:
            lat = _degrees(f[i], f[i+1], 2, 'NS', 90)
            lon = _degrees(f[i+2], f[i+3], 3, 'EW', 180)
        return GpsFix(utc, lat, lon, valid, q, sats, hdop, ts, kind)
    except (ValueError, IndexError, OverflowError):
        return None


class Observations:
    """Publish GGA once per epoch. An RMC void vetoes a matching epoch."""
    def __init__(self):
        self.latest = self.rmc = self.gga = None

    def feed(self, line, ts):
        fix = parse(line, ts)
        if fix is None:
            return None
        if fix.kind == 'RMC':
            self.rmc = fix
            if fix.valid:
                return None
        else:
            if self.gga and fix.utc == self.gga.utc:
                return None
            self.gga = fix
            if self.rmc and self.rmc.utc == fix.utc and not self.rmc.valid:
                fix = fix._replace(valid=False)
        self.latest = fix
        return fix
