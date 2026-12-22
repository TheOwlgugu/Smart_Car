"""North-up rectangular WGS84 map. Bounds are outer corners."""
import math
from collections import namedtuple


class Geo(namedtuple('Bounds', 'south west north east')):
    __slots__ = ()

    @classmethod
    def parse(cls, data):
        try:
            sw, ne = data['SouthWest'], data['NorthEast']
            g = cls(sw['Lat'], sw['Lon'], ne['Lat'], ne['Lon'])
            if (all(type(v) in (float, int) for v in g)
                    and -90 <= g.south < g.north <= 90
                    and -180 <= g.west < g.east <= 180):
                return g
        except (KeyError, TypeError):
            pass
        return None

    def as_dict(self):
        return dict(SouthWest=dict(Lat=self.south, Lon=self.west),
                    NorthEast=dict(Lat=self.north, Lon=self.east))


class Projection:
    def __init__(self, width, height, size, bounds=None):
        if min(width, height, size) <= 0 or not math.isfinite(size):
            raise ValueError('invalid map dimensions')
        self.width, self.height, self.size = width, height, size
        self.bounds = bounds

    def gps_to_world(self, lat, lon):
        b = self.bounds
        return ((lon-b.west)/(b.east-b.west)*self.width*self.size,
                (lat-b.south)/(b.north-b.south)*self.height*self.size)

    def world_to_gps(self, x, y):
        b = self.bounds
        return (b.south + y/(self.height*self.size)*(b.north-b.south),
                b.west + x/(self.width*self.size)*(b.east-b.west))

    def world_to_cell(self, x, y):
        if 0 <= x < self.width*self.size and 0 <= y < self.height*self.size:
            return math.floor(x/self.size), math.floor(y/self.size)
        return None

    def gps_to_cell(self, lat, lon):
        return self.world_to_cell(*self.gps_to_world(lat, lon))

    def center(self, x, y):
        return (x+.5)*self.size, (y+.5)*self.size

    def cell_to_gps(self, x, y):
        return self.world_to_gps(*self.center(x, y))
