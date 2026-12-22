"""Standalone GPS only. Never opens the chassis or starts the network."""
import argparse
import json
import time
from pathlib import Path

from app.geo import Geo, Projection
from driver.gps import GpsReader, check_port
from driver.nmea import Observations


def describe(fix, now, projection, cfg):
    if not fix:
        return 'NO GGA'
    age = now-fix.ts
    ok = (fix.valid and fix.kind == 'GGA' and age < cfg.get('timeout', 3)
          and fix.num_sat >= cfg.get('min_sat', 5)
          and fix.hdop <= cfg.get('max_hdop', 2.5))
    result = '{} age={:.1f}s {}'.format('PASS' if ok else 'REJECT', age, fix)
    if projection and fix.valid and fix.kind == 'GGA':
        xy = projection.gps_to_world(fix.lat, fix.lon)
        result += ' raw_xy={} raw_cell={}'.format(xy, projection.world_to_cell(*xy))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--raw', action='store_true')
    mode.add_argument('--monitor', action='store_true')
    mode.add_argument('--replay')
    parser.add_argument('--port')
    parser.add_argument('--baud', type=int)
    parser.add_argument('--record')
    parser.add_argument('--map')
    args = parser.parse_args()
    config = json.loads((Path(__file__).resolve().parents[1] /
                         'user/config.json').read_text('utf-8-sig'))
    cfg, motion = config.get('gps', {}), config['motion']
    projection = None
    if args.map:
        data = json.loads(Path(args.map).read_text('utf-8-sig'))
        bounds = Geo.parse(data.get('Geo'))
        if not bounds:
            parser.error('missing or invalid Geo')
        projection = Projection(data['Width'], data['Height'], motion['cell_size'], bounds)

    if args.replay:
        if args.record:
            parser.error('cannot record during replay')
        obs = Observations()
        with open(args.replay, encoding='utf-8') as stream:
            for row in stream:
                ts, line = json.loads(row)
                fix = obs.feed(line, ts)
                if fix:
                    print('{:.2f} {}'.format(ts, describe(fix, ts, projection, cfg)))
        return

    port = args.port or cfg.get('port', '/dev/ttyTHS1')
    check_port(port, motion.get('port') or '/dev/ttycar')
    output = open(args.record, 'x', encoding='utf-8') if args.record else None
    start = time.monotonic()

    def receive(data, ts):
        line = data.decode('ascii', 'replace').strip()
        if output:
            print(json.dumps([ts-start, line]), file=output, flush=True)
        if args.raw:
            print(line, flush=True)

    reader = GpsReader(port, args.baud or cfg.get('baudrate', 9600), on_line=receive)
    reader.start()
    try:
        while True:
            time.sleep(1)
            if not reader.connected:
                print('DISCONNECTED', port, reader.error, flush=True)
            elif not args.raw:
                print(port, reader.lines, describe(reader.latest, time.monotonic(),
                                                    projection, cfg), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        if output:
            output.close()


if __name__ == '__main__':
    main()
