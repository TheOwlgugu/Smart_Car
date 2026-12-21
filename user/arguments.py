"""主程序命令行。覆盖值仅本次有效，不写回用户配置。"""
import argparse


def parse_args(argv=None):
    """两项调试参数默认关闭。重复 --inject 会保留输入顺序。"""
    parser = argparse.ArgumentParser(description="Nano 端主程序")
    parser.add_argument("--uri", default=None, help="覆盖 config.json 里的 WebSocket 地址")
    parser.add_argument("--car-id", default=None, help="覆盖 config.json 里的 car_id")
    parser.add_argument("--inject", action="append", default=[],
                        metavar="X,Y", help="Start 之后注入一个障碍，可重复")
    parser.add_argument("--bench-speed", type=float, default=0.0, metavar="MPS",
                        help="台架定速直行的线速度，默认 0（不动）。只用于冒烟")
    parser.add_argument("--verbose", action="store_true", help="打开 DEBUG 日志（含每一帧）")
    return parser.parse_args(argv)
