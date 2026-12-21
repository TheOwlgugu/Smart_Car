# -*- coding: utf-8 -*-
"""Nano 主程序。请在工程根目录执行 python3 -m user.main。

正常运行使用 user/config.json。--help 查看覆盖参数和可选调试功能。
阅读顺序：bootstrap 创建组件 → runtime.controller 管理任务 → scheduler 执行每拍。
退出码：0 正常退出，2 启动配置或依赖不可用，3 串口运行中故障。
"""
import logging
import sys

from user.arguments import parse_args
from user.bootstrap import EXIT_USAGE, launch
from user.initialization import load_config, setup_logging


def main(argv=None, config=None, client_factory=None, serial_factory=None,
         storage=None, vision_factory=None):
    """保留原有调用签名，便于在 PC 上注入无硬件的测试替身。"""
    args = parse_args(argv)
    setup_logging(args.verbose)
    log = logging.getLogger("nano.main")
    if config is None:
        try:
            config = load_config()
        except (OSError, ValueError) as exc:
            log.error("读取配置失败：%s", exc)
            return EXIT_USAGE

    return launch(args, config, log, client_factory=client_factory,
                  serial_factory=serial_factory, storage=storage,
                  vision_factory=vision_factory)


if __name__ == "__main__":
    sys.exit(main())
