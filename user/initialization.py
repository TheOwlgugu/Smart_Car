# -*- coding: utf-8 -*-
"""启动环境：定位工程、读取用户配置、选择服务器、配置日志。"""
import json
import logging
import os
import sys

CONFIG_NAME = "config.json"


LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)-12s %(message)s"
LOG_DATE = "%H:%M:%S"


def project_root():
    """smart_car 根目录（本文件的上一级的上一级）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def config_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_NAME)


def load_config():
    """主程序要求配置存在且可解码，路径相对本模块，与启动目录无关。"""
    path = config_path()
    if not os.path.exists(path):
        raise FileNotFoundError("找不到配置文件: %s" % path)

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def get_ws_uri(config=None):
    """拼出 ws://<ip>:<port>。config 传进来可以避免重复读盘。"""
    if config is None:
        config = load_config()

    target_name = config.get("current_target")
    servers = config.get("servers", {})

    if not isinstance(servers, dict) or target_name not in servers:
        raise ValueError("配置错误: 找不到名为 '%s' 的服务器" % target_name)

    target = servers[target_name]
    uri = "ws://%s:%s" % (target["ip"], target["port"])
    print("[初始化] 加载目标: %s -> %s" % (target_name, uri))
    return uri


def setup_logging(verbose):
    """默认只输出业务日志，--verbose 同时打开网络收发明细。"""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE,
        stream=sys.stdout,
    )
    # websockets 自己的日志比较吵，只在 debug 时要
    logging.getLogger("websockets").setLevel(
        logging.DEBUG if verbose else logging.WARNING)
