# -*- coding: utf-8 -*-
"""读 config.json：目标服务器地址 + 车辆身份。"""
import json
import os

CONFIG_NAME = "config.json"


def config_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_NAME)


def load_config():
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

    if target_name not in servers:
        raise ValueError("配置错误: 找不到名为 '%s' 的服务器" % target_name)

    target = servers[target_name]
    uri = "ws://%s:%s" % (target["ip"], target["port"])
    print("[初始化] 加载目标: %s -> %s" % (target_name, uri))
    return uri
