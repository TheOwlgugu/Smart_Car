"""独立底盘工具的公共准备步骤。不联网，不打开设备。"""
import sys
import time

from user.initialization import load_config


def load_tool_config():
    """与主程序不同，离线工具允许没有配置文件，命令行仍可指定设备。"""
    try:
        return load_config()
    except (OSError, ValueError):
        return {}


def load_motion_config():
    """只取底盘配置。配置节缺失时交回各工具自己的默认值。"""
    section = load_tool_config().get("motion")
    return section if isinstance(section, dict) else {}


def wait_boot(seconds, ready_message="可以开始发指令了"):
    """只用于独立工具，阻塞等待上电屏蔽期，禁止在主循环调用。"""
    if seconds <= 0:
        return
    print("底盘开机 %.0f 秒内会丢弃串口数据，等待中……（Ctrl+C 可退出）" % seconds)
    deadline = time.monotonic() + seconds
    while True:
        remain = deadline - time.monotonic()
        if remain <= 0:
            break
        sys.stdout.write("\r  还有 %4.1f 秒" % remain)
        sys.stdout.flush()
        time.sleep(min(1.0, remain))
    sys.stdout.write("\r" + " " * 24 + "\r")
    print(ready_message)
