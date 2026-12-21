"""网络回调与车辆动作的顺序约束，见 Nanodocs/Nano/car-motion.md §6。

NetworkClient 同步调用这里并发送返回的帧。Session 负责回合及地图，
速度源只维护自身的行驶许可。两者都收命令，不能用回合状态替代速度许可。
"""
import time

from driver.protocol import normalize_command


def apply_command(source, command, now):
    """命令已经过协议归一化。回合处理完成后，再更新速度源。"""
    if command == "Start":
        source.arm(now)
    elif command == "R":
        source.resume(now)
    elif command == "P":
        source.pause(now)
    elif command == "End":
        source.stop(now)


def make_on_frame(session, drive, log):
    """先处理紧急停车，再交给 Session。JSON、未知命令均不改变速度许可。"""
    def on_frame(text):
        now = time.monotonic()
        # 只预读短命令。数据帧仍由 Session 解码一次，并保留原文用于存盘。
        command = None
        if isinstance(text, str) and not text.startswith("{"):
            command = normalize_command(text)
        if command in ("P", "End"):
            drive.idle()

        frames = session.on_text(text, now)
        if command is not None and drive.source is not None:
            apply_command(drive.source, command, now)
            if command in ("P", "End") and drive.source.enabled:
                log.info("命令 %s：已置停车帧，速度源已暂停或停止", command)
        return frames

    return on_frame


def on_disconnect(session, drive, log):
    """顺序固定：置停车帧 → 撤销许可 → 清除快照可信状态。

    断线不会强制回合变成 Paused。若只重置快照，重连后补齐地图和节点
    就可能重新输出速度。必须等显式 R 或 Start 才能重新授权。
    """
    drive.idle()
    now = time.monotonic()
    if drive.source is not None:
        drive.source.pause(now)
    session.on_disconnected(now)
    log.warning("网络断开：已置停车帧；恢复需要按 R（或重新 Start）")
