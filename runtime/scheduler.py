"""周期任务。网络收帧由 NetworkClient 自行驱动，这里只处理主动发送。

各任务共享一个 asyncio 线程。一次控制周期只取一次单调时钟，单位为秒。
周期为目标间隔，若发送阻塞，实际间隔会延长。底盘串口另有独立线程和看门狗。
"""
import asyncio
import time

from runtime.drive_output import may_drive

TICK_INTERVAL = 0.05
STATUS_EVERY = 15.0


async def tick_loop(session, client, drive, sources, log):
    """先处理上轮待申领的障碍，再输出速度，最后收集本拍新增障碍。

    sources 为有序的 (名称, 来源) 序列。每个来源只返回格子，统一经过
    Session.add_obstacle 更新 Tmap。新障碍通常在下一拍才触发 req。
    """
    while True:
        now = time.monotonic()
        for frame in session.tick(now):
            await client.send(frame)

        tracker = getattr(session, "position", None)
        if tracker is not None:
            try:
                tracker.tick(session, drive.sample, now)
            except Exception:
                log.exception("辅助定位失败，停止定位更新")
                session.position = None
        drive.tick(now, may_drive(session))

        for name, source in sources:
            try:
                cells = source.tick(session, now)
            except Exception:
                # 隔离可选来源。会话错误与底盘异常必须上抛，由控制器停车。
                log.exception("%s异常，本拍跳过", name)
                continue
            for x, y in cells:
                for frame in session.add_obstacle(x, y, now):
                    await client.send(frame)

        await asyncio.sleep(TICK_INTERVAL)


async def watch_serial(drive, log):
    """独立轮询，避免网络收发等待期间漏报串口线程退出。"""
    while drive.fatal is None:
        await asyncio.sleep(TICK_INTERVAL)
    log.critical("串口 I/O 异常退出：%s", drive.fatal)
    log.critical("车可能仍在按最后速度行驶，请立刻拨底盘 EN 开关停车")


async def status_loop(session, client, drive, log, vision=None):
    """低频输出诊断摘要。可选视觉的诊断失败不影响控制任务。"""
    while True:
        await asyncio.sleep(STATUS_EVERY)
        stats = session.stats
        if getattr(session, "position", None) is not None:
            log.info("GPS %s", session.position.summary())
        vision_text = ""
        if vision is not None:
            try:
                vision_text = " | 视觉 %s" % vision.snapshot()
            except Exception:
                log.exception("读取视觉状态失败")
        log.info("状态 %s | 收 %d 发 %d push %d | 重连 %d | %s%s",
                 session.snapshot(), stats["in"], stats["out"], stats["push"],
                 client.connects, drive.snapshot(), vision_text)
