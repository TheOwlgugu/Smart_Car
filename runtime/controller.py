"""管理本次运行独占的事件循环和任务。装配层负责最终关闭底盘与视觉设备。

目标环境是 Python 3.6，显式建循环，避免依赖 asyncio.run 或 TaskGroup。
无论是网络正常结束、串口故障、任务崩溃还是 Ctrl+C，都走同一条停车路径。
"""
import asyncio

from runtime.scheduler import status_loop, tick_loop, watch_serial


def run(session, client, drive, sources, log, vision=None):
    """任一长期任务结束就停止整组。不能让网络还在线、控制循环却已退出。

    client.stop() 只能阻止再次连接，无法唤醒等待消息的协程。取消任务后还要
    让循环继续运行，直至网络上下文退出、断线回调和协程 finally 均执行完。
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    tasks = []
    try:
        tasks.append(loop.create_task(client.run()))
        tasks.append(loop.create_task(tick_loop(session, client, drive, sources, log)))
        tasks.append(loop.create_task(watch_serial(drive, log)))
        tasks.append(loop.create_task(status_loop(session, client, drive, log, vision)))
        # 保留等待任务的引用。Ctrl+C 可能直接打断 run_until_complete。
        waiter = loop.create_task(asyncio.wait(tuple(tasks), return_when=asyncio.FIRST_COMPLETED))
        tasks.append(waiter)
        done, _ = loop.run_until_complete(waiter)
        for task in done:
            task.result()  # 意外异常继续上抛，避免控制循环静默退出。
    except KeyboardInterrupt:
        log.info("收到 Ctrl+C，停车并退出")
    finally:
        try:
            drive.idle()
            client.stop()
        finally:
            close_loop(loop, tasks)


def close_loop(loop, tasks):
    """先取消，再等所有任务运行完清理代码，最后释放本次运行的循环。"""
    for task in tasks:
        task.cancel()
    try:
        loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
    finally:
        asyncio.set_event_loop(None)
        loop.close()
