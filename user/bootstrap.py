"""把配置和具体实现接到运行层。只在此处选择设备、速度源和可选调试功能。

阅读顺序从 launch 开始。先验证配置、准备存储，再打开串口，最后启动网络和视觉。
替换设备时传入构造函数即可，runtime 无需知道车型、WebSocket 库或 YOLO。
"""
import socket
import time

from app.session import Session
from driver import car_base
from driver.gps import GpsReader, check_port
from runtime.position import PositionTracker
from driver.serial_driver import SerialDriver, SerialUnavailable
from driver.storage import Storage
from runtime import controller
from runtime.commands import make_on_frame, on_disconnect
from runtime.drive_output import DriveOutput
from user.initialization import get_ws_uri, project_root

#: 退出码
EXIT_OK = 0
EXIT_USAGE = 2          # 配置 / 车驱动 / 串口打不开（且要求动车）
EXIT_SERIAL_FATAL = 3   # 串口 I/O 异常：车可能还在跑

#: 缺省值（config.json 里没写时用）
DEFAULT_CAR_MODE = "wheeltec_r550"
DEFAULT_PORT = "/dev/ttycar"
DEFAULT_BAUDRATE = 115200
DEFAULT_MAX_SPEED = 0.5
DEFAULT_WATCHDOG = 0.3


def launch(args, config, log, client_factory=None, serial_factory=None,
           storage=None, vision_factory=None):
    """启动一个会话。可预期的启动失败返回 2，运行中串口故障返回 3。"""
    if client_factory is None:
        try:
            from driver.network_client import NetworkClient
        except ImportError as exc:
            log.error("无法加载网络客户端，请检查 websockets 和虚拟环境：%s", exc)
            return EXIT_USAGE
        client_factory = NetworkClient

    try:
        if not isinstance(config, dict):
            raise ValueError("配置文件顶层必须是对象")
        uri = args.uri or get_ws_uri(config)
        car_id = args.car_id or config.get("car_id") or ("car-" + socket.gethostname())
        motion = config.get("motion") or {}
        if not isinstance(motion, dict):
            raise ValueError("motion 配置必须是对象")
        path_cfg = config.get("path") or {}
        if not isinstance(path_cfg, dict):
            raise ValueError("path 配置必须是对象")
        car = car_base.load_car_driver(
            motion.get("car_mode") or DEFAULT_CAR_MODE, motion, log)
        limit = speed_limit(motion, car.CAPS)
        source = build_speed_source(args, limit, log)
        session = build_session(car_id, storage, log, path_cfg)
        drive = open_drive(car, motion, source, log, serial_factory)
    except (car_base.CarDriverError, SerialUnavailable, OSError, KeyError,
            TypeError, ValueError) as exc:
        log.error("启动失败，请检查配置、存储或底盘：%s", exc)
        return EXIT_USAGE

    # 从串口打开的下一步起保护其生命周期，客户端构造失败也必须关闭设备。
    vision = tracker = None
    try:
        log.info("carId=%s 目标=%s 车型=%s 速度上限=%.2f m/s", car_id, uri, car.MODE, limit)
        client = client_factory(
            uri,
            on_connect=lambda: session.on_connected(time.monotonic()),
            on_frame=make_on_frame(session, drive, log),
            on_disconnect=lambda: on_disconnect(session, drive, log),
        )
        vision = start_vision(config, motion, log, vision_factory)
        tracker = start_gps(config, motion, log)
        session.position = tracker
        sources = obstacle_sources(vision, args.inject, log)
        controller.run(session, client, drive, sources, log, vision)
    finally:
        try:
            drive.shutdown()
        finally:
            try:
                stop_vision(vision, log)
            finally:
                if tracker:
                    tracker.reader.stop()

    return EXIT_SERIAL_FATAL if drive.fatal is not None else EXIT_OK


def start_gps(config, motion, log):
    try:
        cfg = config.get("gps") or {}
        if cfg.get("enabled") is not True:
            return None
        port = cfg.get("port", "/dev/ttyTHS1")
        check_port(port, motion.get("port") or DEFAULT_PORT)
        reader = GpsReader(port, cfg.get("baudrate", 9600))
        tracker = PositionTracker(reader, motion.get("cell_size", 1.), cfg)
        reader.start()
        return tracker
    except Exception:
        log.exception("GPS 初始化失败，停用辅助定位")
        return None


def build_session(car_id, storage, log, path_config=None):
    """创建存储目录并清理上次中断的临时文件。会话只使用存储回调。"""
    if storage is None:
        storage = Storage(project_root())
    storage.ensure()
    removed = storage.cleanup()
    if removed:
        log.info("清理了 %d 个残留临时文件", removed)
    log.info("存储 %s", storage.describe())
    turn_penalty = (path_config or {}).get("turn_penalty", 1.0)
    return Session(car_id, storage=storage, turn_penalty=float(turn_penalty))


def speed_limit(motion, caps):
    """速度上限：config 的 max_speed 与车插件声明的 CAPS.max_speed 取小。"""
    configured = float(motion.get("max_speed") or DEFAULT_MAX_SPEED)
    declared = getattr(caps, "max_speed", None)
    if declared is None:
        return configured
    return min(configured, float(declared))


def build_speed_source(args, limit, log):
    """速度源的唯一选择点。自动行驶接入前，默认只允许输出停车帧。"""
    if not args.bench_speed:
        log.info("速度源未启用：Start 后车不会动")
        return None

    from debug.bench_drive import BenchDrive
    source = BenchDrive(args.bench_speed, max_speed=limit)
    if source.clamped:
        log.warning("--bench-speed %.2f 已限制到 %.2f m/s", args.bench_speed, source.speed)
    log.warning("台架定速已启用：Start 后以 %.2f m/s 直行，无终点判定", source.speed)
    return source


def open_drive(car, motion, source, log, factory=None):
    """串口不可用时，仅允许未要求行驶的会话继续联网。"""
    boot = float(getattr(car, "boot_ignore_seconds", 0.0) or 0.0)
    if boot > 0:
        log.warning("底盘上电头 %.0f 秒会丢弃指令，请等够时间再按 Start", boot)

    try:
        serial, link = build_serial(car, motion, log, factory)
        serial.start()
    except SerialUnavailable as exc:
        if source is not None and source.enabled:
            raise
        log.warning("串口不可用，本次只跑网络：%s", exc)
        serial, link = None, None
    return DriveOutput(car, serial, source, link=link, log=log)


def build_serial(car, motion, log, factory=None):
    """按配置造串口驱动（不 start）。返回 (serial, link)。"""
    link = car_base.ChassisLink(car)
    maker = factory or SerialDriver
    serial = maker(
        motion.get("port") or DEFAULT_PORT,
        int(motion.get("baudrate") or DEFAULT_BAUDRATE),
        watchdog=float(motion.get("watchdog") or DEFAULT_WATCHDOG),
        idle_frame=car.encode_idle(),
        on_chunk=link.feed,
        log=log,
    )
    return serial, link


def build_vision(config, motion, log, factory=None):
    """vision.enabled=true 才装配；关时返回 None，不导入 torch/cv2、不起进程。"""
    vision_config = config.get("vision") or {}
    if not isinstance(vision_config, dict):
        raise ValueError("vision 配置必须是对象")
    if not vision_config.get("enabled", False):
        return None
    if factory is None:
        from vision.bridge import VisionBridge
        factory = VisionBridge
    cell_size = motion.get("cell_size")
    if cell_size is None:
        cell_size = 1.0
    return factory(vision_config, project_root(), cell_size=cell_size, log=log)


def start_vision(config, motion, log, factory=None):
    """视觉可独立降级。即使启动到一半失败，也尝试回收已创建的子进程。"""
    vision = None
    try:
        vision = build_vision(config, motion, log, factory)
        if vision is not None:
            vision.start()
        return vision
    except Exception as exc:
        log.error("视觉启动失败，网络和底盘继续运行：%s", exc)
        stop_vision(vision, log)
        return None


def stop_vision(vision, log):
    """清理失败只记日志，避免覆盖触发退出的原始异常。"""
    if vision is None:
        return
    try:
        vision.stop()
    except Exception as exc:
        log.warning("停止视觉失败：%s", exc)


def obstacle_sources(vision, injects, log):
    """保持每拍先视觉、再模拟的顺序。默认不加载任何模拟障碍代码。"""
    sources = []
    if vision is not None:
        sources.append(("视觉桥接", vision))
    if injects:
        from debug.obstacle_injector import ObstacleInjector, parse_injects
        points = parse_injects(injects, log)
        if points:
            sources.append(("模拟障碍", ObstacleInjector(points, log)))
    return sources
