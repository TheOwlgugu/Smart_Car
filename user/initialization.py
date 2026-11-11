import json
import os

def get_ws_uri():
    # 获取当前文件所在目录，确保能找到同级的 config.json
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "config.json")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到配置文件: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    target_name = config.get("current_target")
    servers = config.get("servers", {})
    
    if target_name not in servers:
        raise ValueError(f"配置错误: 找不到名为 '{target_name}' 的服务器")
    
    target = servers[target_name]
    uri = f"ws://{target['ip']}:{target['port']}"
    print(f"[初始化] 加载目标: {target_name} -> {uri}")
    return uri