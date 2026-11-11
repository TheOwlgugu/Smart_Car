import sys
import os
import asyncio

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入自定义模块
from user.initialization import get_ws_uri
from driver.network_client import NetworkClient

def handle_unity_message(data):
    # 具体的业务逻辑也都分离出去，main里只留个壳子
    print(f"[主干] 收到消息: {data}")

async def main_business_logic(net):
    await asyncio.sleep(1)
    await net.send_message({"status": "Nano Ready"})
    while True:
        await asyncio.sleep(1)

async def main():
    # 1. 初始化（获取地址）
    ws_uri = get_ws_uri()
    
    # 2. 实例化网络
    net_client = NetworkClient(ws_uri, handle_unity_message)
    
    # 3. 启动引擎
    await asyncio.gather(
        net_client.connect(),
        main_business_logic(net_client)
    )

if __name__ == "__main__":
     # 获取事件循环
    loop = asyncio.get_event_loop()
    # 运行主程序
    loop.run_until_complete(main())