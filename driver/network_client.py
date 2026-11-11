import asyncio
import websockets
import json

class NetworkClient:
    def __init__(self, uri, on_message_callback):
        self.uri = uri
        self.websocket = None
        self.on_message_callback = on_message_callback
        self.is_running = True

    async def connect(self):
        while self.is_running:
            try:
                self.websocket = await websockets.connect(self.uri)
                print(f"[网络模块] 成功连接到: {self.uri}")
                await self.listen()
            except Exception as e:
                print(f"[网络模块] 连接断开: {e}，3秒后重连...")
                await asyncio.sleep(3)

    async def listen(self):
        try:
            while self.is_running:
                message = await self.websocket.recv()
                data = json.loads(message)
                self.on_message_callback(data)
        except websockets.ConnectionClosed:
            pass

    async def send_message(self, data_dict):
        if self.websocket and self.websocket.open:
            await self.websocket.send(json.dumps(data_dict))
        else:
            print("[网络模块] 发送失败，未连接")