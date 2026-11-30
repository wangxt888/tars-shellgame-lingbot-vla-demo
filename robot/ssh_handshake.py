"""等待SSH前端接受连接，保持已接受socket的协议数据未被消费。"""
import socket
import time


def open_ssh_socket(host,port,attempts=6,delay=10):
    """对认证前限流间隔重试，返回保留SSH banner的socket，最后失败则抛错。"""
    reason='无响应'
    for attempt in range(attempts):
        conn=None
        try:
            conn=socket.create_connection((host,port),timeout=10)
            conn.settimeout(5)
            banner=conn.recv(100,socket.MSG_PEEK)
            if banner.startswith(b'SSH-'):
                return conn
            reason=banner.decode('ascii',errors='replace').strip() or '远端关闭连接'
        except OSError as exc:
            reason=str(exc)
        if conn is not None:
            conn.close()
        print(f'SSH认证前未接受连接：{reason}，尝试{attempt+1}/{attempts}',flush=True)
        if attempt+1<attempts:
            time.sleep(delay)
    raise ConnectionError('SSH前端持续拒绝连接：'+reason)
