"""按顺序消费完整动作块，不加入目标裁剪、位移限制或反馈差限制。"""
import time


def execute_chunk(actions,send,deadline,clock=time.monotonic,sleep=time.sleep,stop=lambda:None):
    """以30Hz逐行调用send(索引,原目标)，截止时停止并返回发送数。"""
    count=0
    for index,target in enumerate(actions):
        stop()
        tick=clock()
        if tick>=deadline:
            break
        send(index,target)
        count+=1
        sleep(max(0.,min(1/30-(clock()-tick),deadline-clock())))
    return count
