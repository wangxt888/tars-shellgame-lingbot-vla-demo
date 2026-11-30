"""按需解码录像并做SAM输入归一化，限制高分辨率帧缓存。"""
from collections import OrderedDict
import cv2
import numpy as np
from PIL import Image
import torch


class LazyVideoFrames:
    """为录像片段提供帧索引；参数指定源视频、模型尺寸和缓存容量。"""

    def __init__(self,path,image_size,start=0,count=None,cache_size=2):
        """打开录像，计算片段长度，分配固定容量的最近使用缓存。"""
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f'Cannot read video: {path}')
        total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        if start < 0 or start >= total or cache_size < 1:
            self.capture.release()
            raise ValueError('Invalid start or cache size.')
        self.start, self.image_size, self.cache_size = start,image_size,cache_size
        self.count = min(total-start,count if count is not None else total-start)
        self.cache = OrderedDict()
        self.mean = torch.tensor([.485,.456,.406])[:,None,None]
        self.std = torch.tensor([.229,.224,.225])[:,None,None]

    def __len__(self):
        """返回片段可读取的帧数。"""
        return self.count

    def raw(self,index):
        """读取指定片段索引的原始BGR帧，返回图像数组。"""
        if index < 0 or index >= self.count:
            raise IndexError(index)
        absolute = self.start+index
        if int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != absolute:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES,absolute)
        ok,frame = self.capture.read()
        if not ok:
            raise RuntimeError(f'Cannot decode frame {absolute}')
        return frame

    def __getitem__(self,index):
        """返回RGB、CHW、float32归一化张量，最多缓存指定数量的帧。"""
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        frame = self.raw(index)
        rgb = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        array = np.asarray(rgb.resize((self.image_size,self.image_size))).astype(np.float32)/255
        tensor = (torch.from_numpy(array).permute(2,0,1)-self.mean)/self.std
        self.cache[index] = tensor
        while len(self.cache)>self.cache_size:
            self.cache.popitem(last=False)
        return tensor

    def close(self):
        """释放视频句柄和缓存。"""
        self.capture.release()
        self.cache.clear()
