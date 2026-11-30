"""只读取SO101当前位置和双相机画面；任何电机写操作都会被拒绝。"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so101_follower.so101_follower import SO101Follower

JOINTS=('shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos',
        'wrist_flex.pos','wrist_roll.pos','gripper.pos')


def reject_motor_write(*args, **kwargs):
    """拒绝所有传入参数对应的电机写请求，确保采样过程只读。"""
    raise RuntimeError('只读检查禁止写电机、配置或切换力矩')


def main():
    """读取参数指定的串口和相机，另存RGB原图、关节状态及校准快照。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default='COM21')
    parser.add_argument('--handeye',type=int,default=2)
    parser.add_argument('--fixed',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    robot=SO101Follower(SO101FollowerConfig(port=args.port,id='my_follow',use_degrees=False,
        disable_torque_on_disconnect=False,cameras={
        'handeye':OpenCVCameraConfig(index_or_path=args.handeye,width=640,height=480,fps=30),
        'fixed':OpenCVCameraConfig(index_or_path=args.fixed,width=640,height=360,fps=30)}))
    for method in ['write','sync_write','enable_torque','disable_torque','configure_motors','write_calibration']:
        if hasattr(robot.bus,method):
            setattr(robot.bus,method,reject_motor_write)
    try:
        robot.bus.connect()
        if not robot.calibration or not robot.is_calibrated:
            raise RuntimeError('电机校准与my_follow不匹配，不自动重新标定')
        for camera in robot.cameras.values():
            camera.connect()
        observation=robot.get_observation()
        state=np.array([observation[key] for key in JOINTS],dtype=np.float32)
        assert np.isfinite(state).all()
        for camera,shape in [('handeye',(480,640,3)),('fixed',(360,640,3))]:
            image=observation[camera]
            if image.dtype!=np.uint8 or image.shape!=shape or image.std()<5:
                raise ValueError(f'{camera}画面异常：{image.shape} {image.dtype}')
            encoded_ok,encoded=cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            assert encoded_ok
            encoded.tofile(str(args.output/f'{camera}.png'))
        np.savez_compressed(args.output/'observation.npz',state=state,
                            handeye=observation['handeye'],fixed=observation['fixed'])
        metadata={'captured_utc':datetime.now(timezone.utc).isoformat(),'joint_names':JOINTS,
                  'state':state.tolist(),'task':'Pick up the white box in front of you and place it to its left.',
                  'motor_write_allowed':False,'use_degrees':False,'port':args.port,
                  'cameras':{'handeye':args.handeye,'fixed':args.fixed},
                  'calibration':{k:vars(v) for k,v in robot.calibration.items()}}
        (args.output/'observation.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        print('READONLY_CAPTURE_OK',json.dumps(metadata),flush=True)
    finally:
        for camera in robot.cameras.values():
            if camera.is_connected:
                camera.disconnect()
        if robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=False)


if __name__=='__main__':
    main()
