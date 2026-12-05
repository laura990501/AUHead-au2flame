import sys

sys.path.append(".")

import numpy as np
from tqdm import tqdm
import imageio.v2 as imageio

import torch

from au_utils import ArKit2FLAME
from flame_utils import FlamePointswRandomExpv2 as FlamePointswRandomExp
from camera_utils import Camera
from torchvision.utils import save_image

trans_matrix_path = "mat_final.npy"
flame_path = "./flame_model/assets"

skel = FlamePointswRandomExp(
    flame_path,
    gender="generic",
    device="cuda"
)
arkit2flame = ArKit2FLAME(
    dtype=torch.float,
    device=torch.device('cuda'),
)

camera = Camera(
    fovy_deg=70,
    elevation_deg=0,
    azimuth_deg=90,
    camera_distances=1.5,
)

AUs = {
    'mouth_open': [24],
    'eyes_close': [8, 9],
    # 'mouth_open_eyes_close': [8, 9, 24],
    # 'left_eye_close': [9],
    # 'right_eye_close': [8],
    # 'left_eye_close_mouth_open': [9, 24],
    # 'right_eye_close_mouth_open': [8, 24],
}

au1 = AUs['mouth_open']
au2 = AUs['eyes_close']
au = au1 + au2
cameras = {
    'dist': camera.camera_distances,
    'elev': camera.elevation_deg,
    'azim': camera.azimuth_deg,
    'at': camera.center,
    'up': camera.up,
    'fov': camera.fovy_deg,
}

frames = []
for s in tqdm(np.linspace(0, 1, 20)):
    expression, jaw_pose = arkit2flame(au, s)
    result = skel.get_cond_rand(
        cameras,
        leye_pose=None, reye_pose=None,
        jaw_pose=jaw_pose, neck_pose=None,
        expression=expression,
        lmk=True, mediapipe=True, mesh_vis=True,
    )
    lmk = result['lmk'][0].cpu()
    mesh = result['mesh'][0].cpu()
    temp = torch.concat([lmk, mesh], dim=1)
    frame = (temp * 255).byte().numpy()
    frames.append(frame)
import pdb; pdb.set_trace()
imageio.mimsave('output.gif', frames, fps=5)

print("hi")
