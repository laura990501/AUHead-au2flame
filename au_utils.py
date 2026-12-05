import os

import math
import numpy as np
from functools import reduce

import torch
from flame_utils import FlamePointswRandomExpv2 as FlamePointswRandomExp
from camera_utils import Camera, CameraTrajectory
from typing_utils import *

ARKit_DIM = 51
AUs = {
    'mouth_open': [24],
    'eyes_close': [8, 9],
    # 'mouth_open_eyes_close': [8, 9, 24],
    # 'left_eye_close': [9],
    # 'right_eye_close': [8],
    # 'left_eye_close_mouth_open': [9, 24],
    # 'right_eye_close_mouth_open': [8, 24],
}


class ArKit2FLAME:
    def __init__(self, trans_matrix_path="mat_final.npy", arkit_dim=51, dtype=torch.float, device=torch.device('cuda')):
        self.trans_matrix_path = trans_matrix_path
        self.trans_matrix = np.load(trans_matrix_path)  # [51, 103]
        self.arkit_dim = arkit_dim
        self.dtype = dtype
        self.device = device

    def int_min_max(self, index):
        if isinstance(index, int):
            index = [index]
        reg_index = []
        for i in index:
            i = int(i)
            i = min(i, self.arkit_dim - 1)
            i = max(i, 0)
            reg_index.append(i)
        return reg_index

    def __call__(self, index, weight=1.3):
        # Arkit to Facial Action Coding System (FACS)
        # ref: https://melindaozel.com/arkit-to-facs-cheat-sheet/
        index = self.int_min_max(index)
        arkit_weight = np.zeros((1, self.arkit_dim))
        arkit_weight[0, index] = weight
        flame_weight = np.dot(arkit_weight, self.trans_matrix)
        flame_weight = torch.from_numpy(flame_weight).to(dtype=self.dtype, device=self.device)
        flame_exp, flame_jaw = flame_weight[:, :100], flame_weight[:, 100:]
        return flame_exp, flame_jaw


class ActionUnit:
    def __init__(
            self,
            jaw_pose,
            expression,
            skel: FlamePointswRandomExp,
            camera_trajectory: List[Camera],
            vid_diffusion: str,
    ):
        '''
        ActionUnit aims to generate a series of portraits in same expression but with different views.
        Action Unit contains a jaw_pose, expression and camera_trajectory.
        Depending on the stage, ActionUnit returns the depth condition.
        '''
        self.skel = skel
        self.camera_trajectory = camera_trajectory
        self.batch_size = len(camera_trajectory)
        self.jaw_pose = jaw_pose.repeat(self.batch_size, 1)
        self.expression = expression.repeat(self.batch_size, 1)

        # stage
        self.stage = 0

        # FLAME Mediapipe Map
        flame_ldms, flame_depths = [], []
        flame_cameras = []
        for camera in self.camera_trajectory:
            rand_cameras = {
                'dist': camera.camera_distances,
                'elev': camera.elevation_deg,
                'azim': camera.azimuth_deg,
                'at': camera.center,
                'up': camera.up,
                'fov': camera.fovy_deg,
            }
            flame_ldm, flame_camera = self.skel.get_cond_rand(
                rand_cameras,
                leye_pose=None, reye_pose=None,
                jaw_pose=jaw_pose[0: 1], neck_pose=None,
                expression=expression[0: 1],
                lmk=True, mediapipe=True, mesh_vis=False,
                vid_diffusion=vid_diffusion,
            )
            flame_depth, flame_camera = self.skel.get_cond_rand(
                rand_cameras,
                leye_pose=None, reye_pose=None,
                jaw_pose=jaw_pose[0: 1], neck_pose=None,
                expression=expression[0: 1],
                lmk=False, mesh_vis=True,
            )
            flame_ldms.append(flame_ldm)
            flame_depths.append(flame_depth)
            flame_cameras.append(flame_camera)
        self.flame_ldms = torch.stack(flame_ldms, dim=0)
        self.flame_depths = torch.stack(flame_depths, dim=0)
        self.flame_cameras = flame_cameras

    def update_stage(self):
        stage = self.stage + 1
        stage = max(stage, 0)
        stage = min(stage, self.batch_size)
        self.stage = stage

    def norm_stage(self, stage):
        stage = max(stage, 0)
        stage = min(stage, self.batch_size)
        return stage

    def get_expression(self) -> Dict[str, Any]:
        return {
            "expression": self.expression,
            "jaw_pose": self.jaw_pose,
            "leye_pose": None,
            "reye_pose": None,
            "neck_pose": None,
        }

    def get_cameras(self, stage) -> Camera:
        index = list(range(stage)) + [stage - 1] * (self.batch_size - stage)
        cameras = [self.camera_trajectory[i] for i in index]
        cameras_stack = reduce(lambda x, y: x + y, cameras)
        return cameras_stack

    def get_ldms(self, stage) -> Float[Tensor, "B H W 3"]:
        flame_ldms = []
        index = list(range(stage)) + [stage - 1] * (self.batch_size - stage)
        for i in index:
            flame_ldms.append(self.flame_ldms[i])
        flame_ldms = torch.stack(flame_ldms, dim=0).squeeze(1)
        return flame_ldms

    def get_flame_cameras(self, stage):
        flame_cameras = []
        index = list(range(stage)) + [stage - 1] * (self.batch_size - stage)
        for i in index:
            flame_cameras.append(self.flame_cameras[i])
        return flame_cameras

    def get_depths(self, stage) -> Float[Tensor, "B H W 3"]:
        flame_depths = []
        index = list(range(stage)) + [stage - 1] * (self.batch_size - stage)
        for i in index:
            flame_depths.append(self.flame_depths[i])
        flame_depths = torch.stack(flame_depths, dim=0).squeeze(1)
        return flame_depths

    def __call__(self, stage=None):
        stage = self.stage if stage is None else stage
        stage = self.norm_stage(stage)
        cameras = self.get_cameras(stage)
        ldms = self.get_ldms(stage)
        depths = self.get_depths(stage)
        expression = self.get_expression()
        flame_cameras = self.get_flame_cameras(stage)

        data = expression
        data = cameras.update(data)
        data.update(
            {
                "flame_conds": ldms,
                "flame_depths": depths,
                "flame_cameras": flame_cameras,
                "ref": False,
            }
        )
        return data

# if __name__ == '__main__':
#     person_path = "/mnt/zzl/data/head-style"
#     person_id = "00555"
#     person = Person(
#         person_dir=os.path.join(person_path, person_id),
#         person_id=person_id,
#         height=1024,
#         width=1024,
#     )
#     flame_path = "/mnt/zzl/model_weights/flame/"
#     gender = "generic"
#     skel = FlamePointswRandomExp(
#         flame_path,
#         gender=gender,
#         device='cuda',
#         flame_scale=person.verts_scale,
#     )
#     skel.set_reference_shape(
#         ref_betas=person.betas, ref_expression=person.expression,
#         ref_global_orient=person.global_orient,
#         ref_jaw_pose=person.jaw_pose,
#     )
#
#     fov = person.fov
#     EMOCA_fov_deg = fov * 180 / math.pi
#     ref_camera = Camera(
#         fovy_deg=EMOCA_fov_deg,
#         elevation_deg=0,
#         azimuth_deg=90,
#         camera_distances=8.5,
#     )
#     camera_trajectory = CameraTrajectory(EMOCA_fov_deg=EMOCA_fov_deg)
#     trans_matrix_path = "/mnt/zzl/model_weights/flame/mat_final.npy"
#     arkit2flame = ArKit2FLAME(
#         trans_matrix_path,
#         dtype=torch.float,
#         device=torch.device('cuda'),
#     )
#
#     au_list = []
#     for i, (name, index) in enumerate(AUs.items()):
#         expression, jaw_pose = arkit2flame[index]
#         cameras = camera_trajectory.get_trajectory(ref_camera)
#         au_list.append(ActionUnit(jaw_pose, expression, skel, cameras))
#
#     results = au_list[0](stage=5)
