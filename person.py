import os
from kiui.utils import read_pickle, read_image
import torch
import torch.nn.functional as F

from gaussiansplatting.utils.graphics_utils import focal2fov
from threestudio.utils.typing import *


class Person:
    # preprocessed by light-track
    def __init__(self, person_dir, person_id, device=torch.device('cuda'), height=1024, width=1024):
        # os.path.join(data_dir, person_id)
        self.data_dir = person_dir
        self.device = device
        self.height = height
        self.width = width
        key = f'{person_id}_wo_bg.png'

        print(f"Initialization with Person {person_id}")

        # image
        self.image = self.load_image(os.path.join(self.data_dir, key), height, width)

        # expression, pose, shape, transform_matrix
        pickle_data = read_pickle(os.path.join(self.data_dir, 'lightning.pkl'))[key]
        self.expression = torch.from_numpy(pickle_data['emoca_expression']).unsqueeze(0).to(self.device)
        self.betas = torch.from_numpy(pickle_data['mica_shape']).unsqueeze(0).to(self.device)

        pose = torch.from_numpy(pickle_data['emoca_pose'])
        self.global_orient = pose[:3].unsqueeze(0).to(self.device)
        self.jaw_pose = pose[3:].unsqueeze(0).to(self.device)
        self.transform_matrix = self.load_transform_matrix(pickle_data['transform_matrix'])

        # define focal length and verts_scale
        self.fov = focal2fov(torch.tensor([12.0]), 2)
        self.principal_point = torch.tensor([0., 0.])
        self.verts_scale = 5.0
        self.n_shape = 100
        self.n_exp = 50

    def load_image(self, image_path, height, width):
        image = read_image(image_path, 'tensor')
        image = image.permute(2, 0, 1)
        image = F.interpolate(image.unsqueeze(0), (height, width), mode="bilinear", align_corners=False, )
        return image

    def load_transform_matrix(self, c2w3x4):
        c2w3x4 = torch.from_numpy(c2w3x4).unsqueeze(0)
        c2w: Float[Tensor, "B 4 4"] = torch.cat(
            [c2w3x4, torch.zeros_like(c2w3x4[:, :1])], dim=1
        )
        c2w[:, 3, 3] = 1.0
        return c2w
