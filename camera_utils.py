import math
from copy import deepcopy

import torch
import torch.nn.functional as F

from typing_utils import *


class Camera:
    def __init__(
        self,
        fovy_deg=60,
        elevation_deg=0,
        azimuth_deg=90,
        camera_distances=8.5,
    ):
        '''
        Camera contains the fovy degree, elevation degree, azimuth degree, camera distances,
        up, center, and c2w matrix.
        '''
        self.fovy_deg = fovy_deg
        self.elevation_deg = elevation_deg
        self.azimuth_deg = azimuth_deg
        self.camera_distances = camera_distances

        batch_size = 1
        elevation_deg: Float[Tensor, "B"] = torch.full((batch_size,), elevation_deg)
        elevation = elevation_deg * math.pi / 180

        azimuth_deg: Float[Tensor, "B"] = torch.full((batch_size,), azimuth_deg)
        azimuth = azimuth_deg * math.pi / 180

        # sample distances from a uniform distribution bounded by distance_range
        camera_distances: Float[Tensor, "B"] = torch.full((batch_size,), camera_distances)

        # convert spherical coordinates to cartesian coordinates
        # right hand coordinate system, x back, y right, z up
        # elevation in (-90, 90), azimuth from +x to +y in (-180, 180)
        camera_positions: Float[Tensor, "B 3"] = torch.stack(
            [
                camera_distances * torch.cos(elevation) * torch.cos(azimuth),
                camera_distances * torch.cos(elevation) * torch.sin(azimuth),
                camera_distances * torch.sin(elevation),
            ],
            dim=-1,
        )

        # default scene center at origin
        # center: Float[Tensor, "B 3"] = torch.zeros_like(camera_positions)
        # Magic Number: Deter the head offset
        center: Float[Tensor, "B 3"] = torch.as_tensor([0, 0, 0.15], dtype=torch.float32)[None, :].repeat(batch_size, 1)

        # default camera up direction as +z
        up: Float[Tensor, "B 3"] = torch.as_tensor([0, 0, 1], dtype=torch.float32)[None, :].repeat(batch_size, 1)

        # (fovy: self.person.fov)

        fovy_deg = torch.full((batch_size,), fovy_deg)
        # fovy_deg: Float[Tensor, "B"] = torch.full((self.batch_size,), self.cfg.eval_fovy_deg)
        fovy = fovy_deg * math.pi / 180

        lookat: Float[Tensor, "B 3"] = F.normalize(center - camera_positions, dim=-1)
        right: Float[Tensor, "B 3"] = F.normalize(torch.cross(lookat, up), dim=-1)
        up = F.normalize(torch.cross(right, lookat), dim=-1)
        c2w3x4: Float[Tensor, "B 3 4"] = torch.cat(
            [torch.stack([right, up, -lookat], dim=-1), camera_positions[:, :, None]],
            dim=-1,
        )
        c2w: Float[Tensor, "B 4 4"] = torch.cat(
            [c2w3x4, torch.zeros_like(c2w3x4[:, :1])], dim=1
        )
        c2w[:, 3, 3] = 1.0

        up: Float[Tensor, "B 3"] = torch.as_tensor([0, 0, 1], dtype=torch.float32)[None, :].repeat(batch_size, 1)

        K = torch.tensor(
            [
                [12 * 256, 0, 0],
                [0, 12 * 256, 0],
                [0, 0, 1],
            ],
            dtype=torch.float32,
        )[None, :]

        self.elevation_deg = elevation_deg
        self.azimuth_deg = azimuth_deg
        self.camera_distances = camera_distances
        self.fovy_deg = fovy_deg
        self.fovy = fovy
        self.up = up
        self.center = center
        self.c2w = c2w
        self.K = K

    def __len__(self):
        return self.elevation_deg.shape[0]

    def update(self, dict: Dict[str, Any]) -> Dict[str, Any]:
        dict.update(
            {
                "elevation": self.elevation_deg,
                "azimuth": self.azimuth_deg,
                "camera_distances": self.camera_distances,
                "fovy": self.fovy,
                "c2w": self.c2w,
                "K": self.K,
            }
        )
        return dict

    def __add__(self, camera):
        new_camera = deepcopy(self)
        if isinstance(camera, int):
            return new_camera
        elif isinstance(camera, Camera):
            new_camera.elevation_deg = torch.vstack([self.elevation_deg, camera.elevation_deg])
            new_camera.azimuth_deg = torch.vstack([self.azimuth_deg, camera.azimuth_deg])
            new_camera.fovy_deg = torch.vstack([self.fovy_deg, camera.fovy_deg])
            new_camera.fovy = torch.vstack([self.fovy, camera.fovy])
            new_camera.camera_distances = torch.vstack([self.camera_distances, camera.camera_distances])
            new_camera.c2w = torch.vstack([self.c2w, camera.c2w])
            new_camera.up = torch.vstack([self.up, camera.up])
            new_camera.center = torch.vstack([self.center, camera.center])
            new_camera.K = torch.vstack([self.K, camera.K])
            return new_camera
        else:
            raise TypeError


class CameraTrajectory:
    def __init__(
        self,
        EMOCA_fov_deg,
        camera_distance_range=(8.5, 11),
        elevation_range=(-10, 10),
        azimuth_range=(20, 160),
        fovy_range=(40, 70),
        height=512,
        width=512,
        batch_size=8,
    ):
        '''
        Define the target camera by a series of camera parameters range.
        Given the reference camera, it returns a camera trajectory with length of batch_size.
        '''
        self.EMOCA_fov_deg = EMOCA_fov_deg
        self.camera_distance_range = camera_distance_range
        self.elevation_range = elevation_range
        self.azimuth_range = azimuth_range
        self.fovy_range = fovy_range
        self.width = width
        self.height = height
        self.batch_size = batch_size

    def get_trajectory(self, ref_camera) -> List[Camera]:
        side_camera = self.collate_rand_camera()
        trajectory = self.generate_smooth_trajectory(ref_camera, side_camera, self.batch_size)
        return trajectory

    def generate_smooth_trajectory(
        self,
        start_camera: Camera,
        end_camera: Camera,
        num_steps: int,
    ) -> List[Camera]:
        azimuths = torch.linspace(start_camera.azimuth_deg.item(), end_camera.azimuth_deg.item(), num_steps)
        elevations = torch.linspace(start_camera.elevation_deg.item(), end_camera.elevation_deg.item(), num_steps)
        distances = torch.linspace(start_camera.camera_distances.item(), end_camera.camera_distances.item(), num_steps)

        trajectory = [
            Camera(
                fovy_deg=self.EMOCA_fov_deg,
                elevation_deg=e,
                azimuth_deg=a,
                camera_distances=d
            )
            for a, e, d in zip(azimuths, elevations, distances)
        ]
        return trajectory

    def collate_rand_camera(self, use_EMOCA_fov_deg=True) -> Camera:
        # sample elevation angles
        elevation_deg: Float[Tensor, "B"]
        elevation: Float[Tensor, "B"]

        # sample elevation angles uniformly with a probability 0.5 (biased towards poles)
        elevation_deg = (
            torch.rand(1)
            * (self.elevation_range[1] - self.elevation_range[0])
            + self.elevation_range[0]
        )

        # sample azimuth angles from a uniform distribution bounded by azimuth_range
        azimuth_deg: Float[Tensor, "B"]
        # simple random sampling
        azimuth_deg = (
            torch.rand(1)
            * (self.azimuth_range[1] - self.azimuth_range[0])
            + self.azimuth_range[0]
        )

        # sample distances from a uniform distribution bounded by distance_range
        camera_distances: Float[Tensor, "B"] = (
            torch.rand(1)
            * (self.camera_distance_range[1] - self.camera_distance_range[0])
            + self.camera_distance_range[0]
        )

        # sample fovs from a uniform distribution bounded by fov_range
        if use_EMOCA_fov_deg:
            fovy_deg = torch.tensor(self.EMOCA_fov_deg)
        else:
            fovy_deg: Float[Tensor, "B"] = (
                torch.rand(1) * (self.fovy_range[1] - self.fovy_range[0])
                + self.fovy_range[0]
            )

        # fovy = fovy_deg * math.pi / 180
        camera = Camera(
            fovy_deg=fovy_deg.item(),
            elevation_deg=elevation_deg.item(),
            azimuth_deg=azimuth_deg.item(),
            camera_distances=camera_distances.item(),
        )
        return camera


class FixCameraTrajectory(CameraTrajectory):
    def __init__(
        self,
        EMOCA_fov_deg,
        camera_distance_range=(8, 9),
        elevation_range=(-10, 10),
        azimuth_range=(60, 120),
        fovy_range=(50, 60),
        height=512,
        width=512,
        batch_size=8,
    ):
        super().__init__(
            EMOCA_fov_deg,
            camera_distance_range,
            elevation_range,
            azimuth_range,
            fovy_range,
            height,
            width,
            batch_size
        )

    def get_trajectory(self, ref_camera) -> List[Camera]:
        if ref_camera is None:
            ref_camera = self.collate_rand_camera()
        trajectory = [ref_camera for _ in range(self.batch_size)]
        return trajectory
