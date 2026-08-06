import os
import sys
import cv2
import torch
import imageio
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from argparse import ArgumentParser
import json
import re
import subprocess
from PIL import Image
import copy
from torch.utils.checkpoint import checkpoint

from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args

import grbf_kan


# ==========================================
# Video Trajectory Generation Utils
# ==========================================
def normalize(x):
    return x / np.linalg.norm(x)


def viewmatrix(z, up, pos):
    vec2 = normalize(z)
    vec1_avg = up
    vec0 = normalize(np.cross(vec1_avg, vec2))
    vec1 = normalize(np.cross(vec2, vec0))
    m = np.stack([vec0, vec1, vec2, pos], 1)
    return m


def poses_avg(poses):
    hwf = poses[0, :3, -1:]
    center = poses[:, :3, 3].mean(0)
    vec2 = normalize(poses[:, :3, 2].sum(0))
    up = poses[:, :3, 1].sum(0)
    c2w = np.concatenate([viewmatrix(vec2, up, center), hwf], 1)
    return c2w


def focus_point_fn(poses):
    directions, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
    m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
    mt_m = np.transpose(m, [0, 2, 1]) @ m
    focus_pt = np.linalg.inv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]
    return focus_pt


def pad_poses(p):
    bottom = np.broadcast_to([0, 0, 0, 1.], p[..., :1, :4].shape)
    return np.concatenate([p[..., :3, :4], bottom], axis=-2)


def unpad_poses(p):
    return p[..., :3, :4]


def transform_poses_pca(poses):
    t = poses[:, :3, 3]
    t_mean = t.mean(axis=0)
    t = t - t_mean
    eigval, eigvec = np.linalg.eig(t.T @ t)
    inds = np.argsort(eigval)[::-1]
    eigvec = eigvec[:, inds]
    rot = eigvec.T
    if np.linalg.det(rot) < 0:
        rot = np.diag(np.array([1, 1, -1])) @ rot
    transform = np.concatenate([rot, rot @ -t_mean[:, None]], -1)
    poses_recentered = unpad_poses(transform @ pad_poses(poses))
    transform = np.concatenate([transform, np.eye(4)[3:]], axis=0)
    if poses_recentered.mean(axis=0)[2, 1] < 0:
        poses_recentered = np.diag(np.array([1, -1, -1])) @ poses_recentered
        transform = np.diag(np.array([1, -1, -1, 1])) @ transform
    scale_factor = 1. / np.max(np.abs(poses_recentered[:, :3, 3]))
    poses_recentered[:, :3, 3] *= scale_factor
    transform = np.diag(np.array([scale_factor] * 3 + [1])) @ transform
    return poses_recentered, transform


def integrate_weights_np(w):
    cw = np.minimum(1, np.cumsum(w[..., :-1], axis=-1))
    shape = cw.shape[:-1] + (1,)
    cw0 = np.concatenate([np.zeros(shape), cw, np.ones(shape)], axis=-1)
    return cw0


def invert_cdf_np(u, t, w_logits):
    w = np.exp(w_logits) / np.exp(w_logits).sum(axis=-1, keepdims=True)
    cw = integrate_weights_np(w)
    interp_fn = np.interp
    t_new = interp_fn(u, cw, t)
    return t_new


def sample_np(rand, t, w_logits, num_samples):
    eps = np.finfo(np.float32).eps
    if not rand:
        u = np.linspace(0, 1. - eps, num_samples)
        u = np.broadcast_to(u, t.shape[:-1] + (num_samples,))
    else:
        u_max = eps + (1 - eps) / num_samples
        max_jitter = (1 - u_max) / (num_samples - 1) - eps
        u = np.linspace(0, 1 - u_max, num_samples) + np.random.rand(*t.shape[:-1], num_samples) * max_jitter
    return invert_cdf_np(u, t, w_logits)


def generate_ellipse_path(poses, n_frames=120, const_speed=True, z_variation=0., z_phase=0.):
    poses, transform = transform_poses_pca(poses)
    center = focus_point_fn(poses)
    offset = np.array([center[0], center[1], center[2] * 0])
    sc = np.percentile(np.abs(poses[:, :3, 3] - offset), 90, axis=0)
    low = -sc + offset
    high = sc + offset
    z_low = np.percentile((poses[:, :3, 3]), 10, axis=0)
    z_high = np.percentile((poses[:, :3, 3]), 90, axis=0)

    def get_positions(theta):
        return np.stack([
            (low[0] + (high - low)[0] * (np.cos(theta) * .5 + .5)),
            (low[1] + (high - low)[1] * (np.sin(theta) * .5 + .5)),
            z_variation * (z_low[2] + (z_high - z_low)[2] * (np.cos(theta + 2 * np.pi * z_phase) * .5 + .5)),
        ], -1)

    theta = np.linspace(0, 2. * np.pi, n_frames + 1, endpoint=True)
    positions = get_positions(theta)

    if const_speed:
        lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
        theta = sample_np(None, theta, np.log(lengths), n_frames + 1)
        positions = get_positions(theta)

    positions = positions[:-1]
    avg_up = poses[:, :3, 1].mean(0)
    avg_up = avg_up / np.linalg.norm(avg_up)
    ind_up = np.argmax(np.abs(avg_up))
    up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])

    render_poses = []
    for p in positions:
        render_pose = np.eye(4)
        render_pose[:3] = viewmatrix(p - center, up, p)
        render_pose = np.linalg.inv(transform) @ render_pose
        render_pose[:3, 1:3] *= -1
        render_poses.append(np.linalg.inv(render_pose))
    return render_poses


def render_path_spiral(poses, N=120, rots=2, zrate=0.5):
    c2w = poses_avg(poses)
    up = normalize(poses[:, :3, 1].sum(0))
    rads = np.percentile(np.abs(poses[:, :3, 3]), 90, 0)
    rads = np.array(list(rads) + [1.0])

    focus_pt = focus_point_fn(poses)
    focal_dist = np.linalg.norm(c2w[:3, 3] - focus_pt)
    if focal_dist < 0.1: focal_dist = 1.5

    render_poses = []
    for theta in np.linspace(0.0, 2.0 * np.pi * rots, N + 1)[:-1]:
        c = np.dot(c2w[:3, :4], np.array([np.cos(theta), -np.sin(theta), -np.sin(theta * zrate), 1.0]) * rads)
        z = normalize(c - np.dot(c2w[:3, :4], np.array([0, 0, -focal_dist, 1.0])))
        render_pose = np.eye(4)
        render_pose[:3] = viewmatrix(z, up, c)
        render_pose[:3, 1:3] *= -1
        render_poses.append(np.linalg.inv(render_pose))
    return render_poses


def positional_encoding(pts, freqs):
    res = []
    for i in range(freqs):
        res.append(torch.sin((2.0 ** i) * pts))
        res.append(torch.cos((2.0 ** i) * pts))
    return torch.cat(res, dim=-1)


def apply_pe(pts, freqs):
    if freqs > 0:
        return torch.cat([pts, positional_encoding(pts, freqs)], dim=-1)
    return pts


# ==========================================
# 1. KaRF KAN Neural Network adapted for 3DGS
# ==========================================
class semanKarf(nn.Module):
    def __init__(self, args, geo_feat_dim, pos_pe):
        super().__init__()
        self.input_ch = geo_feat_dim + (3 + pos_pe * 6)
        self.skips = [2]
        self.gate = [10]
        self.halve = [10]
        self.netwidth = args.netwidth

        self.layers = grbf_kan.GRBF_KAN([self.input_ch, args.netwidth, args.netwidth, args.num_seman_class]).layers
        self.gate_layer_2 = grbf_kan.GRBF_KAN([args.netwidth, args.netwidth]).layers
        self.gate_layer_1 = nn.Linear(self.input_ch, args.netwidth)
        self.weight = nn.Parameter(torch.randn(1))
        self.gate_g = nn.Parameter(torch.rand(args.netwidth))
        self.drp = nn.Dropout(0.1)
        self.sig = nn.Sigmoid()

    def forward(self, x, dens):
        h = torch.cat([dens, x], dim=-1)
        g = self.gate_layer_1(h)
        q = g
        g = self.gate_layer_2[0](g)
        reweights = self.sig(self.weight)

        for i in range(len(self.layers) - 1):
            if i in self.skips:
                h = torch.cat([h, x], dim=-1)
            if i in self.gate:
                h = h * g
            if i in self.halve:
                h1, h2 = torch.split(h, self.netwidth // 2, dim=1)
                h = reweights * h1 + (1 - reweights) * h2
            h = self.layers[i](h)

        h = self.drp(h)
        h = reweights * q + h * nn.SiLU()(self.gate_g * g)
        if len(self.layers) - 1 in self.skips:
            h = torch.cat([h, x], dim=-1)

        h = self.layers[-1](h)
        return h


class PaletteKarf(nn.Module):
    def __init__(self, args, geo_feat_dim, pos_pe, view_pe, init_color=None):
        super().__init__()
        self.input_ch = geo_feat_dim + (3 + pos_pe * 6) + (3 + view_pe * 6)
        self.skips = [2]
        self.gate = [10]
        self.halve = [10]
        self.netwidth = args.netwidth
        self.interval = args.interval
        self.layers = grbf_kan.GRBF_KAN([self.input_ch, args.netwidth, args.netwidth, args.interval]).layers
        self.gate_layer_2 = grbf_kan.GRBF_KAN([args.netwidth, args.netwidth]).layers

        self.gate_layer_1 = nn.Linear(self.input_ch, args.netwidth)
        self.weight = nn.Parameter(torch.randn(1))
        self.gate_g = nn.Parameter(torch.rand(args.netwidth))

        if init_color is not None:
            self.color = nn.Parameter(init_color.clone())
        else:
            self.color = nn.Parameter(torch.rand(args.interval, 3))

        self.drp = nn.Dropout(0.1)
        self.sig = nn.Sigmoid()

    def forward(self, x, dens, dirs):
        h = torch.cat([dens, x, dirs], dim=-1)
        g = self.gate_layer_1(h)
        q = g
        g = self.gate_layer_2[0](g)
        reweights = self.sig(self.weight)

        for i in range(len(self.layers) - 1):
            if i in self.skips:
                h = torch.cat([h, x], dim=-1)
            if i in self.gate:
                h = h * g
            if i in self.halve:
                h1, h2 = torch.split(h, self.netwidth // 2, dim=1)
                h = reweights * h1 + (1 - reweights) * h2
            h = self.layers[i](h)

        h = reweights * q + self.drp(h) * nn.SiLU()(self.gate_g * g)
        if len(self.layers) - 1 in self.skips:
            h = torch.cat([h, x], dim=-1)

        h = self.layers[-1](h)
        weights = torch.sigmoid(h)
        rgb = torch.matmul(weights, self.color)
        return weights, rgb


# ==========================================
# 2. 3DGS N-channel rasterization renderer helper
# ==========================================
def render_n_channels(override_features, viewpoint_cam, pc, pipe, bg_color):
    C = override_features.shape[1]
    out_list = []
    for i in range(0, C, 3):
        chunk = override_features[:, i:i + 3]
        if chunk.shape[1] < 3:
            pad = torch.zeros(chunk.shape[0], 3 - chunk.shape[1], device=chunk.device)
            chunk = torch.cat([chunk, pad], dim=1)
        res = render(viewpoint_cam, pc, pipe, bg_color, override_color=chunk)["render"]
        out_list.append(res[:override_features.shape[1] - i, :, :])
    return torch.cat(out_list, dim=0)


# ==========================================
# MiniCam: Safe wrapper to prevent nn.Module deepcopy issues
# ==========================================
class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform, proj_matrix):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        self.projection_matrix = proj_matrix
        self.camera_center = world_view_transform.inverse()[3, :3]


# ==========================================
# 3. Core pipeline controller
# ==========================================
class KaRFPipeline:
    def __init__(self, args, lp):
        self.args = args
        self.base_interval = int(args.interval)
        self.device = torch.device('cuda')

        # # Dynamically create the output directory based on dataset name
        # source_path = getattr(self.args, 'source_path', 'default_scene')
        # self.dataset_name = os.path.basename(os.path.normpath(source_path))
        # self.out_base = os.path.join("pipeline_output", self.dataset_name)
        # os.makedirs(self.out_base, exist_ok=True)
        # print(f"-> All outputs will be saved to: {self.out_base}")
        #
        # print(f"Loading 3DGS Base from {args.model_path}...")
        # self.gaussians = GaussianModel(sh_degree=lp.extract(args).sh_degree)
        # self.scene = Scene(lp.extract(args), self.gaussians, load_iteration=-1, shuffle=False)
        # self.train_cameras = self.scene.getTrainCameras()
        # # self.train_cameras = sorted(self.train_cameras, key=lambda cam: cam.image_name)
        source_path = os.path.abspath(
            getattr(self.args, "source_path", "default_scene")
        )

        self.dataset_name = os.path.basename(os.path.normpath(source_path))
        self.out_base = os.path.join("pipeline_output", self.dataset_name)
        os.makedirs(self.out_base, exist_ok=True)
        print(f"-> All outputs will be saved to: {self.out_base}")

        self.is_blender = (
                os.path.isfile(os.path.join(source_path, "transforms_train.json"))
                and os.path.isfile(os.path.join(source_path, "transforms_test.json"))
        )

        if self.is_blender:
            setattr(self.args, "eval", True)
            print(
                "-> Blender dataset detected: "
                "training views will be loaded from transforms_train.json, "
                "and video views from transforms_test.json."
            )

        print(f"Loading 3DGS Base from {args.model_path}...")

        dataset_args = lp.extract(self.args)
        self.gaussians = GaussianModel(sh_degree=dataset_args.sh_degree)
        self.scene = Scene(
            dataset_args,
            self.gaussians,
            load_iteration=-1,
            shuffle=False,
        )

        self.train_cameras = list(self.scene.getTrainCameras())

        if self.is_blender:
            self.test_cameras = list(self.scene.getTestCameras())
            print(
                f"-> Loaded {len(self.train_cameras)} Blender training views "
                f"and {len(self.test_cameras)} test/video views."
            )
        else:
            self.test_cameras = []

        name_counts = {}
        for cam in self.train_cameras:
            name = cam.image_name

            count = name_counts.get(name, 0)
            cam.group_id = count
            name_counts[name] = count + 1

        def sort_key(cam):
            parts = re.split(r'(\d+)', cam.image_name)
            key = [cam.group_id]
            for p in parts:
                if p.isdigit():
                    key.append(int(p))
                else:
                    key.append(p)
            return tuple(key)

        self.train_cameras = sorted(self.train_cameras, key=sort_key)
        temp_parser = ArgumentParser()
        self.pipe = PipelineParams(temp_parser).extract(temp_parser.parse_args([]))

        # Black background is strictly required for exact mask and weight extraction
        self.bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

        op = OptimizationParams(temp_parser).extract(temp_parser.parse_args([]))
        self.gaussians.training_setup(op)

        with torch.no_grad():
            scales = self.gaussians.get_scaling.detach()
            opacities = self.gaussians.get_opacity.detach()
            colors_dc = self.gaussians.get_features[:, 0, :].detach()

            self.geo_feat = torch.cat([scales, opacities, colors_dc], dim=-1)
            self.geo_feat_dim = self.geo_feat.shape[-1]

        print(f"-> Successfully loaded 3DGS pre-trained physical prior features: Dim = {self.geo_feat_dim}")

        self.args.pos_pe = 2
        self.args.view_pe = 2

        self.seman_net = None
        self.palette_net = None

    def get_kan_inputs(self, viewpoint_cam):
        xyz = self.gaussians.get_xyz.detach()
        x_embed = apply_pe(xyz, self.args.pos_pe)

        cam_center = viewpoint_cam.camera_center
        dirs = F.normalize(cam_center.unsqueeze(0) - xyz, p=2, dim=1)
        d_embed = apply_pe(dirs, self.args.view_pe)

        return x_embed, d_embed

    # def get_video_cameras(self, n_frames=120):
    #     """Generates smoothly interpolated virtual cameras for video rendering."""
    #     views = self.train_cameras
    #     poses = []
    #
    #     for view in views:
    #         w2c = view.world_view_transform.transpose(0, 1).cpu().numpy()
    #         c2w = np.linalg.inv(w2c)
    #         c2w[:, 1:3] *= -1  # OpenGL format
    #         poses.append(c2w)
    #     poses = np.stack(poses, 0)
    #
    #     source_path = getattr(self.args, 'source_path', '').lower()
    #     if 'llff' in source_path:
    #         render_poses = render_path_spiral(poses, N=n_frames)
    #     else:
    #         render_poses = generate_ellipse_path(poses, n_frames=n_frames, const_speed=True)
    #
    #     video_cams = []
    #     base_cam = views[0]
    #
    #     for idx, pose in enumerate(render_poses):
    #         w2c = torch.tensor(pose).float().cuda()
    #         wvt = w2c.transpose(0, 1)  # 3DGS natively uses transposed w2c
    #         proj = base_cam.projection_matrix
    #         fpt = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
    #
    #         new_cam = MiniCam(
    #             width=base_cam.image_width,
    #             height=base_cam.image_height,
    #             fovy=base_cam.FoVy,
    #             fovx=base_cam.FoVx,
    #             znear=getattr(base_cam, 'znear', 0.01),
    #             zfar=getattr(base_cam, 'zfar', 100.0),
    #             world_view_transform=wvt,
    #             full_proj_transform=fpt,
    #             proj_matrix=proj
    #         )
    #         video_cams.append(new_cam)
    #
    #     return video_cams

    # ==================== STAGE 1 ====================

    def get_video_cameras(self, n_frames=120):
        """
        Returns cameras used for video rendering.

        Blender / NeRF-Synthetic:
            Directly use the test views loaded from transforms_test.json.

        LLFF:
            Generate a forward-facing spiral path from the training views.

        Mip-NeRF 360 and other 360-degree datasets:
            Generate an elliptical path from the training views.
        """

        # ============================================================
        # Blender: directly use transforms_test.json
        # ============================================================
        if self.is_blender:
            if len(self.test_cameras) == 0:
                test_json = os.path.join(
                    getattr(self.args, "source_path", ""),
                    "transforms_test.json",
                )
                raise RuntimeError(
                    "Blender dataset was detected, but no test cameras "
                    f"were loaded from {test_json}. Ensure that "
                    "transforms_test.json exists and eval mode is enabled."
                )

            print(
                f"-> Using {len(self.test_cameras)} Blender test views "
                "from transforms_test.json for video rendering."
            )

            return self.test_cameras

        # ============================================================
        # LLFF / Mip-NeRF 360: generate a virtual trajectory
        # ============================================================
        views = self.train_cameras

        if len(views) == 0:
            raise RuntimeError(
                "No training cameras are available for trajectory generation."
            )

        poses = []
        for view in views:
            w2c = (
                view.world_view_transform
                    .transpose(0, 1)
                    .detach()
                    .cpu()
                    .numpy()
            )
            c2w = np.linalg.inv(w2c)
            c2w[:, 1:3] *= -1  # Convert to OpenGL convention
            poses.append(c2w)

        poses = np.stack(poses, axis=0)

        source_path = getattr(self.args, "source_path", "").lower()

        if "llff" in source_path:
            print(
                f"-> Generating an LLFF spiral trajectory "
                f"with {n_frames} frames."
            )
            render_poses = render_path_spiral(
                poses,
                N=n_frames,
            )
        else:
            print(
                f"-> Generating a 360-degree elliptical trajectory "
                f"with {n_frames} frames."
            )
            render_poses = generate_ellipse_path(
                poses,
                n_frames=n_frames,
                const_speed=True,
            )

        video_cams = []
        base_cam = views[0]

        for pose in render_poses:
            w2c = torch.as_tensor(
                pose,
                dtype=torch.float32,
                device=self.device,
            )
            wvt = w2c.transpose(0, 1)

            proj = base_cam.projection_matrix
            fpt = (
                wvt.unsqueeze(0)
                    .bmm(proj.unsqueeze(0))
                    .squeeze(0)
            )

            new_cam = MiniCam(
                width=base_cam.image_width,
                height=base_cam.image_height,
                fovy=base_cam.FoVy,
                fovx=base_cam.FoVx,
                znear=getattr(base_cam, "znear", 0.01),
                zfar=getattr(base_cam, "zfar", 100.0),
                world_view_transform=wvt,
                full_proj_transform=fpt,
                proj_matrix=proj,
            )
            video_cams.append(new_cam)

        return video_cams

    def stage1_render_refs(self):
        print(
            f"\n>> [Stage 1] Rendering multi-view references into "
            f"{self.out_base}..."
        )
        ref_dir = os.path.join(self.out_base, "stage1_refs")
        os.makedirs(ref_dir, exist_ok=True)
        for old_name in os.listdir(ref_dir):
            if old_name.lower().endswith((".png", ".jpg", ".jpeg")):
                os.remove(os.path.join(ref_dir, old_name))

        num_available = len(self.train_cameras)
        if num_available == 0:
            raise RuntimeError("No training cameras are available for Stage 1.")

        requested_views = int(getattr(self.args, "stage1_num_views", 1))
        num_views_to_select = max(1, min(requested_views, num_available))
        source_path = getattr(self.args, "source_path", "").lower()

        if "llff" in source_path:
            # Cover the whole forward-facing trajectory instead of relying on
            # one center view or hard-coded indices.
            view_indices = np.linspace(
                0,
                num_available - 1,
                num_views_to_select,
            ).round().astype(np.int64).tolist()
            view_indices = sorted(set(int(index) for index in view_indices))
            print(
                f"-> LLFF dataset: selected {len(view_indices)} evenly "
                f"distributed views: {view_indices}"
            )
            view_indices = [0, 15, 25, 33]
        else:
            # Farthest-point sampling in camera-direction space. Multiple
            # views are critical: a one-view SAM error otherwise propagates
            # through the learned 3D semantic field to every novel view.
            centers = torch.stack(
                [cam.camera_center for cam in self.train_cameras]
            ).detach().cpu().numpy()
            scene_center = centers.mean(axis=0)
            directions = centers - scene_center
            directions /= np.linalg.norm(
                directions, axis=1, keepdims=True
            ) + 1e-8

            view_indices = [0]
            min_angles = np.full(num_available, np.inf, dtype=np.float64)
            min_angles[0] = -np.inf

            while len(view_indices) < num_views_to_select:
                latest_direction = directions[view_indices[-1]]
                angles = np.arccos(
                    np.clip(directions @ latest_direction, -1.0, 1.0)
                )
                min_angles = np.minimum(min_angles, angles)
                min_angles[view_indices] = -np.inf
                next_index = int(np.argmax(min_angles))
                if next_index in view_indices:
                    break
                view_indices.append(next_index)

            print(
                f"-> 360-degree dataset: selected {len(view_indices)} "
                f"physically distributed views: {view_indices}"
            )

        with torch.no_grad():
            for index in view_indices:
                camera = self.train_cameras[index]
                result = render(
                    camera,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                )
                image = (
                    result["render"]
                    .clamp(0, 1)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                output_path = os.path.join(
                    ref_dir,
                    f"ref_{index:04d}.png",
                )
                cv2.imwrite(
                    output_path,
                    cv2.cvtColor(
                        np.round(image * 255.0).astype(np.uint8),
                        cv2.COLOR_RGB2BGR,
                    ),
                )

        print(
            f"-> Stage 1 saved {len(view_indices)} reference images to "
            f"{ref_dir}."
        )

    # ==================== STAGE 2 ====================
    def stage2_interactive_segmentation(self):
        print(
            f"\n>> [Stage 2] Precise interactive SAM segmentation into "
            f"{self.out_base}..."
        )
        ref_dir = os.path.join(self.out_base, "stage1_refs")
        part_dir = os.path.join(self.out_base, "stage2_mask_part")
        mask_dir = os.path.join(self.out_base, "stage2_mask")
        preview_dir = os.path.join(self.out_base, "stage2_mask_preview")
        os.makedirs(part_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)
        os.makedirs(preview_dir, exist_ok=True)
        for directory in (part_dir, mask_dir, preview_dir):
            for old_name in os.listdir(directory):
                old_path = os.path.join(directory, old_name)
                if os.path.isfile(old_path):
                    os.remove(old_path)

        try:
            from segment_anything import sam_model_registry, SamPredictor

            print("-> Loading SAM ViT-H model...")
            sam = sam_model_registry["vit_h"](checkpoint="./model/sam_vit_h.pth")
            sam.to(device=self.device)
            predictor = SamPredictor(sam)
        except Exception as error:
            print(
                "-> SAM load failed. Ensure segment_anything is installed "
                "and ./model/sam_vit_h.pth exists."
            )
            print("Error:", error)
            return

        def odd_kernel(value, minimum=1):
            value = max(minimum, int(value))
            return value if value % 2 == 1 else value + 1

        cleanup_kernel = odd_kernel(
            getattr(self.args, "stage2_cleanup_kernel", 3)
        )
        min_component_area = max(
            0,
            int(getattr(self.args, "stage2_min_component_area", 64)),
        )
        use_grabcut = bool(int(getattr(self.args, "stage2_use_grabcut", 1)))
        grabcut_iterations = max(
            1,
            int(getattr(self.args, "stage2_grabcut_iterations", 3)),
        )

        def refine_mask(image_bgr, mask, positive_points, negative_points):
            """Snap a SAM mask to image edges and remove obvious noise."""
            binary = mask.astype(np.uint8)
            if binary.max() == 0:
                return binary.astype(bool)

            kernel = np.ones(
                (cleanup_kernel, cleanup_kernel), dtype=np.uint8
            )

            if use_grabcut and binary.min() != binary.max():
                try:
                    dilation_kernel = np.ones(
                        (
                            max(3, cleanup_kernel * 2 + 1),
                            max(3, cleanup_kernel * 2 + 1),
                        ),
                        dtype=np.uint8,
                    )
                    eroded = cv2.erode(binary, kernel, iterations=1)
                    dilated = cv2.dilate(
                        binary, dilation_kernel, iterations=1
                    )

                    grabcut_mask = np.full(
                        binary.shape,
                        cv2.GC_BGD,
                        dtype=np.uint8,
                    )
                    grabcut_mask[dilated > 0] = cv2.GC_PR_BGD
                    grabcut_mask[binary > 0] = cv2.GC_PR_FGD
                    grabcut_mask[eroded > 0] = cv2.GC_FGD

                    point_radius = max(2, cleanup_kernel)
                    for x_coord, y_coord in positive_points:
                        cv2.circle(
                            grabcut_mask,
                            (int(x_coord), int(y_coord)),
                            point_radius,
                            cv2.GC_FGD,
                            -1,
                        )
                    for x_coord, y_coord in negative_points:
                        cv2.circle(
                            grabcut_mask,
                            (int(x_coord), int(y_coord)),
                            point_radius,
                            cv2.GC_BGD,
                            -1,
                        )

                    background_model = np.zeros((1, 65), np.float64)
                    foreground_model = np.zeros((1, 65), np.float64)
                    cv2.grabCut(
                        image_bgr,
                        grabcut_mask,
                        None,
                        background_model,
                        foreground_model,
                        grabcut_iterations,
                        cv2.GC_INIT_WITH_MASK,
                    )
                    binary = np.logical_or(
                        grabcut_mask == cv2.GC_FGD,
                        grabcut_mask == cv2.GC_PR_FGD,
                    ).astype(np.uint8)
                except cv2.error as error:
                    print(f"  -> GrabCut refinement skipped: {error}")

            # Remove isolated speckles and close small holes while preserving
            # thin structures as much as possible.
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_OPEN,
                kernel,
                iterations=1,
            )
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=1,
            )

            component_count, component_map, statistics, _ = (
                cv2.connectedComponentsWithStats(binary, connectivity=8)
            )
            if component_count <= 1:
                return binary.astype(bool)

            positive_component_ids = set()
            height, width = binary.shape
            for x_coord, y_coord in positive_points:
                x_coord = int(np.clip(x_coord, 0, width - 1))
                y_coord = int(np.clip(y_coord, 0, height - 1))
                component_id = int(component_map[y_coord, x_coord])
                if component_id > 0:
                    positive_component_ids.add(component_id)

            keep = np.zeros_like(binary)
            for component_id in range(1, component_count):
                area = int(
                    statistics[component_id, cv2.CC_STAT_AREA]
                )
                if (
                    component_id in positive_component_ids
                    or area >= min_component_area
                ):
                    keep[component_map == component_id] = 1

            if keep.max() == 0:
                largest_id = 1 + int(
                    np.argmax(statistics[1:, cv2.CC_STAT_AREA])
                )
                keep[component_map == largest_id] = 1

            return keep.astype(bool)

        image_files = sorted(
            file_name
            for file_name in os.listdir(ref_dir)
            if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
        )
        if not image_files:
            raise RuntimeError(f"No Stage 1 references found in {ref_dir}")

        for image_name in image_files:
            image_path = os.path.join(ref_dir, image_name)
            name_no_extension, extension = os.path.splitext(image_name)
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                print(f"-> Skipping unreadable image: {image_path}")
                continue

            # Prevent stale masks from a previous annotation run from being
            # silently merged into the new labels.
            for old_name in os.listdir(part_dir):
                if old_name.startswith(name_no_extension + "_"):
                    os.remove(os.path.join(part_dir, old_name))
            old_combined = os.path.join(mask_dir, image_name)
            if os.path.isfile(old_combined):
                os.remove(old_combined)

            predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            input_points = []
            input_labels = []
            selected_mask = None
            candidate_masks = None
            candidate_scores = None
            candidate_logits = None
            mask_input = None
            mask_index = 0
            part_index = 1

            def mouse_click(event, x_coord, y_coord, flags, param):
                del flags, param
                if event == cv2.EVENT_LBUTTONDOWN:
                    input_points.append([x_coord, y_coord])
                    input_labels.append(1)
                elif event == cv2.EVENT_RBUTTONDOWN:
                    input_points.append([x_coord, y_coord])
                    input_labels.append(0)

            window_name = "SAM Precise Segmentation"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(
                window_name,
                min(image.shape[1] * 2, 1800),
                min(image.shape[0] * 2, 1200),
            )
            cv2.setMouseCallback(window_name, mouse_click)
            print(
                f"\n[{image_name}] Left=foreground, Right=background, "
                "w=predict/refine, a/d=switch candidate, e=edge refine, "
                "s=save class, q=undo point, Space=clear, n/ESC=finish."
            )
            print(
                "  Important: after the first prediction, add positive or "
                "negative boundary points and press w again. The previous "
                "SAM logits are reused for iterative refinement."
            )

            while True:
                display = image.copy()
                if selected_mask is not None:
                    overlay = np.zeros_like(display)
                    overlay[selected_mask] = (0, 255, 0)
                    display = cv2.addWeighted(display, 0.65, overlay, 0.35, 0)

                for point, label in zip(input_points, input_labels):
                    point_color = (0, 255, 0) if label == 1 else (0, 0, 255)
                    cv2.circle(display, tuple(point), 5, point_color, -1)

                score_text = ""
                if candidate_scores is not None:
                    score_text = (
                        f" candidate={mask_index + 1}/"
                        f"{len(candidate_scores)} score="
                        f"{float(candidate_scores[mask_index]):.3f}"
                    )
                cv2.putText(
                    display,
                    f"class={part_index}{score_text}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, display)
                key = cv2.waitKey(20) & 0xFF

                if key == ord("w") and input_points:
                    points_array = np.asarray(
                        input_points, dtype=np.float32
                    )
                    labels_array = np.asarray(
                        input_labels, dtype=np.int32
                    )
                    use_multimask = mask_input is None
                    candidate_masks, candidate_scores, candidate_logits = (
                        predictor.predict(
                            point_coords=points_array,
                            point_labels=labels_array,
                            mask_input=mask_input,
                            multimask_output=use_multimask,
                            return_logits=True,
                        )
                    )
                    mask_index = int(np.argmax(candidate_scores))
                    selected_mask = candidate_masks[mask_index] > 0.0
                    mask_input = candidate_logits[mask_index][None, :, :]

                elif key == ord("a") and candidate_masks is not None:
                    mask_index = max(0, mask_index - 1)
                    selected_mask = candidate_masks[mask_index] > 0.0
                    mask_input = candidate_logits[mask_index][None, :, :]

                elif key == ord("d") and candidate_masks is not None:
                    mask_index = min(
                        len(candidate_masks) - 1,
                        mask_index + 1,
                    )
                    selected_mask = candidate_masks[mask_index] > 0.0
                    mask_input = candidate_logits[mask_index][None, :, :]

                elif key == ord("e") and selected_mask is not None:
                    positive_points = [
                        point
                        for point, label in zip(input_points, input_labels)
                        if label == 1
                    ]
                    negative_points = [
                        point
                        for point, label in zip(input_points, input_labels)
                        if label == 0
                    ]
                    selected_mask = refine_mask(
                        image,
                        selected_mask,
                        positive_points,
                        negative_points,
                    )
                    print("  -> Applied edge refinement and mask cleanup.")

                elif key == ord("s") and selected_mask is not None:
                    positive_points = [
                        point
                        for point, label in zip(input_points, input_labels)
                        if label == 1
                    ]
                    negative_points = [
                        point
                        for point, label in zip(input_points, input_labels)
                        if label == 0
                    ]
                    refined_mask = refine_mask(
                        image,
                        selected_mask,
                        positive_points,
                        negative_points,
                    )
                    binary_output = np.zeros(
                        refined_mask.shape, dtype=np.uint8
                    )
                    binary_output[refined_mask] = 255
                    output_path = os.path.join(
                        part_dir,
                        f"{name_no_extension}_{part_index}{extension}",
                    )
                    cv2.imwrite(output_path, binary_output)

                    preview = image.copy()
                    preview_overlay = np.zeros_like(preview)
                    preview_overlay[refined_mask] = (0, 255, 0)
                    preview = cv2.addWeighted(
                        preview, 0.65, preview_overlay, 0.35, 0
                    )
                    cv2.imwrite(
                        os.path.join(
                            preview_dir,
                            f"{name_no_extension}_{part_index}.png",
                        ),
                        preview,
                    )
                    print(
                        f"  -> Saved class {part_index}: {output_path} "
                        f"({int(refined_mask.sum())} pixels)"
                    )
                    part_index += 1
                    input_points = []
                    input_labels = []
                    selected_mask = None
                    candidate_masks = None
                    candidate_scores = None
                    candidate_logits = None
                    mask_input = None

                elif key == ord("q") and input_points:
                    input_points.pop()
                    input_labels.pop()
                    # Re-run w after undoing; retaining old logits would make
                    # the displayed mask inconsistent with the current points.
                    mask_input = None
                    selected_mask = None
                    candidate_masks = None
                    candidate_scores = None
                    candidate_logits = None

                elif key == ord(" "):
                    input_points = []
                    input_labels = []
                    selected_mask = None
                    candidate_masks = None
                    candidate_scores = None
                    candidate_logits = None
                    mask_input = None

                elif key == ord("n") or key == 27:
                    break

            cv2.destroyWindow(window_name)

        print("\n-> Integrating class masks into semantic label maps...")
        image_groups = {}
        for file_name in os.listdir(part_dir):
            if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            name_prefix, suffix = file_name.rsplit("_", 1)
            image_groups.setdefault(name_prefix, {})[suffix] = file_name

        gray_value_mapping = {}
        gray_value_index = 100
        for prefix, suffix_files in image_groups.items():
            combined_image = None
            overlap_count = 0

            for suffix in sorted(suffix_files.keys()):
                if suffix not in gray_value_mapping:
                    gray_value_mapping[suffix] = gray_value_index
                    gray_value_index += 20

                image_path = os.path.join(part_dir, suffix_files[suffix])
                class_mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if class_mask is None:
                    continue
                class_mask = class_mask > 127

                if combined_image is None:
                    combined_image = np.zeros(
                        class_mask.shape, dtype=np.uint8
                    )

                overlap = class_mask & (combined_image > 0)
                overlap_count += int(overlap.sum())
                # Later classes override earlier classes in overlap regions.
                # A warning is emitted because overlap usually means the SAM
                # prompts need to be corrected.
                combined_image[class_mask] = gray_value_mapping[suffix]

            if combined_image is None:
                continue

            output_path = os.path.join(mask_dir, prefix + ".png")
            cv2.imwrite(output_path, combined_image)
            if overlap_count > 0:
                print(
                    f"-> Warning: {prefix} contains {overlap_count} pixels "
                    "assigned to multiple classes. Later classes override."
                )
            print(f"-> Saved semantic label map: {output_path}")

        print(
            "-> Stage 2 completed. Inspect stage2_mask_preview before "
            "running Stage 3."
        )

    # ==================== MULTI-CLASS HELPERS ====================

    def get_class_root(self, class_id):
        return os.path.join(
            self.out_base,
            "semantic_classes",
            f"class_{int(class_id):02d}",
        )

    def load_class_info(self):
        info_path = os.path.join(self.out_base, "stage3_class_info.json")
        if not os.path.isfile(info_path):
            raise FileNotFoundError(
                f"Class information not found: {info_path}. Run Stage 3 first."
            )
        with open(info_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def get_foreground_class_ids(self):
        class_info = self.load_class_info()
        num_classes = int(class_info["num_classes"])
        available = list(range(1, num_classes))
        requested = str(getattr(self.args, "class_ids", "")).strip()
        if not requested:
            return available

        class_ids = []
        for token in requested.split(","):
            token = token.strip()
            if not token:
                continue
            class_id = int(token)
            if class_id == 0:
                raise ValueError("Class 0 is the background and cannot be recolored.")
            if class_id not in available:
                raise ValueError(
                    f"Requested class {class_id} is invalid. Available classes: {available}"
                )
            if class_id not in class_ids:
                class_ids.append(class_id)

        if not class_ids:
            raise ValueError("No valid foreground class IDs were provided.")
        return class_ids

    def save_rgb_tensor(self, rgb_tensor, output_path):
        output = (
            rgb_tensor.detach()
                .clamp(0, 1)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
        )
        output = np.round(output * 255.0).astype(np.uint8)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, cv2.cvtColor(output, cv2.COLOR_RGB2BGR))

    def load_rgb_tensor(self, image_path, cam):
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.resize(
            image,
            (cam.image_width, cam.image_height),
            interpolation=cv2.INTER_LINEAR,
        )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return (
                torch.from_numpy(image)
                .float()
                .permute(2, 0, 1)
                .to(self.device)
                / 255.0
        )

    def load_binary_mask(self, mask_path, cam):
        image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        image = cv2.resize(
            image,
            (cam.image_width, cam.image_height),
            interpolation=cv2.INTER_NEAREST,
        )
        return (
                       torch.from_numpy(image)
                       .float()
                       .to(self.device)
                       .unsqueeze(0)
                       / 255.0
               ) > 0.5

    def infer_palette_points(self, palette_net, cam, chunk_size=2 ** 19):
        x_embed, d_embed = self.get_kan_inputs(cam)
        weight_chunks = []
        rgb_chunks = []
        for start in range(0, x_embed.shape[0], chunk_size):
            end = start + chunk_size
            weights, rgb = palette_net(
                x_embed[start:end],
                self.geo_feat[start:end],
                d_embed[start:end],
            )
            weight_chunks.append(weights)
            rgb_chunks.append(rgb)
        return torch.cat(weight_chunks, dim=0), torch.cat(rgb_chunks, dim=0)

    def render_palette_rgb(self, palette_net, cam):
        _, point_rgb = self.infer_palette_points(palette_net, cam)
        return render(
            cam,
            self.gaussians,
            self.pipe,
            self.bg_color,
            override_color=point_rgb,
        )["render"].clamp(0, 1)

    # ==================== STAGE 3 ====================

    def stage3_train_seman(self):
        print(f"\n>> [Stage 3] Training the multi-class semantic field in {self.out_base}...")
        mask_dir = os.path.join(self.out_base, "stage2_mask")
        if not os.path.isdir(mask_dir):
            raise FileNotFoundError(f"Stage 2 mask directory not found: {mask_dir}")

        mask_files = sorted(
            file_name
            for file_name in os.listdir(mask_dir)
            if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
        )
        if not mask_files:
            raise RuntimeError(f"No semantic masks were found in {mask_dir}")

        mask_images = []
        training_cameras = []
        annotated_indices = []

        for file_name in mask_files:
            numbers = re.findall(r"\d+", file_name)
            if not numbers:
                print(f"-> Skipping mask without a view index: {file_name}")
                continue
            image_id = int(numbers[-1])
            if image_id >= len(self.train_cameras):
                raise IndexError(
                    f"Mask {file_name} refers to view {image_id}, but only "
                    f"{len(self.train_cameras)} training cameras are available."
                )
            mask = cv2.imread(
                os.path.join(mask_dir, file_name),
                cv2.IMREAD_GRAYSCALE,
            )
            if mask is None:
                raise RuntimeError(f"Failed to read semantic mask: {file_name}")
            mask_images.append(mask)
            training_cameras.append(self.train_cameras[image_id])
            annotated_indices.append(image_id)

        if not mask_images:
            raise RuntimeError("No valid Stage 2 masks were loaded.")

        gray_semantic_images = np.stack(mask_images, axis=0)
        semantic_values = np.unique(gray_semantic_images).astype(np.uint8)
        mapped_semantic_images = np.zeros_like(gray_semantic_images, dtype=np.uint8)

        for class_id, gray_value in enumerate(semantic_values):
            mapped_semantic_images[gray_semantic_images == gray_value] = class_id

        self.args.num_seman_class = int(len(semantic_values))
        class_info = {
            "num_classes": int(len(semantic_values)),
            "background_class": 0,
            "class_to_original_gray": {
                str(class_id): int(gray_value)
                for class_id, gray_value in enumerate(semantic_values)
            },
            "annotated_view_indices": [int(index) for index in annotated_indices],
        }
        class_info_path = os.path.join(self.out_base, "stage3_class_info.json")
        with open(class_info_path, "w", encoding="utf-8") as file:
            json.dump(class_info, file, indent=2)

        print(f"-> Detected semantic values: {semantic_values.tolist()}")
        print(f"-> Training {self.args.num_seman_class} classes including background.")

        self.seman_net = semanKarf(
            self.args,
            self.geo_feat_dim,
            self.args.pos_pe,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.seman_net.parameters(), lr=1e-3)

        class_counts = np.bincount(
            mapped_semantic_images.reshape(-1),
            minlength=self.args.num_seman_class,
        ).astype(np.float64)
        class_weights = 1.0 / np.sqrt(class_counts + 1.0)
        class_weights /= max(class_weights.mean(), 1e-8)
        class_weights = np.clip(class_weights, 0.25, 4.0)
        class_weights_tensor = torch.as_tensor(
            class_weights, dtype=torch.float32, device=self.device
        )
        loss_fn = nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            ignore_index=255,
        )
        epochs = int(getattr(self.args, "semantic_epochs", 100))
        ignore_boundary_width = max(
            0, int(getattr(self.args, "semantic_ignore_boundary", 5))
        )
        dice_weight = max(
            0.0, float(getattr(self.args, "semantic_dice_weight", 0.5))
        )

        print(f"-> Stage 3 class weights: {class_weights.tolist()}")
        print(
            f"-> Ignoring a {ignore_boundary_width}-pixel uncertain "
            f"boundary band; Dice weight={dice_weight:.3f}."
        )

        def build_uncertain_boundary(label_image):
            boundary = np.zeros(label_image.shape, dtype=np.uint8)
            boundary[1:, :] |= (
                label_image[1:, :] != label_image[:-1, :]
            ).astype(np.uint8)
            boundary[:-1, :] |= (
                label_image[:-1, :] != label_image[1:, :]
            ).astype(np.uint8)
            boundary[:, 1:] |= (
                label_image[:, 1:] != label_image[:, :-1]
            ).astype(np.uint8)
            boundary[:, :-1] |= (
                label_image[:, :-1] != label_image[:, 1:]
            ).astype(np.uint8)
            if ignore_boundary_width > 0:
                kernel_size = (
                    ignore_boundary_width
                    if ignore_boundary_width % 2 == 1
                    else ignore_boundary_width + 1
                )
                kernel = np.ones(
                    (kernel_size, kernel_size), dtype=np.uint8
                )
                boundary = cv2.dilate(boundary, kernel, iterations=1)
            return boundary.astype(bool)

        def multiclass_dice_loss(logits, labels):
            valid = labels != 255
            if not torch.any(valid):
                return logits.sum() * 0.0
            safe_labels = labels.clone()
            safe_labels[~valid] = 0
            one_hot = F.one_hot(
                safe_labels, num_classes=self.args.num_seman_class
            ).permute(2, 0, 1).float()
            valid_float = valid.unsqueeze(0).float()
            probabilities = torch.softmax(logits, dim=0)
            probabilities = probabilities * valid_float
            one_hot = one_hot * valid_float
            intersection = (probabilities * one_hot).sum(dim=(1, 2))
            denominator = (
                probabilities.sum(dim=(1, 2))
                + one_hot.sum(dim=(1, 2))
            )
            present = one_hot.sum(dim=(1, 2)) > 0
            dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
            if torch.any(present):
                return 1.0 - dice[present].mean()
            return 1.0 - dice.mean()

        def seman_forward(x_input, geo_input):
            return self.seman_net(x_input, geo_input)

        self.seman_net.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for local_index, cam in enumerate(training_cameras):
                supervision = mapped_semantic_images[local_index].copy()
                uncertain_boundary = build_uncertain_boundary(supervision)
                supervision[uncertain_boundary] = 255
                gt_mask = (
                    torch.from_numpy(supervision)
                        .long()
                        .to(self.device)
                        .contiguous()
                )
                x_embed, _ = self.get_kan_inputs(cam)
                output_chunks = []
                chunk_size = 2 ** 17

                for start in range(0, x_embed.shape[0], chunk_size):
                    end = start + chunk_size
                    output_chunks.append(
                        checkpoint(
                            seman_forward,
                            x_embed[start:end],
                            self.geo_feat[start:end],
                            use_reentrant=False,
                        )
                    )

                semantic_logits = torch.cat(output_chunks, dim=0)
                rendered_semantics = render_n_channels(
                    semantic_logits,
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                ).contiguous()

                cross_entropy_loss = loss_fn(
                    rendered_semantics.unsqueeze(0),
                    gt_mask.unsqueeze(0),
                )
                dice_loss = multiclass_dice_loss(
                    rendered_semantics, gt_mask
                )
                loss = cross_entropy_loss + dice_weight * dice_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())

            if epoch % 10 == 0 or epoch == epochs - 1:
                print(
                    f"Epoch {epoch:04d}/{epochs} | "
                    f"Average semantic loss: {total_loss / len(training_cameras):.6f}"
                )

        bmask_dir = os.path.join(self.out_base, "stage3_bmask")
        semantic_dir = os.path.join(self.out_base, "stage3_semantic")
        semantic_id_dir = os.path.join(self.out_base, "stage3_semantic_id")
        local_c_dir = os.path.join(self.out_base, "stage3_local_c")
        video_mask_dir = os.path.join(self.out_base, "stage3_video_mask")
        video_semantic_dir = os.path.join(self.out_base, "stage3_video_semantic")
        video_semantic_id_dir = os.path.join(self.out_base, "stage3_video_semantic_id")

        for directory in (
                bmask_dir,
                semantic_dir,
                semantic_id_dir,
                local_c_dir,
                video_mask_dir,
                video_semantic_dir,
                video_semantic_id_dir,
        ):
            os.makedirs(directory, exist_ok=True)

        for class_id in range(1, self.args.num_seman_class):
            class_root = self.get_class_root(class_id)
            os.makedirs(os.path.join(class_root, "stage3_train_mask"), exist_ok=True)
            os.makedirs(os.path.join(class_root, "stage3_video_mask"), exist_ok=True)
            os.makedirs(os.path.join(class_root, "stage3_local_c"), exist_ok=True)

        annotated_index_set = set(annotated_indices)
        self.seman_net.eval()
        inference_chunk_size = 2 ** 19

        with torch.no_grad():
            for index, cam in tqdm(
                    enumerate(self.train_cameras),
                    total=len(self.train_cameras),
                    desc="Generating train semantic maps",
            ):
                x_embed, _ = self.get_kan_inputs(cam)
                output_chunks = []
                for start in range(0, x_embed.shape[0], inference_chunk_size):
                    end = start + inference_chunk_size
                    output_chunks.append(
                        self.seman_net(
                            x_embed[start:end],
                            self.geo_feat[start:end],
                        )
                    )

                semantic_logits = torch.cat(output_chunks, dim=0)
                rendered_semantics = render_n_channels(
                    semantic_logits,
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                )
                predicted_class = torch.argmax(rendered_semantics, dim=0)
                predicted_numpy = predicted_class.byte().cpu().numpy()

                cv2.imwrite(
                    os.path.join(semantic_id_dir, f"semantic_id_{index:04d}.png"),
                    predicted_numpy,
                )

                semantic_visualization = (
                        predicted_class.float()
                        / max(self.args.num_seman_class - 1, 1)
                        * 255.0
                ).round().clamp(0, 255).byte().cpu().numpy()
                cv2.imwrite(
                    os.path.join(semantic_dir, f"semantic_{index:04d}.png"),
                    semantic_visualization,
                )

                foreground_mask = (predicted_class > 0).float()
                cv2.imwrite(
                    os.path.join(bmask_dir, f"bmask_{index:04d}.png"),
                    np.round(foreground_mask.cpu().numpy() * 255.0).astype(np.uint8),
                )

                original_rgb = None
                if index in annotated_index_set:
                    original_rgb = render(
                        cam,
                        self.gaussians,
                        self.pipe,
                        self.bg_color,
                    )["render"].clamp(0, 1)
                    union_local = original_rgb * foreground_mask.unsqueeze(0)
                    self.save_rgb_tensor(
                        union_local,
                        os.path.join(local_c_dir, f"local_c_{index:04d}.png"),
                    )

                for class_id in range(1, self.args.num_seman_class):
                    class_root = self.get_class_root(class_id)
                    class_mask = (predicted_class == class_id).float()
                    class_mask_path = os.path.join(
                        class_root,
                        "stage3_train_mask",
                        f"mask_{index:04d}.png",
                    )
                    cv2.imwrite(
                        class_mask_path,
                        np.round(class_mask.cpu().numpy() * 255.0).astype(np.uint8),
                    )

                    if (
                            original_rgb is not None
                            and class_mask.sum().item() > 0
                    ):
                        self.save_rgb_tensor(
                            original_rgb * class_mask.unsqueeze(0),
                            os.path.join(
                                class_root,
                                "stage3_local_c",
                                f"local_c_{index:04d}.png",
                            ),
                        )

            video_cameras = self.get_video_cameras(n_frames=120)
            for index, cam in tqdm(
                    enumerate(video_cameras),
                    total=len(video_cameras),
                    desc="Generating video semantic maps",
            ):
                x_embed, _ = self.get_kan_inputs(cam)
                output_chunks = []
                for start in range(0, x_embed.shape[0], inference_chunk_size):
                    end = start + inference_chunk_size
                    output_chunks.append(
                        self.seman_net(
                            x_embed[start:end],
                            self.geo_feat[start:end],
                        )
                    )

                semantic_logits = torch.cat(output_chunks, dim=0)
                rendered_semantics = render_n_channels(
                    semantic_logits,
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                )
                predicted_class = torch.argmax(rendered_semantics, dim=0)
                predicted_numpy = predicted_class.byte().cpu().numpy()

                cv2.imwrite(
                    os.path.join(
                        video_semantic_id_dir,
                        f"video_semantic_id_{index:04d}.png",
                    ),
                    predicted_numpy,
                )

                semantic_visualization = (
                        predicted_class.float()
                        / max(self.args.num_seman_class - 1, 1)
                        * 255.0
                ).round().clamp(0, 255).byte().cpu().numpy()
                cv2.imwrite(
                    os.path.join(
                        video_semantic_dir,
                        f"video_semantic_{index:04d}.png",
                    ),
                    semantic_visualization,
                )

                foreground_mask = (predicted_class > 0).float()
                cv2.imwrite(
                    os.path.join(
                        video_mask_dir,
                        f"video_mask_{index:04d}.png",
                    ),
                    np.round(foreground_mask.cpu().numpy() * 255.0).astype(np.uint8),
                )

                for class_id in range(1, self.args.num_seman_class):
                    class_mask = (predicted_class == class_id).float()
                    cv2.imwrite(
                        os.path.join(
                            self.get_class_root(class_id),
                            "stage3_video_mask",
                            f"video_mask_{index:04d}.png",
                        ),
                        np.round(class_mask.cpu().numpy() * 255.0).astype(np.uint8),
                    )

        torch.save(
            {
                "seman": self.seman_net.state_dict(),
                "num_classes": int(self.args.num_seman_class),
                "semantic_values": semantic_values.tolist(),
            },
            os.path.join(self.out_base, "karf_seman.pth"),
        )
        print("-> Stage 3 multi-class semantic training completed.")

    # ==================== STAGE 4 ====================

    def stage4_extract_features_and_palettes(self, class_id):
        class_id = int(class_id)
        class_root = self.get_class_root(class_id)
        interval = int(self.base_interval)

        print(
            f"\n>> [Stage 4][Class {class_id}] "
            f"Extracting features, palettes, and weights..."
        )

        local_c_dir = os.path.join(class_root, "stage3_local_c")
        class_mask_dir = os.path.join(class_root, "stage3_train_mask")
        feature_dir = os.path.join(class_root, "stage4_features")
        raw_palette_dir = os.path.join(class_root, "stage4_raw_palette")
        raw_weight_dir = os.path.join(class_root, "stage4_raw_weight")
        final_palette_dir = os.path.join(class_root, "stage4_palette")
        final_weight_dir = os.path.join(class_root, "stage4_weight")

        for directory in (
                feature_dir,
                raw_palette_dir,
                raw_weight_dir,
                final_palette_dir,
                final_weight_dir,
        ):
            os.makedirs(directory, exist_ok=True)

        if not os.path.isdir(local_c_dir):
            raise FileNotFoundError(
                f"Class {class_id} local-color directory not found: {local_c_dir}"
            )

        local_color_files = sorted(
            file_name
            for file_name in os.listdir(local_c_dir)
            if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
        )
        if not local_color_files:
            raise RuntimeError(
                f"Class {class_id} has no annotated local-color images. "
                "Check the Stage 3 semantic prediction for the annotated views."
            )

        hyper_script = os.path.join(
            "LoCoPalettes",
            "SIGGRAPH18SSS",
            "main_hyper.py",
        )
        if not os.path.isfile(hyper_script):
            raise FileNotFoundError(f"Feature extractor not found: {hyper_script}")

        print(f"-> Extracting image features for class {class_id}...")
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
        subprocess.run(
            [
                sys.executable,
                hyper_script,
                "--data-dir",
                local_c_dir,
                "--feat-dir",
                feature_dir,
            ],
            check=True,
            env=environment,
        )

        sys.path.insert(0, os.path.abspath("LoCoPalettes"))
        from LoCoPalettes.func.aux.weights import (
            RGB_to_RGBXY,
            concat_RGBFEAXY,
            RGBXY_weights,
        )
        from LoCoPalettes.func.aux.simplify_convexhull import (
            ConvexHull,
            get_faces_vertices,
            simplified_convex_hull,
        )
        import scipy.io as sio
        import gc

        def farthest_point_palette(colors, palette_size):
            colors = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
            if colors.shape[0] == 0:
                raise ValueError("Cannot build a palette from zero colors.")
            center = colors.mean(axis=0, keepdims=True)
            first = int(np.argmax(np.sum((colors - center) ** 2, axis=1)))
            selected = [first]
            minimum_distance = np.sum((colors - colors[first]) ** 2, axis=1)
            while len(selected) < min(palette_size, colors.shape[0]):
                next_index = int(np.argmax(minimum_distance))
                selected.append(next_index)
                distance = np.sum((colors - colors[next_index]) ** 2, axis=1)
                minimum_distance = np.minimum(minimum_distance, distance)
            palette = colors[selected]
            if palette.shape[0] < palette_size:
                repeat_count = palette_size - palette.shape[0]
                palette = np.concatenate(
                    [palette, palette[np.arange(repeat_count) % palette.shape[0]]],
                    axis=0,
                )
            return palette[:palette_size].astype(np.float32)

        print(f"-> Computing class-{class_id} palettes with interval {interval}...")
        for image_file in tqdm(local_color_files, desc=f"Class {class_id} palettes"):
            base_name = os.path.splitext(image_file)[0]
            numbers = re.findall(r"\d+", base_name)
            if not numbers:
                print(f"-> Skipping {base_name}: no view index was found.")
                continue
            image_id = int(numbers[-1])
            image_path = os.path.join(local_c_dir, image_file)
            feature_path = os.path.join(feature_dir, base_name + ".mat")
            mask_path = os.path.join(
                class_mask_dir,
                f"mask_{image_id:04d}.png",
            )

            image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            class_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if image_bgr is None:
                print(f"-> Skipping {base_name}: image could not be read.")
                continue
            if class_mask is None:
                print(f"-> Skipping {base_name}: mask not found at {mask_path}")
                continue
            if not os.path.isfile(feature_path):
                print(f"-> Skipping {base_name}: feature file not found.")
                continue

            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
            class_mask = cv2.resize(
                class_mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 127
            if int(class_mask.sum()) < max(16, interval):
                print(f"-> Skipping {base_name}: too few class pixels.")
                continue

            features = sio.loadmat(feature_path)["embedmap"]
            if features.shape[:2] != image.shape[:2]:
                raise ValueError(
                    f"Feature size {features.shape[:2]} does not match image size "
                    f"{image.shape[:2]} for {base_name}."
                )

            valid_colors = np.unique(image[class_mask].reshape(-1, 3), axis=0)
            if valid_colors.shape[0] < 2:
                print(f"-> Skipping {base_name}: insufficient color variation.")
                continue

            try:
                hull = ConvexHull(valid_colors)
                hull_vertices, hull_faces = get_faces_vertices(hull)
                palette = simplified_convex_hull(
                    interval,
                    hull_vertices,
                    hull_faces,
                    "",
                    True,
                    False,
                ).vs
                palette = np.asarray(palette, dtype=np.float32).reshape(-1, 3)
                if palette.shape[0] != interval:
                    palette = farthest_point_palette(valid_colors, interval)
            except Exception as error:
                print(
                    f"-> Convex-hull palette failed for {base_name}: {error}. "
                    "Using farthest-point sampling instead."
                )
                palette = farthest_point_palette(valid_colors, interval)

            image_rgbxy = RGB_to_RGBXY(image)
            feature_input = concat_RGBFEAXY(image, features).reshape(
                -1,
                features.shape[2] + 5,
            )
            weights = np.asarray(
                RGBXY_weights(palette, image_rgbxy, feature_input),
                dtype=np.float32,
            )
            weights = weights.reshape(-1, interval)
            weights[~class_mask.reshape(-1)] = 0.0

            with open(
                    os.path.join(raw_palette_dir, f"palette_{base_name}.json"),
                    "w",
                    encoding="utf-8",
            ) as file:
                json.dump({"0": palette.tolist()}, file, indent=2)

            with open(
                    os.path.join(raw_weight_dir, f"weights_{base_name}.json"),
                    "w",
                    encoding="utf-8",
            ) as file:
                json.dump({"0": weights.tolist()}, file)

        palette_files = sorted(
            file_name
            for file_name in os.listdir(raw_palette_dir)
            if file_name.endswith(".json")
        )
        if not palette_files:
            raise RuntimeError(
                f"Stage 4 produced no palettes for class {class_id}."
            )

        def color_distance(color_a, color_b):
            return float(
                np.linalg.norm(
                    np.asarray(color_a, dtype=np.float64)
                    - np.asarray(color_b, dtype=np.float64)
                )
            )

        with open(
                os.path.join(raw_palette_dir, palette_files[0]),
                "r",
                encoding="utf-8",
        ) as file:
            reference_palette = list(json.load(file)["0"])

        for file_name in tqdm(
                palette_files,
                desc=f"Class {class_id} palette alignment",
        ):
            base_name = file_name.replace("palette_", "").replace(".json", "")
            with open(
                    os.path.join(raw_palette_dir, file_name),
                    "r",
                    encoding="utf-8",
            ) as file:
                target_palette = list(json.load(file)["0"])

            sorted_palette = [None] * len(reference_palette)
            sorted_indices = [0] * len(reference_palette)
            used_indices = set()

            for palette_index, reference_color in enumerate(reference_palette):
                candidates = [
                    (color_distance(reference_color, color), color_index)
                    for color_index, color in enumerate(target_palette)
                    if color_index not in used_indices
                ]
                closest_index = min(candidates, key=lambda item: item[0])[1]
                sorted_palette[palette_index] = target_palette[closest_index]
                sorted_indices[palette_index] = closest_index
                used_indices.add(closest_index)

            with open(
                    os.path.join(final_palette_dir, file_name),
                    "w",
                    encoding="utf-8",
            ) as file:
                json.dump({"0": sorted_palette}, file, indent=2)

            weight_path = os.path.join(
                raw_weight_dir,
                f"weights_{base_name}.json",
            )
            if not os.path.isfile(weight_path):
                continue

            with open(weight_path, "r", encoding="utf-8") as file:
                weights = np.asarray(json.load(file)["0"], dtype=np.float32)
            sorted_weights = weights[:, sorted_indices]

            image_path = os.path.join(local_c_dir, base_name + ".png")
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            weight_maps = sorted_weights.reshape(height, width, interval).transpose(2, 0, 1)

            for weight_index, weight_map in enumerate(weight_maps):
                cv2.imwrite(
                    os.path.join(
                        final_weight_dir,
                        f"{base_name}_{weight_index:02d}.png",
                    ),
                    np.round(np.clip(weight_map, 0.0, 1.0) * 255.0).astype(np.uint8),
                )

            del weights, sorted_weights, weight_maps
            gc.collect()

        print(f"-> Stage 4 completed for class {class_id}.")

    # ==================== STAGE 5 ====================

    def stage5_train_palette(self, class_id):
        class_id = int(class_id)
        class_root = self.get_class_root(class_id)
        print(f"\n>> [Stage 5][Class {class_id}] Training a class-specific palette field...")

        palette_dir = os.path.join(class_root, "stage4_palette")
        weights_dir = os.path.join(class_root, "stage4_weight")
        local_c_dir = os.path.join(class_root, "stage3_local_c")
        mask_dir = os.path.join(class_root, "stage3_train_mask")
        video_mask_dir = os.path.join(class_root, "stage3_video_mask")
        checkpoint_path = os.path.join(class_root, "karf_palette.pth")

        palette_files = []
        if os.path.isdir(palette_dir):
            palette_files = sorted(
                file_name
                for file_name in os.listdir(palette_dir)
                if file_name.endswith(".json")
            )

        initial_colors = None
        interval = int(self.base_interval)
        if palette_files:
            with open(
                    os.path.join(palette_dir, palette_files[0]),
                    "r",
                    encoding="utf-8",
            ) as file:
                palette_data = json.load(file)
            colors = palette_data.get("0", palette_data) if isinstance(palette_data, dict) else palette_data
            initial_colors = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
            if initial_colors.max() > 1.0:
                initial_colors = initial_colors / 255.0
            initial_colors = np.clip(initial_colors, 0.0, 1.0)
            interval = int(initial_colors.shape[0])

        checkpoint_data = None
        palette_state = None
        skip_training = os.path.isfile(checkpoint_path)
        if skip_training:
            checkpoint_data = torch.load(checkpoint_path, map_location=self.device)
            palette_state = (
                checkpoint_data["palette"]
                if isinstance(checkpoint_data, dict) and "palette" in checkpoint_data
                else checkpoint_data
            )
            if "color" not in palette_state:
                raise KeyError(f"Checkpoint has no color parameter: {checkpoint_path}")
            interval = int(palette_state["color"].shape[0])
            if initial_colors is None:
                initial_colors = palette_state["color"].detach().cpu().numpy()

        if initial_colors is None:
            raise RuntimeError(
                f"No Stage 4 palette or existing checkpoint was found for class {class_id}."
            )

        class_args = copy.copy(self.args)
        class_args.interval = interval
        initial_color_tensor = torch.from_numpy(initial_colors).float().to(self.device)
        palette_net = PaletteKarf(
            class_args,
            self.geo_feat_dim,
            self.args.pos_pe,
            self.args.view_pe,
            init_color=initial_color_tensor,
        ).to(self.device)

        if skip_training:
            palette_net.load_state_dict(palette_state, strict=True)
            print(f"-> Loaded existing class-{class_id} checkpoint: {checkpoint_path}")

        view_dictionary = {}
        if os.path.isdir(weights_dir):
            for file_name in os.listdir(weights_dir):
                match = re.fullmatch(
                    r"local_c_(\d+)_(\d+)\.(?:png|jpg|jpeg)",
                    file_name,
                    flags=re.IGNORECASE,
                )
                if match is None:
                    continue
                image_id = int(match.group(1))
                weight_id = int(match.group(2))
                view_dictionary.setdefault(image_id, {})[weight_id] = file_name

        camera_entries = []
        all_gt_weights = []
        all_gt_rgb = []
        all_gt_masks = []

        if not skip_training:
            for image_id in sorted(view_dictionary):
                if image_id >= len(self.train_cameras):
                    continue
                weight_files = view_dictionary[image_id]
                if any(weight_id not in weight_files for weight_id in range(interval)):
                    print(
                        f"-> Skipping view {image_id}: expected {interval} weight maps, "
                        f"found {len(weight_files)}."
                    )
                    continue

                cam = self.train_cameras[image_id]
                weight_maps = []
                for weight_id in range(interval):
                    weight_image = cv2.imread(
                        os.path.join(weights_dir, weight_files[weight_id]),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    if weight_image is None:
                        raise RuntimeError(
                            f"Failed to read weight map: {weight_files[weight_id]}"
                        )
                    weight_image = cv2.resize(
                        weight_image,
                        (cam.image_width, cam.image_height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    weight_maps.append(weight_image.astype(np.float32) / 255.0)

                rgb_path = os.path.join(local_c_dir, f"local_c_{image_id:04d}.png")
                rgb_image = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
                if rgb_image is None:
                    print(f"-> Skipping view {image_id}: local color image is missing.")
                    continue
                rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
                rgb_image = cv2.resize(
                    rgb_image,
                    (cam.image_width, cam.image_height),
                    interpolation=cv2.INTER_LINEAR,
                )

                mask_path = os.path.join(mask_dir, f"mask_{image_id:04d}.png")
                mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask_image is None:
                    print(f"-> Skipping view {image_id}: class mask is missing.")
                    continue
                mask_image = cv2.resize(
                    mask_image,
                    (cam.image_width, cam.image_height),
                    interpolation=cv2.INTER_NEAREST,
                )

                camera_entries.append((image_id, cam))
                all_gt_weights.append(
                    torch.from_numpy(np.stack(weight_maps, axis=0))
                        .float()
                        .to(self.device)
                )
                all_gt_rgb.append(
                    torch.from_numpy(rgb_image)
                    .float()
                    .permute(2, 0, 1)
                    .to(self.device)
                    / 255.0
                )
                all_gt_masks.append(
                    torch.from_numpy(mask_image)
                    .float()
                    .to(self.device)
                    .unsqueeze(0)
                    / 255.0
                )

            if not camera_entries:
                raise RuntimeError(
                    f"No valid Stage 5 training views were found for class {class_id}."
                )

        def masked_mse(prediction, target, mask):
            expanded_mask = mask.expand_as(prediction)
            denominator = expanded_mask.sum().clamp_min(1.0)
            return (((prediction - target) ** 2) * expanded_mask).sum() / denominator

        if not skip_training:
            optimizer = torch.optim.Adam(palette_net.parameters(), lr=1e-3)
            epochs = int(getattr(self.args, "palette_epochs", 400))
            freeze_epoch = min(200, max(1, epochs // 2))
            background = torch.zeros(3, dtype=torch.float32, device=self.device)

            def palette_forward(x_input, geo_input, direction_input):
                return palette_net(x_input, geo_input, direction_input)

            palette_net.train()
            for epoch in range(epochs):
                if epoch == freeze_epoch:
                    palette_net.color.requires_grad_(False)

                total_weight_loss = 0.0
                total_rgb_loss = 0.0

                for local_index, (_, cam) in enumerate(camera_entries):
                    x_embed, d_embed = self.get_kan_inputs(cam)
                    weight_chunks = []
                    rgb_chunks = []
                    chunk_size = 2 ** 19

                    for start in range(0, x_embed.shape[0], chunk_size):
                        end = start + chunk_size
                        weights, rgb = checkpoint(
                            palette_forward,
                            x_embed[start:end],
                            self.geo_feat[start:end],
                            d_embed[start:end],
                            use_reentrant=False,
                        )
                        weight_chunks.append(weights)
                        rgb_chunks.append(rgb)

                    point_weights = torch.cat(weight_chunks, dim=0)
                    point_rgb = torch.cat(rgb_chunks, dim=0)
                    rendered_weights = render_n_channels(
                        point_weights,
                        cam,
                        self.gaussians,
                        self.pipe,
                        background,
                    ).contiguous()
                    rendered_rgb = render(
                        cam,
                        self.gaussians,
                        self.pipe,
                        background,
                        override_color=point_rgb,
                    )["render"].contiguous()

                    gt_mask = all_gt_masks[local_index]
                    weight_loss = masked_mse(
                        rendered_weights,
                        all_gt_weights[local_index],
                        gt_mask,
                    )
                    rgb_loss = masked_mse(
                        rendered_rgb,
                        all_gt_rgb[local_index],
                        gt_mask,
                    )
                    loss = weight_loss + rgb_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

                    total_weight_loss += float(weight_loss.item())
                    total_rgb_loss += float(rgb_loss.item())

                if epoch % 10 == 0 or epoch == epochs - 1:
                    print(
                        f"Class {class_id} | Epoch {epoch:04d}/{epochs} | "
                        f"Weight loss: {total_weight_loss / len(camera_entries):.6f} | "
                        f"RGB loss: {total_rgb_loss / len(camera_entries):.6f}"
                    )

            torch.save(
                {
                    "palette": palette_net.state_dict(),
                    "class_id": class_id,
                    "interval": interval,
                },
                checkpoint_path,
            )
            print(f"-> Saved class-{class_id} checkpoint: {checkpoint_path}")

        palette_net.eval()
        current_colors = palette_net.color.detach().clamp(0, 1).cpu().numpy()
        color_dir = os.path.join(class_root, "stage5_colors")
        os.makedirs(color_dir, exist_ok=True)

        trained_palette_path = os.path.join(color_dir, "trained_palette.json")
        with open(trained_palette_path, "w", encoding="utf-8") as file:
            json.dump({"0": current_colors.tolist()}, file, indent=2)

        stage6_palette_path = os.path.join(class_root, "stage6_recolor_palette.json")
        write_stage6_template = not os.path.isfile(stage6_palette_path)
        if not write_stage6_template:
            try:
                with open(stage6_palette_path, "r", encoding="utf-8") as file:
                    existing_data = json.load(file)
                existing_colors = np.asarray(
                    existing_data.get("0", existing_data)
                    if isinstance(existing_data, dict)
                    else existing_data,
                    dtype=np.float32,
                ).reshape(-1, 3)
                write_stage6_template = existing_colors.shape != current_colors.shape
            except Exception:
                write_stage6_template = True

        if write_stage6_template:
            with open(stage6_palette_path, "w", encoding="utf-8") as file:
                json.dump({"0": current_colors.tolist()}, file, indent=2)
            print(f"-> Created Stage 6 palette: {stage6_palette_path}")
        else:
            print(f"-> Preserved existing Stage 6 palette: {stage6_palette_path}")

        for color_index, color in enumerate(current_colors):
            color_image = np.full(
                (100, 100, 3),
                np.round(color * 255.0).astype(np.uint8),
                dtype=np.uint8,
            )
            cv2.imwrite(
                os.path.join(color_dir, f"color_{color_index:02d}.png"),
                cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR),
            )

        train_render_dir = os.path.join(class_root, "stage5_train_render")
        train_weight_dir = os.path.join(class_root, "stage5_train_weight")
        video_render_dir = os.path.join(class_root, "stage5_video_render")
        video_weight_dir = os.path.join(class_root, "stage5_video_weight")
        for directory in (
                train_render_dir,
                train_weight_dir,
                video_render_dir,
                video_weight_dir,
        ):
            os.makedirs(directory, exist_ok=True)

        black_background = torch.zeros(3, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for index, cam in tqdm(
                    enumerate(self.train_cameras),
                    total=len(self.train_cameras),
                    desc=f"Class {class_id} train validation",
            ):
                class_mask = self.load_binary_mask(
                    os.path.join(mask_dir, f"mask_{index:04d}.png"),
                    cam,
                )
                if class_mask is None:
                    continue

                point_weights, point_rgb = self.infer_palette_points(palette_net, cam)
                palette_rgb = render(
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                    override_color=point_rgb,
                )["render"].clamp(0, 1)
                original_rgb = render(
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                )["render"].clamp(0, 1)
                final_rgb = torch.where(class_mask, palette_rgb, original_rgb)
                self.save_rgb_tensor(
                    final_rgb,
                    os.path.join(train_render_dir, f"train_{index:04d}.png"),
                )

                rendered_weights = render_n_channels(
                    point_weights,
                    cam,
                    self.gaussians,
                    self.pipe,
                    black_background,
                ).clamp(0, 1) * class_mask.float()
                for weight_index in range(interval):
                    cv2.imwrite(
                        os.path.join(
                            train_weight_dir,
                            f"train_{index:04d}_w{weight_index:02d}.png",
                        ),
                        np.round(
                            rendered_weights[weight_index].cpu().numpy() * 255.0
                        ).astype(np.uint8),
                    )

            video_cameras = self.get_video_cameras(n_frames=120)
            for index, cam in tqdm(
                    enumerate(video_cameras),
                    total=len(video_cameras),
                    desc=f"Class {class_id} video validation",
            ):
                class_mask = self.load_binary_mask(
                    os.path.join(video_mask_dir, f"video_mask_{index:04d}.png"),
                    cam,
                )
                if class_mask is None:
                    continue

                point_weights, point_rgb = self.infer_palette_points(palette_net, cam)
                palette_rgb = render(
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                    override_color=point_rgb,
                )["render"].clamp(0, 1)
                original_rgb = render(
                    cam,
                    self.gaussians,
                    self.pipe,
                    self.bg_color,
                )["render"].clamp(0, 1)
                final_rgb = torch.where(class_mask, palette_rgb, original_rgb)
                self.save_rgb_tensor(
                    final_rgb,
                    os.path.join(video_render_dir, f"video_{index:04d}.png"),
                )

                rendered_weights = render_n_channels(
                    point_weights,
                    cam,
                    self.gaussians,
                    self.pipe,
                    black_background,
                ).clamp(0, 1) * class_mask.float()
                for weight_index in range(interval):
                    cv2.imwrite(
                        os.path.join(
                            video_weight_dir,
                            f"video_{index:04d}_w{weight_index:02d}.png",
                        ),
                        np.round(
                            rendered_weights[weight_index].cpu().numpy() * 255.0
                        ).astype(np.uint8),
                    )

        print(f"-> Stage 5 completed for class {class_id}.")

    # ==================== STAGE 6 ====================

    def load_class_palette_net(self, class_id):
        class_root = self.get_class_root(class_id)
        checkpoint_path = os.path.join(class_root, "karf_palette.pth")
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Class-{class_id} checkpoint not found: {checkpoint_path}"
            )

        checkpoint_data = torch.load(checkpoint_path, map_location=self.device)
        palette_state = (
            checkpoint_data["palette"]
            if isinstance(checkpoint_data, dict) and "palette" in checkpoint_data
            else checkpoint_data
        )
        if "color" not in palette_state:
            raise KeyError(f"Checkpoint has no color parameter: {checkpoint_path}")

        interval = int(palette_state["color"].shape[0])
        class_args = copy.copy(self.args)
        class_args.interval = interval
        palette_net = PaletteKarf(
            class_args,
            self.geo_feat_dim,
            self.args.pos_pe,
            self.args.view_pe,
        ).to(self.device)
        palette_net.load_state_dict(palette_state, strict=True)

        palette_path = os.path.join(class_root, "stage6_recolor_palette.json")
        if not os.path.isfile(palette_path):
            default_colors = palette_net.color.detach().clamp(0, 1).cpu().numpy()
            with open(palette_path, "w", encoding="utf-8") as file:
                json.dump({"0": default_colors.tolist()}, file, indent=2)
            print(f"-> Created class-{class_id} Stage 6 palette: {palette_path}")

        with open(palette_path, "r", encoding="utf-8") as file:
            palette_data = json.load(file)
        custom_colors = np.asarray(
            palette_data.get("0", palette_data)
            if isinstance(palette_data, dict)
            else palette_data,
            dtype=np.float32,
        ).reshape(-1, 3)
        if custom_colors.max() > 1.0:
            custom_colors = custom_colors / 255.0
        custom_colors = np.clip(custom_colors, 0.0, 1.0)
        if custom_colors.shape != (interval, 3):
            raise ValueError(
                f"Class-{class_id} palette shape must be {(interval, 3)}, "
                f"but received {custom_colors.shape}."
            )

        with torch.no_grad():
            palette_net.color.copy_(
                torch.from_numpy(custom_colors).float().to(self.device)
            )
        palette_net.eval()

        color_dir = os.path.join(class_root, "stage6_colors")
        os.makedirs(color_dir, exist_ok=True)
        for color_index, color in enumerate(custom_colors):
            color_image = np.full(
                (100, 100, 3),
                np.round(color * 255.0).astype(np.uint8),
                dtype=np.uint8,
            )
            cv2.imwrite(
                os.path.join(color_dir, f"color_{color_index:02d}.png"),
                cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR),
            )

        return palette_net

    def load_original_background_model(self):
        model_path = str(getattr(self.args, "orig_model_path", "")).strip()
        if not model_path:
            return None

        search_path = os.path.join(model_path, "point_cloud")
        if not os.path.isdir(search_path):
            print(f"-> Original background point-cloud directory not found: {search_path}")
            return None

        iterations = []
        for entry in os.listdir(search_path):
            match = re.fullmatch(r"iteration_(\d+)", entry)
            if match:
                iterations.append(int(match.group(1)))
        if not iterations:
            print(f"-> No original background iterations found in {search_path}")
            return None

        best_iteration = max(iterations)
        point_cloud_path = os.path.join(
            search_path,
            f"iteration_{best_iteration}",
            "point_cloud.ply",
        )
        original_gaussians = GaussianModel(sh_degree=self.gaussians.max_sh_degree)
        original_gaussians.load_ply(point_cloud_path)
        print(f"-> Loaded original background model: {point_cloud_path}")
        return original_gaussians

    def initialize_composite_images(self, cameras, gaussians, output_dir, prefix):
        os.makedirs(output_dir, exist_ok=True)
        with torch.no_grad():
            for index, cam in tqdm(
                    enumerate(cameras),
                    total=len(cameras),
                    desc=f"Initializing {prefix} composites",
            ):
                base_rgb = render(
                    cam,
                    gaussians,
                    self.pipe,
                    self.bg_color,
                )["render"].clamp(0, 1)
                self.save_rgb_tensor(
                    base_rgb,
                    os.path.join(output_dir, f"{prefix}_{index:04d}.png"),
                )

    def load_stage6_composite_mask(self, mask_path, cam, use_blur=False):
        """
        Load the Stage-6 compositing mask.

        use_blur=False:
            Return a boolean hard mask for exact torch.where compositing.

        use_blur=True:
            Return a float soft mask in [0, 1]. The mask is first slightly
            dilated and then Gaussian blurred, matching the effective logic
            of the later code while keeping the multi-class pipeline intact.
        """
        image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None

        image = cv2.resize(
            image,
            (cam.image_width, cam.image_height),
            interpolation=cv2.INTER_NEAREST,
        )

        # Normalize any grayscale mask into a clean binary source mask first.
        image = np.where(image > 127, 255, 0).astype(np.uint8)

        if not use_blur:
            return (
                torch.from_numpy(image)
                .float()
                .to(self.device)
                .unsqueeze(0)
                / 255.0
            ) > 0.5

        dilate_size = max(
            1,
            int(getattr(self.args, "stage6_dilate_kernel", 3)),
        )
        dilate_iterations = max(
            0,
            int(getattr(self.args, "stage6_dilate_iterations", 1)),
        )
        blur_size = max(
            1,
            int(getattr(self.args, "stage6_blur_kernel", 7)),
        )

        # OpenCV GaussianBlur requires a positive odd kernel size.
        if dilate_size % 2 == 0:
            dilate_size += 1
        if blur_size % 2 == 0:
            blur_size += 1

        if dilate_size > 1 and dilate_iterations > 0:
            dilate_kernel = np.ones(
                (dilate_size, dilate_size),
                dtype=np.uint8,
            )
            image = cv2.dilate(
                image,
                dilate_kernel,
                iterations=dilate_iterations,
            )

        # A (1, 1) kernel does not blur anything. The default is therefore
        # deliberately set to 7 so blur and no-blur produce visible differences.
        if blur_size > 1:
            image = cv2.GaussianBlur(
                image,
                (blur_size, blur_size),
                0,
            )

        return (
            torch.from_numpy(image)
            .float()
            .to(self.device)
            .unsqueeze(0)
            .div(255.0)
            .clamp(0.0, 1.0)
        )

    def apply_class_to_composites(
            self,
            class_id,
            palette_net,
            cameras,
            mask_dir,
            mask_prefix,
            output_directories,
            output_prefix,
            use_blur=False,
    ):
        composite_mode = "soft-mask blur" if use_blur else "hard-mask"

        with torch.no_grad():
            for index, cam in tqdm(
                    enumerate(cameras),
                    total=len(cameras),
                    desc=(
                        f"Applying class {class_id} to {output_prefix} "
                        f"({composite_mode})"
                    ),
            ):
                mask_path = os.path.join(
                    mask_dir,
                    f"{mask_prefix}_{index:04d}.png",
                )
                class_mask = self.load_stage6_composite_mask(
                    mask_path,
                    cam,
                    use_blur=use_blur,
                )

                if class_mask is None:
                    continue

                if use_blur:
                    if float(class_mask.max().item()) <= 0.0:
                        continue
                elif not bool(class_mask.any().item()):
                    continue

                class_rgb = self.render_palette_rgb(palette_net, cam)

                for output_directory in output_directories:
                    output_path = os.path.join(
                        output_directory,
                        f"{output_prefix}_{index:04d}.png",
                    )
                    current_rgb = self.load_rgb_tensor(output_path, cam)

                    if use_blur:
                        # Soft alpha compositing gives a feathered transition.
                        # class_mask has shape [1, H, W] and broadcasts to RGB.
                        final_rgb = (
                            class_mask * class_rgb
                            + (1.0 - class_mask) * current_rgb
                        )
                    else:
                        # Preserve the original exact, hard-boundary behavior.
                        final_rgb = torch.where(
                            class_mask,
                            class_rgb,
                            current_rgb,
                        )

                    self.save_rgb_tensor(final_rgb, output_path)

    def stage6_multiclass_recoloring(self, use_blur=False):
        mode_name = "blurred soft-mask" if use_blur else "hard-mask"
        print(
            f"\n>> [Stage 6] Multi-class independent recoloring "
            f"({mode_name}) in {self.out_base}..."
        )

        class_ids = self.get_foreground_class_ids()
        if not class_ids:
            raise RuntimeError("No foreground semantic classes are available.")

        # Keep blur and no-blur results in separate folders so one run does not
        # overwrite the other and the visual difference can be compared directly.
        output_folder = (
            "stage6_multiclass_blur"
            if use_blur
            else "stage6_multiclass"
        )
        output_root = os.path.join(self.out_base, output_folder)
        train_style_dir = os.path.join(
            output_root,
            "train_StyleBG_StyleFG",
        )
        video_style_dir = os.path.join(
            output_root,
            "video_StyleBG_StyleFG",
        )
        video_cameras = self.get_video_cameras(n_frames=120)

        self.initialize_composite_images(
            self.train_cameras,
            self.gaussians,
            train_style_dir,
            "train",
        )
        self.initialize_composite_images(
            video_cameras,
            self.gaussians,
            video_style_dir,
            "video",
        )

        original_gaussians = self.load_original_background_model()
        train_output_directories = [train_style_dir]
        video_output_directories = [video_style_dir]

        if original_gaussians is not None:
            train_original_dir = os.path.join(
                output_root,
                "train_OrigBG_StyleFG",
            )
            video_original_dir = os.path.join(
                output_root,
                "video_OrigBG_StyleFG",
            )
            self.initialize_composite_images(
                self.train_cameras,
                original_gaussians,
                train_original_dir,
                "train",
            )
            self.initialize_composite_images(
                video_cameras,
                original_gaussians,
                video_original_dir,
                "video",
            )
            train_output_directories.append(train_original_dir)
            video_output_directories.append(video_original_dir)

        if use_blur:
            print(
                "-> Stage-6 blur settings: "
                f"dilate={getattr(self.args, 'stage6_dilate_kernel', 3)}x"
                f"{getattr(self.args, 'stage6_dilate_kernel', 3)}, "
                f"iterations={getattr(self.args, 'stage6_dilate_iterations', 1)}, "
                f"Gaussian blur={getattr(self.args, 'stage6_blur_kernel', 7)}x"
                f"{getattr(self.args, 'stage6_blur_kernel', 7)}."
            )

        for class_id in class_ids:
            print(f"\n-> Loading and applying semantic class {class_id}...")
            palette_net = self.load_class_palette_net(class_id)
            class_root = self.get_class_root(class_id)

            self.apply_class_to_composites(
                class_id=class_id,
                palette_net=palette_net,
                cameras=self.train_cameras,
                mask_dir=os.path.join(class_root, "stage3_train_mask"),
                mask_prefix="mask",
                output_directories=train_output_directories,
                output_prefix="train",
                use_blur=use_blur,
            )
            self.apply_class_to_composites(
                class_id=class_id,
                palette_net=palette_net,
                cameras=video_cameras,
                mask_dir=os.path.join(class_root, "stage3_video_mask"),
                mask_prefix="video_mask",
                output_directories=video_output_directories,
                output_prefix="video",
                use_blur=use_blur,
            )

            del palette_net
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(
            f"-> Stage 6 multi-class {mode_name} results saved to: "
            f"{output_root}"
        )

    def stage6_advanced_recoloring(self):
        """Stage 6 without blur: binary mask + torch.where."""
        return self.stage6_multiclass_recoloring(use_blur=False)

    def stage6_advanced_recoloring_blur(self):
        """Stage 6 with blur: dilation + Gaussian soft mask + alpha blending."""
        return self.stage6_multiclass_recoloring(use_blur=True)

    def stage7_reference_transfer(self):
        """
        Transfer colors from one edited reference image to one semantic class.
        The selected class is controlled by --reference_class_id.
        """
        reference_class_id = int(getattr(self.args, "reference_class_id", 1))
        available_class_ids = list(
            range(1, int(self.load_class_info()["num_classes"]))
        )
        if reference_class_id not in available_class_ids:
            raise ValueError(
                f"reference_class_id must be one of {available_class_ids}, "
                f"but received {reference_class_id}."
            )
        reference_class_root = self.get_class_root(reference_class_id)
        print(
            f"\n>> [Stage 7] 高精度参考图颜色迁移 "
            f"(鲁棒颜色映射 + Oklab 调色板优化) into {self.out_base}..."
        )

        # ============================================================

        # ============================================================
        use_stage3_mask_intersection = True
        erode_kernel_size = 5

        poly_ridge = 2e-3
        poly_irls_steps = 6
        poly_max_samples = 150000

        lightness_stat_strength = 0.20
        chroma_stat_strength = 0.85
        direct_lightness_blend = 0.05  # change if lightness too high！！！
        direct_chroma_blend = 0.20

        palette_init_prior = 2e-3

        optimize_steps = 900
        optimize_lr = 3e-2
        max_opt_pixels = 180000
        early_stop_patience = 140

        loss_rgb_weight = 1.00
        loss_chroma_weight = 2.80
        loss_lightness_weight = 0.35
        loss_stats_weight = 0.55
        loss_init_prior_weight = 0.002
        loss_old_prior_weight = 0.0002

        min_weight_sum = 1e-4
        save_debug_images = True
        random_seed = 2026

        rng = np.random.default_rng(random_seed)

        # ============================================================

        # ============================================================
        def _read_rgb01(path):
            image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise RuntimeError(f"无法读取图像: {path}")
            return (
                    cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                    .astype(np.float32)
                    / 255.0
            )

        def _camera_original_rgb01(camera):
            if not hasattr(camera, "original_image") or camera.original_image is None:
                return None

            image = camera.original_image.detach().float().cpu()

            if image.ndim == 4:
                image = image[0]

            if image.ndim != 3:
                raise RuntimeError(
                    f"cam.original_image 维度异常: {tuple(image.shape)}"
                )

            if image.shape[0] in (3, 4):
                image = image[:3].permute(1, 2, 0)
            elif image.shape[-1] in (3, 4):
                image = image[..., :3]
            else:
                raise RuntimeError(
                    f"cam.original_image 通道维度无法识别: {tuple(image.shape)}"
                )

            image_np = image.numpy()
            if image_np.max() > 1.0:
                image_np = image_np / 255.0

            return np.clip(image_np, 0.0, 1.0).astype(np.float32)

        def _resize_rgb(image_rgb, width, height):
            if image_rgb.shape[1] == width and image_rgb.shape[0] == height:
                return image_rgb.astype(np.float32)
            return cv2.resize(
                image_rgb,
                (width, height),
                interpolation=cv2.INTER_AREA
                if image_rgb.shape[1] > width or image_rgb.shape[0] > height
                else cv2.INTER_LINEAR,
            ).astype(np.float32)

        def _poly_features_np(rgb):
            rgb = np.asarray(rgb, dtype=np.float64)
            r = rgb[..., 0]
            g = rgb[..., 1]
            b = rgb[..., 2]
            return np.stack(
                [
                    np.ones_like(r),
                    r, g, b,
                    r * r, g * g, b * b,
                    r * g, r * b, g * b,
                ],
                axis=-1,
            )

        def _fit_robust_polynomial_map(
                source_rgb,
                reference_rgb,
                fit_mask,
                pixel_confidence,
        ):
            source_pixels = source_rgb[fit_mask].astype(np.float64)
            reference_pixels = reference_rgb[fit_mask].astype(np.float64)
            base_weights = pixel_confidence[fit_mask].astype(np.float64)

            finite = (
                    np.all(np.isfinite(source_pixels), axis=1)
                    & np.all(np.isfinite(reference_pixels), axis=1)
                    & np.isfinite(base_weights)
                    & (base_weights > 0)
            )
            source_pixels = source_pixels[finite]
            reference_pixels = reference_pixels[finite]
            base_weights = base_weights[finite]

            if source_pixels.shape[0] < 100:
                raise RuntimeError("用于拟合颜色映射的有效像素过少。")

            if source_pixels.shape[0] > poly_max_samples:
                probability = base_weights / np.sum(base_weights)
                indices = rng.choice(
                    source_pixels.shape[0],
                    size=poly_max_samples,
                    replace=False,
                    p=probability,
                )
                source_pixels = source_pixels[indices]
                reference_pixels = reference_pixels[indices]
                base_weights = base_weights[indices]

            features = _poly_features_np(source_pixels)

            identity_beta = np.zeros((10, 3), dtype=np.float64)
            identity_beta[1, 0] = 1.0
            identity_beta[2, 1] = 1.0
            identity_beta[3, 2] = 1.0

            robust_weights = np.ones_like(base_weights)
            beta = identity_beta.copy()
            eye = np.eye(features.shape[1], dtype=np.float64)

            regularizer = eye.copy()
            regularizer[0, 0] = 0.25
            regularizer[4:, 4:] *= 2.0

            for _ in range(poly_irls_steps):
                total_weights = np.clip(
                    base_weights * robust_weights,
                    1e-8,
                    None,
                )
                sqrt_weights = np.sqrt(total_weights)[:, None]

                x_weighted = features * sqrt_weights
                y_weighted = reference_pixels * sqrt_weights

                lhs = (
                        x_weighted.T @ x_weighted
                        + poly_ridge * regularizer
                )
                rhs = (
                        x_weighted.T @ y_weighted
                        + poly_ridge * regularizer @ identity_beta
                )

                try:
                    beta = np.linalg.solve(lhs, rhs)
                except np.linalg.LinAlgError:
                    beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

                prediction = features @ beta
                residual = np.sqrt(
                    np.mean((prediction - reference_pixels) ** 2, axis=1)
                )

                median_residual = np.median(residual)
                mad = (
                        1.4826
                        * np.median(np.abs(residual - median_residual))
                        + 1e-8
                )
                huber_delta = max(0.012, 1.8 * mad)

                robust_weights = np.ones_like(residual)
                outlier = residual > huber_delta
                robust_weights[outlier] = (
                        huber_delta / (residual[outlier] + 1e-8)
                )

            return beta

        def _apply_polynomial_map(image_rgb, beta):
            height, width = image_rgb.shape[:2]
            mapped = (
                    _poly_features_np(image_rgb.reshape(-1, 3))
                    @ beta
            ).reshape(height, width, 3)
            return np.clip(mapped, 0.0, 1.0).astype(np.float32)

        def _srgb_to_linear_np(rgb):
            rgb = np.clip(rgb, 0.0, 1.0).astype(np.float64)
            return np.where(
                rgb <= 0.04045,
                rgb / 12.92,
                ((rgb + 0.055) / 1.055) ** 2.4,
            )

        def _linear_to_srgb_np(rgb_linear):
            rgb_linear = np.clip(rgb_linear, 0.0, None)
            rgb = np.where(
                rgb_linear <= 0.0031308,
                12.92 * rgb_linear,
                1.055 * np.power(rgb_linear, 1.0 / 2.4) - 0.055,
            )
            return np.clip(rgb, 0.0, 1.0)

        def _rgb_to_oklab_np(rgb):
            rgb_linear = _srgb_to_linear_np(rgb)

            matrix_1 = np.array(
                [
                    [0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005],
                ],
                dtype=np.float64,
            )
            matrix_2 = np.array(
                [
                    [0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660],
                ],
                dtype=np.float64,
            )

            lms = rgb_linear @ matrix_1.T
            lms_root = np.cbrt(np.clip(lms, 0.0, None))
            return lms_root @ matrix_2.T

        def _oklab_to_rgb_np(lab):
            lab = np.asarray(lab, dtype=np.float64)

            matrix_2_inverse = np.array(
                [
                    [1.0, 0.3963377774, 0.2158037573],
                    [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480],
                ],
                dtype=np.float64,
            )
            matrix_1_inverse = np.array(
                [
                    [4.0767416621, -3.3077115913, 0.2309699292],
                    [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010],
                ],
                dtype=np.float64,
            )

            lms_root = lab @ matrix_2_inverse.T
            lms = lms_root ** 3
            rgb_linear = lms @ matrix_1_inverse.T
            return _linear_to_srgb_np(rgb_linear).astype(np.float32)

        def _calibrate_target_in_oklab(
                target_rgb,
                reference_rgb,
                fit_mask,
        ):
            target_lab = _rgb_to_oklab_np(target_rgb)
            reference_lab = _rgb_to_oklab_np(reference_rgb)

            target_pixels = target_lab[fit_mask]
            reference_pixels = reference_lab[fit_mask]

            target_mean = target_pixels.mean(axis=0)
            reference_mean = reference_pixels.mean(axis=0)
            target_std = target_pixels.std(axis=0) + 1e-6
            reference_std = reference_pixels.std(axis=0) + 1e-6

            strengths = np.array(
                [
                    lightness_stat_strength,
                    chroma_stat_strength,
                    chroma_stat_strength,
                ],
                dtype=np.float64,
            )

            standardized = (
                    (target_lab - target_mean)
                    * (reference_std / target_std)
                    + reference_mean
            )
            calibrated = (
                    target_lab * (1.0 - strengths)
                    + standardized * strengths
            )

            calibrated[..., 0] = (
                    (1.0 - direct_lightness_blend) * calibrated[..., 0]
                    + direct_lightness_blend * reference_lab[..., 0]
            )
            calibrated[..., 1:3] = (
                    (1.0 - direct_chroma_blend) * calibrated[..., 1:3]
                    + direct_chroma_blend * reference_lab[..., 1:3]
            )

            calibrated[..., 0] = np.clip(calibrated[..., 0], 0.0, 1.0)
            return _oklab_to_rgb_np(calibrated)

        def _color_balance_weights(target_rgb, fit_mask, bins=7):
            target_pixels = np.clip(target_rgb[fit_mask], 0.0, 1.0)
            quantized = np.minimum(
                (target_pixels * bins).astype(np.int32),
                bins - 1,
            )
            bin_ids = (
                    quantized[:, 0] * bins * bins
                    + quantized[:, 1] * bins
                    + quantized[:, 2]
            )
            counts = np.bincount(
                bin_ids,
                minlength=bins ** 3,
            ).astype(np.float64)

            pixel_counts = counts[bin_ids]
            balance = 1.0 / np.sqrt(np.maximum(pixel_counts, 1.0))
            balance /= np.mean(balance)
            balance = np.clip(balance, 0.35, 4.0)

            full = np.ones(fit_mask.shape, dtype=np.float64)
            full[fit_mask] = balance
            return full

        def _solve_bounded_palette(
                weights,
                target,
                pixel_weights,
                old_palette,
        ):
            weights = weights.astype(np.float64)
            target = target.astype(np.float64)
            pixel_weights = pixel_weights.astype(np.float64)

            normalization = np.sqrt(
                np.sum(pixel_weights) + 1e-8
            )
            sqrt_weights = np.sqrt(pixel_weights)[:, None]

            a_data = weights * sqrt_weights / normalization
            identity = np.eye(weights.shape[1], dtype=np.float64)

            a_augmented = np.vstack(
                [
                    a_data,
                    np.sqrt(palette_init_prior) * identity,
                ]
            )

            palette = np.zeros_like(old_palette, dtype=np.float64)

            try:
                from scipy.optimize import lsq_linear

                for channel in range(3):
                    b_data = (
                            target[:, channel]
                            * sqrt_weights[:, 0]
                            / normalization
                    )
                    b_augmented = np.concatenate(
                        [
                            b_data,
                            np.sqrt(palette_init_prior)
                            * old_palette[:, channel],
                        ]
                    )

                    result = lsq_linear(
                        a_augmented,
                        b_augmented,
                        bounds=(0.0, 1.0),
                        method="trf",
                        lsmr_tol="auto",
                        max_iter=500,
                    )
                    if not result.success:
                        raise RuntimeError(result.message)
                    palette[:, channel] = result.x

            except Exception as error:
                print(
                    f"⚠ 有界最小二乘不可用，退回 Ridge+clip: {error}"
                )
                for channel in range(3):
                    b_data = (
                            target[:, channel]
                            * sqrt_weights[:, 0]
                            / normalization
                    )
                    b_augmented = np.concatenate(
                        [
                            b_data,
                            np.sqrt(palette_init_prior)
                            * old_palette[:, channel],
                        ]
                    )
                    palette[:, channel] = np.clip(
                        np.linalg.lstsq(
                            a_augmented,
                            b_augmented,
                            rcond=None,
                        )[0],
                        0.0,
                        1.0,
                    )

            return palette

        def _torch_srgb_to_oklab(rgb):
            rgb = torch.clamp(rgb, 0.0, 1.0)
            rgb_linear = torch.where(
                rgb <= 0.04045,
                rgb / 12.92,
                torch.pow(
                    torch.clamp((rgb + 0.055) / 1.055, min=0.0),
                    2.4,
                ),
            )

            r, g, b = rgb_linear.unbind(dim=-1)
            l_value = (
                    0.4122214708 * r
                    + 0.5363325363 * g
                    + 0.0514459929 * b
            )
            m_value = (
                    0.2119034982 * r
                    + 0.6806995451 * g
                    + 0.1073969566 * b
            )
            s_value = (
                    0.0883024619 * r
                    + 0.2817188376 * g
                    + 0.6299787005 * b
            )

            l_root = torch.pow(torch.clamp(l_value, min=1e-8), 1.0 / 3.0)
            m_root = torch.pow(torch.clamp(m_value, min=1e-8), 1.0 / 3.0)
            s_root = torch.pow(torch.clamp(s_value, min=1e-8), 1.0 / 3.0)

            lightness = (
                    0.2104542553 * l_root
                    + 0.7936177850 * m_root
                    - 0.0040720468 * s_root
            )
            a_value = (
                    1.9779984951 * l_root
                    - 2.4285922050 * m_root
                    + 0.4505937099 * s_root
            )
            b_value = (
                    0.0259040371 * l_root
                    + 0.7827717662 * m_root
                    - 0.8086757660 * s_root
            )

            return torch.stack(
                [lightness, a_value, b_value],
                dim=-1,
            )

        def _weighted_mean_std(values, weights):
            weights = weights / (weights.sum() + 1e-8)
            mean = torch.sum(values * weights[:, None], dim=0)
            variance = torch.sum(
                ((values - mean) ** 2) * weights[:, None],
                dim=0,
            )
            return mean, torch.sqrt(variance + 1e-8)

        def _save_rgb(path, image_rgb):
            image_uint8 = np.clip(
                np.round(np.clip(image_rgb, 0.0, 1.0) * 255.0),
                0,
                255,
            ).astype(np.uint8)
            cv2.imwrite(
                path,
                cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR),
            )

        # ============================================================

        # ============================================================
        ref_path = getattr(self.args, "ref_image", "")
        if not ref_path or not os.path.exists(ref_path):
            print(
                "❌ 错误: 请使用 --ref_image <图片路径> "
                "提供一张已调色参考图。"
            )
            return

        reference_highres = _read_rgb01(ref_path)
        ref_h, ref_w = reference_highres.shape[:2]

        nums = re.findall(r"\d+", os.path.basename(ref_path))
        if not nums:
            print(
                "❌ 错误: 参考图文件名必须包含视角 ID，"
                "例如 edited_0025.png。"
            )
            return

        view_idx = int(nums[-1])
        if view_idx < 0 or view_idx >= len(self.train_cameras):
            print(
                f"❌ 错误: 视角 ID {view_idx} 超出范围 "
                f"[0, {len(self.train_cameras) - 1}]。"
            )
            return

        cam = self.train_cameras[view_idx]
        native_w = int(cam.image_width)
        native_h = int(cam.image_height)

        print(f"-> 1. 参考图对应视角: {view_idx:04d}")
        print(
            f"-> 参考图: {ref_w}x{ref_h} | "
            f"3DGS 原生分辨率: {native_w}x{native_h}"
        )

        # ============================================================

        # ============================================================
        source_ref_path = getattr(self.args, "source_ref_image", "")
        if source_ref_path:
            if not os.path.exists(source_ref_path):
                print(
                    f"❌ 错误: --source_ref_image 不存在: "
                    f"{source_ref_path}"
                )
                return
            source_highres = _read_rgb01(source_ref_path)
            print(f"-> 使用显式原图: {source_ref_path}")
        else:
            source_highres = _camera_original_rgb01(cam)
            if source_highres is None:
                print(
                    "❌ 错误: 没有 --source_ref_image，"
                    "cam.original_image 也不可用。"
                )
                return
            print("-> 使用 cam.original_image 作为调色前原图。")

        source_highres = _resize_rgb(source_highres, ref_w, ref_h)

        # ============================================================

        # ============================================================
        print("-> 2. 启动 SAM，选择需要颜色迁移的前景。")

        try:
            from segment_anything import sam_model_registry, SamPredictor
        except ImportError:
            print("❌ 错误: 找不到 segment_anything。")
            return

        sam_checkpoint = "./model/sam_vit_h.pth"
        if not os.path.exists(sam_checkpoint):
            print(f"❌ 错误: 找不到 {sam_checkpoint}")
            return

        reference_bgr_highres = cv2.cvtColor(
            np.round(reference_highres * 255.0).astype(np.uint8),
            cv2.COLOR_RGB2BGR,
        )

        sam_model = sam_model_registry["vit_h"](
            checkpoint=sam_checkpoint
        )
        sam_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        sam_model.to(device=sam_device)

        predictor = SamPredictor(sam_model)
        predictor.set_image(
            cv2.cvtColor(reference_bgr_highres, cv2.COLOR_BGR2RGB)
        )

        state = {
            "points": [],
            "labels": [],
            "locked": False,
            "selected_mask": None,
        }

        def mouse_click(event, x, y, flags, param):
            if state["locked"]:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                state["points"].append([x, y])
                state["labels"].append(1)
            elif event == cv2.EVENT_RBUTTONDOWN:
                state["points"].append([x, y])
                state["labels"].append(0)

        window_name = "SAM Mask Extraction - Foreground"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            window_name,
            min(ref_w * 2, 1800),
            min(ref_h * 2, 1200),
        )
        cv2.setMouseCallback(window_name, mouse_click)

        print(
            "\n左键=前景 | 右键=背景 | w=预测 | "
            "a/d=切换 | s=保存 | 空格=清空 | q=撤销 | ESC=退出"
        )

        while True:
            display = reference_bgr_highres.copy()
            for point, label in zip(state["points"], state["labels"]):
                point_color = (
                    (0, 255, 0) if label == 1 else (0, 0, 255)
                )
                cv2.circle(display, tuple(point), 5, point_color, -1)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("w") and state["points"]:
                state["locked"] = True
                masks, scores, _ = predictor.predict(
                    point_coords=np.asarray(
                        state["points"], dtype=np.float32
                    ),
                    point_labels=np.asarray(
                        state["labels"], dtype=np.int32
                    ),
                    multimask_output=True,
                )
                mask_idx = int(np.argmax(scores))

                while True:
                    mask_candidate = masks[mask_idx].astype(bool)
                    overlay = np.zeros_like(reference_bgr_highres)
                    overlay[mask_candidate] = (0, 255, 0)
                    preview = cv2.addWeighted(
                        reference_bgr_highres,
                        0.65,
                        overlay,
                        0.35,
                        0.0,
                    )
                    cv2.putText(
                        preview,
                        f"Mask {mask_idx}/{len(masks) - 1} | s=Save | a/d=Switch",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imshow(window_name, preview)
                    sub_key = cv2.waitKey(0) & 0xFF

                    if sub_key == ord("a"):
                        mask_idx = (mask_idx - 1) % len(masks)
                    elif sub_key == ord("d"):
                        mask_idx = (mask_idx + 1) % len(masks)
                    elif sub_key == ord("s"):
                        state["selected_mask"] = mask_candidate.copy()
                        print("   [成功] 已保存 SAM 掩码。")
                        break
                    elif sub_key == ord(" "):
                        state["points"] = []
                        state["labels"] = []
                        state["locked"] = False
                        break
                    elif sub_key == 27:
                        break

                if state["selected_mask"] is not None:
                    break

            elif key == ord(" "):
                state["points"] = []
                state["labels"] = []
                state["locked"] = False
            elif key == ord("q") and state["points"]:
                state["points"].pop()
                state["labels"].pop()
            elif key == 27:
                break

        cv2.destroyWindow(window_name)
        selected_mask_highres = state["selected_mask"]

        del predictor
        del sam_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ============================================================

        # ============================================================
        palette_path = os.path.join(
            reference_class_root,
            "karf_palette.pth",
        )
        if not os.path.exists(palette_path):
            print(f"❌ 错误: 找不到 {palette_path}")
            return

        checkpoint_data = torch.load(
            palette_path,
            map_location=self.device,
        )
        palette_state = (
            checkpoint_data["palette"]
            if isinstance(checkpoint_data, dict)
               and "palette" in checkpoint_data
            else checkpoint_data
        )

        if isinstance(palette_state, dict) and "color" in palette_state:
            self.args.interval = int(palette_state["color"].shape[0])

        self.palette_net = PaletteKarf(
            self.args,
            self.geo_feat_dim,
            self.args.pos_pe,
            self.args.view_pe,
        ).to(self.device)
        self.palette_net.load_state_dict(palette_state, strict=True)
        self.palette_net.eval()

        old_palette = (
            self.palette_net.color.detach()
                .clamp(0.0, 1.0)
                .cpu()
                .numpy()
                .astype(np.float64)
        )

        print(
            f"-> 3. 已加载 Stage 5 网络，颜色数量 K={self.args.interval}"
        )

        with torch.no_grad():
            x_embed, d_embed = self.get_kan_inputs(cam)
            weight_chunks = []
            rgb_chunks = []
            chunk_size = 2 ** 19

            for start in range(0, x_embed.shape[0], chunk_size):
                end = start + chunk_size
                weight_chunk, rgb_chunk = self.palette_net(
                    x_embed[start:end],
                    self.geo_feat[start:end],
                    d_embed[start:end],
                )
                weight_chunks.append(weight_chunk)
                rgb_chunks.append(rgb_chunk)

            point_weights = torch.cat(weight_chunks, dim=0)
            point_rgb = torch.cat(rgb_chunks, dim=0)

            black_rgb = torch.zeros(
                3,
                dtype=torch.float32,
                device=self.device,
            )

            rendered_weights = render_n_channels(
                point_weights,
                cam,
                self.gaussians,
                self.pipe,
                black_rgb,
            ).clamp(0.0, 1.0)

            actual_base_render = render(
                cam,
                self.gaussians,
                self.pipe,
                self.bg_color,
                override_color=point_rgb,
            )["render"].clamp(0.0, 1.0)

        weights_full = (
            rendered_weights.permute(1, 2, 0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
        )
        actual_base_rgb = (
            actual_base_render.permute(1, 2, 0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
        )

        if weights_full.shape[-1] != self.args.interval:
            print(
                f"❌ 权重通道错误: {weights_full.shape[-1]} "
                f"!= {self.args.interval}"
            )
            return

        linear_base_rgb = np.einsum(
            "hwk,kc->hwc",
            weights_full,
            old_palette,
        )
        linear_base_rgb = np.clip(
            linear_base_rgb,
            0.0,
            1.0,
        ).astype(np.float32)

        reference_rgb = _resize_rgb(
            reference_highres,
            native_w,
            native_h,
        )
        source_rgb = _resize_rgb(
            source_highres,
            native_w,
            native_h,
        )

        # ============================================================

        # ============================================================
        stage3_mask = None
        stage3_mask_path = os.path.join(
            reference_class_root,
            "stage3_train_mask",
            f"mask_{view_idx:04d}.png",
        )
        if os.path.exists(stage3_mask_path):
            stage3_mask_image = cv2.imread(
                stage3_mask_path,
                cv2.IMREAD_GRAYSCALE,
            )
            if stage3_mask_image is not None:
                stage3_mask = (
                        cv2.resize(
                            stage3_mask_image,
                            (native_w, native_h),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 127
                )

        if selected_mask_highres is None:
            if stage3_mask is None:
                print(
                    "❌ 没有 SAM 掩码，也没有 Stage 3 掩码。"
                )
                return
            selected_mask = stage3_mask.copy()
            print("-> SAM 未保存，退回 Stage 3 掩码。")
        else:
            selected_mask = (
                    cv2.resize(
                        selected_mask_highres.astype(np.uint8),
                        (native_w, native_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
            )

        safe_mask = selected_mask.copy()

        if (
                use_stage3_mask_intersection
                and stage3_mask is not None
        ):
            safe_mask &= stage3_mask

        if erode_kernel_size > 0:
            kernel_size = int(erode_kernel_size)
            if kernel_size % 2 == 0:
                kernel_size += 1
            safe_mask = (
                    cv2.erode(
                        safe_mask.astype(np.uint8),
                        np.ones(
                            (kernel_size, kernel_size),
                            dtype=np.uint8,
                        ),
                        iterations=1,
                    )
                    > 0
            )

        weight_sum = np.sum(weights_full, axis=-1)
        safe_mask &= (
                np.isfinite(weight_sum)
                & (weight_sum > min_weight_sum)
        )

        minimum_pixels = max(500, self.args.interval * 100)
        if int(safe_mask.sum()) < minimum_pixels:
            print(
                "⚠ 安全掩码像素过少，取消腐蚀后重试。"
            )
            safe_mask = selected_mask.copy()
            if (
                    use_stage3_mask_intersection
                    and stage3_mask is not None
            ):
                safe_mask &= stage3_mask
            safe_mask &= weight_sum > min_weight_sum

        if int(safe_mask.sum()) < minimum_pixels:
            print(
                f"❌ 有效像素过少: {int(safe_mask.sum())}"
            )
            return

        distance = cv2.distanceTransform(
            safe_mask.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        distance_values = distance[safe_mask]
        distance_scale = (
            np.percentile(distance_values, 85)
            if distance_values.size > 0
            else 1.0
        )
        distance_confidence = np.clip(
            distance / max(distance_scale, 1e-6),
            0.15,
            1.0,
        )

        coverage_scale = np.percentile(
            weight_sum[safe_mask],
            95,
        )
        coverage_confidence = np.clip(
            weight_sum / max(coverage_scale, 1e-6),
            0.10,
            1.0,
        )

        base_confidence = (
                distance_confidence * coverage_confidence
        )
        base_confidence[~safe_mask] = 0.0

        print(
            f"-> 4. 最终安全前景像素: {int(safe_mask.sum())}"
        )

        # ============================================================

        # ============================================================
        print(
            "-> 5. 拟合原图到编辑参考图的鲁棒二次颜色映射。"
        )
        color_map_beta = _fit_robust_polynomial_map(
            source_rgb,
            reference_rgb,
            safe_mask,
            base_confidence,
        )

        target_rgb = _apply_polynomial_map(
            linear_base_rgb,
            color_map_beta,
        )

        target_rgb = _calibrate_target_in_oklab(
            target_rgb,
            reference_rgb,
            safe_mask,
        )
        target_rgb[~safe_mask] = linear_base_rgb[~safe_mask]

        color_balance = _color_balance_weights(
            target_rgb,
            safe_mask,
            bins=7,
        )
        pixel_confidence = (
                base_confidence * color_balance
        )
        pixel_confidence[~safe_mask] = 0.0

        # ============================================================

        # ============================================================
        weights_masked = weights_full[safe_mask]
        target_masked = target_rgb[safe_mask]
        confidence_masked = pixel_confidence[safe_mask]

        finite_rows = (
                np.all(np.isfinite(weights_masked), axis=1)
                & np.all(np.isfinite(target_masked), axis=1)
                & np.isfinite(confidence_masked)
                & (confidence_masked > 0)
        )
        weights_masked = weights_masked[finite_rows]
        target_masked = target_masked[finite_rows]
        confidence_masked = confidence_masked[finite_rows]

        print("-> 6. 使用有界最小二乘初始化新调色板。")
        initial_palette = _solve_bounded_palette(
            weights_masked,
            target_masked,
            confidence_masked,
            old_palette,
        )

        # ============================================================

        # ============================================================
        if weights_masked.shape[0] > max_opt_pixels:
            probability = (
                    confidence_masked / confidence_masked.sum()
            )
            selected_indices = rng.choice(
                weights_masked.shape[0],
                size=max_opt_pixels,
                replace=False,
                p=probability,
            )
        else:
            selected_indices = np.arange(
                weights_masked.shape[0]
            )

        weights_opt = torch.from_numpy(
            weights_masked[selected_indices].astype(np.float32)
        ).to(self.device)
        target_opt = torch.from_numpy(
            target_masked[selected_indices].astype(np.float32)
        ).to(self.device)
        confidence_opt = torch.from_numpy(
            confidence_masked[selected_indices].astype(np.float32)
        ).to(self.device)

        confidence_opt = (
                confidence_opt
                / (confidence_opt.mean() + 1e-8)
        )
        target_oklab = _torch_srgb_to_oklab(target_opt).detach()

        palette_parameter = nn.Parameter(
            torch.from_numpy(
                initial_palette.astype(np.float32)
            ).to(self.device)
        )

        optimizer = torch.optim.Adam(
            [palette_parameter],
            lr=optimize_lr,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=optimize_steps,
            eta_min=optimize_lr * 0.05,
        )

        initial_palette_tensor = torch.from_numpy(
            initial_palette.astype(np.float32)
        ).to(self.device)
        old_palette_tensor = torch.from_numpy(
            old_palette.astype(np.float32)
        ).to(self.device)

        best_loss = float("inf")
        best_palette = initial_palette.copy()
        no_improvement = 0

        print(
            "-> 7. 固定空间权重，在 Oklab 中精修调色板。"
        )

        for step in range(optimize_steps):
            optimizer.zero_grad(set_to_none=True)

            palette_current = torch.clamp(
                palette_parameter,
                0.0,
                1.0,
            )
            predicted_rgb = weights_opt @ palette_current
            predicted_rgb = torch.clamp(
                predicted_rgb,
                0.0,
                1.0,
            )

            pixel_weight = confidence_opt
            weight_denominator = pixel_weight.sum() + 1e-8

            rgb_difference = predicted_rgb - target_opt
            rgb_charbonnier = torch.sqrt(
                rgb_difference * rgb_difference + 1e-6
            ).mean(dim=-1)
            rgb_loss = (
                               rgb_charbonnier * pixel_weight
                       ).sum() / weight_denominator

            predicted_oklab = _torch_srgb_to_oklab(
                predicted_rgb
            )
            lightness_error = torch.abs(
                predicted_oklab[:, 0]
                - target_oklab[:, 0]
            )
            lightness_loss = (
                                     lightness_error * pixel_weight
                             ).sum() / weight_denominator

            chroma_error = torch.sqrt(
                torch.sum(
                    (
                            predicted_oklab[:, 1:3]
                            - target_oklab[:, 1:3]
                    )
                    ** 2,
                    dim=-1,
                )
                + 1e-8
            )
            chroma_loss = (
                                  chroma_error * pixel_weight
                          ).sum() / weight_denominator

            predicted_mean, predicted_std = _weighted_mean_std(
                predicted_oklab,
                pixel_weight,
            )
            target_mean, target_std = _weighted_mean_std(
                target_oklab,
                pixel_weight,
            )

            stats_loss = (
                    0.25
                    * torch.mean(
                torch.abs(
                    predicted_mean[0:1]
                    - target_mean[0:1]
                )
            )
                    + 0.25
                    * torch.mean(
                torch.abs(
                    predicted_std[0:1]
                    - target_std[0:1]
                )
            )
                    + torch.mean(
                torch.abs(
                    predicted_mean[1:3]
                    - target_mean[1:3]
                )
            )
                    + torch.mean(
                torch.abs(
                    predicted_std[1:3]
                    - target_std[1:3]
                )
            )
            )

            init_prior_loss = torch.mean(
                (
                        palette_current
                        - initial_palette_tensor
                )
                ** 2
            )
            old_prior_loss = torch.mean(
                (
                        palette_current
                        - old_palette_tensor
                )
                ** 2
            )

            total_loss = (
                    loss_rgb_weight * rgb_loss
                    + loss_chroma_weight * chroma_loss
                    + loss_lightness_weight * lightness_loss
                    + loss_stats_weight * stats_loss
                    + loss_init_prior_weight * init_prior_loss
                    + loss_old_prior_weight * old_prior_loss
            )

            total_loss.backward()
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                palette_parameter.clamp_(0.0, 1.0)

            current_loss = float(total_loss.item())
            if current_loss < best_loss - 1e-7:
                best_loss = current_loss
                best_palette = (
                    palette_parameter.detach()
                        .clamp(0.0, 1.0)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                )
                no_improvement = 0
            else:
                no_improvement += 1

            if step % 100 == 0 or step == optimize_steps - 1:
                print(
                    f"   Step {step:04d}/{optimize_steps} | "
                    f"Total={current_loss:.6f} | "
                    f"RGB={float(rgb_loss.item()):.6f} | "
                    f"Chroma={float(chroma_loss.item()):.6f} | "
                    f"L={float(lightness_loss.item()):.6f}"
                )

            if no_improvement >= early_stop_patience:
                print(
                    f"-> 提前停止于 Step {step}，"
                    f"最佳损失 {best_loss:.6f}"
                )
                break

        new_palette = np.clip(
            best_palette,
            0.0,
            1.0,
        )

        # ============================================================

        # ============================================================
        initial_prediction = np.einsum(
            "hwk,kc->hwc",
            weights_full,
            initial_palette,
        )
        final_prediction = np.einsum(
            "hwk,kc->hwc",
            weights_full,
            new_palette,
        )
        initial_prediction = np.clip(
            initial_prediction,
            0.0,
            1.0,
        )
        final_prediction = np.clip(
            final_prediction,
            0.0,
            1.0,
        )

        final_error = (
                final_prediction[safe_mask]
                - target_rgb[safe_mask]
        )
        final_mse = float(np.mean(final_error ** 2))
        final_rmse = float(np.sqrt(final_mse))
        final_mae = float(np.mean(np.abs(final_error)))

        reference_chroma = _rgb_to_oklab_np(
            reference_rgb[safe_mask]
        )[:, 1:3]
        final_chroma = _rgb_to_oklab_np(
            final_prediction[safe_mask]
        )[:, 1:3]
        chroma_rmse = float(
            np.sqrt(
                np.mean(
                    (final_chroma - reference_chroma) ** 2
                )
            )
        )

        print("\n-> 新调色板：")
        for index in range(self.args.interval):
            print(
                f"   Palette {index:02d}\n"
                f"      old  = {old_palette[index].tolist()}\n"
                f"      init = {initial_palette[index].tolist()}\n"
                f"      new  = {new_palette[index].tolist()}"
            )

        print("\n-> 固定权重下的拟合误差：")
        print(f"   Target RGB RMSE = {final_rmse:.8f}")
        print(f"   Target RGB MAE  = {final_mae:.8f}")
        print(
            f"   Reference chroma RMSE = {chroma_rmse:.8f}"
        )

        new_palette_path = os.path.join(
            reference_class_root,
            "stage6_recolor_palette.json",
        )
        with open(
                new_palette_path,
                "w",
                encoding="utf-8",
        ) as file:
            json.dump(
                {"0": new_palette.tolist()},
                file,
                indent=2,
            )
        print(f"-> ✅ 新调色板已保存: {new_palette_path}")

        colors_dir = os.path.join(
            reference_class_root,
            "stage7_colors",
        )
        os.makedirs(colors_dir, exist_ok=True)

        for index, color in enumerate(new_palette):
            old_uint8 = np.round(
                np.clip(old_palette[index], 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            init_uint8 = np.round(
                np.clip(initial_palette[index], 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            new_uint8 = np.round(
                np.clip(color, 0.0, 1.0) * 255.0
            ).astype(np.uint8)

            preview = np.zeros((100, 300, 3), dtype=np.uint8)
            preview[:, 0:100] = old_uint8[::-1]
            preview[:, 100:200] = init_uint8[::-1]
            preview[:, 200:300] = new_uint8[::-1]

            cv2.imwrite(
                os.path.join(
                    colors_dir,
                    f"palette_{index:02d}_old_init_new.png",
                ),
                preview,
            )

            single = np.zeros((100, 100, 3), dtype=np.uint8)
            single[:] = new_uint8[::-1]
            cv2.imwrite(
                os.path.join(
                    colors_dir,
                    f"color_{index:02d}.png",
                ),
                single,
            )

        if save_debug_images:
            debug_dir = os.path.join(
                reference_class_root,
                "stage7_debug_advanced",
            )
            os.makedirs(debug_dir, exist_ok=True)

            _save_rgb(
                os.path.join(debug_dir, "01_source.png"),
                source_rgb,
            )
            _save_rgb(
                os.path.join(debug_dir, "02_reference.png"),
                reference_rgb,
            )
            _save_rgb(
                os.path.join(debug_dir, "03_actual_base_render.png"),
                actual_base_rgb,
            )
            _save_rgb(
                os.path.join(debug_dir, "04_linear_base_WC.png"),
                linear_base_rgb,
            )
            _save_rgb(
                os.path.join(debug_dir, "05_model_compatible_target.png"),
                target_rgb,
            )
            _save_rgb(
                os.path.join(debug_dir, "06_initial_palette_prediction.png"),
                initial_prediction,
            )
            _save_rgb(
                os.path.join(debug_dir, "07_final_palette_prediction.png"),
                final_prediction,
            )

            cv2.imwrite(
                os.path.join(debug_dir, "08_selected_mask.png"),
                selected_mask.astype(np.uint8) * 255,
            )
            cv2.imwrite(
                os.path.join(debug_dir, "09_safe_mask.png"),
                safe_mask.astype(np.uint8) * 255,
            )

            absolute_error = np.mean(
                np.abs(final_prediction - target_rgb),
                axis=-1,
            )
            error_scale = np.percentile(
                absolute_error[safe_mask],
                95,
            )
            error_normalized = np.clip(
                absolute_error / max(error_scale, 1e-8),
                0.0,
                1.0,
            )
            error_heatmap = cv2.applyColorMap(
                np.round(error_normalized * 255.0).astype(np.uint8),
                cv2.COLORMAP_JET,
            )
            cv2.imwrite(
                os.path.join(debug_dir, "10_error_heatmap.png"),
                error_heatmap,
            )

            with open(
                    os.path.join(debug_dir, "metrics.json"),
                    "w",
                    encoding="utf-8",
            ) as file:
                json.dump(
                    {
                        "view_idx": view_idx,
                        "safe_pixels": int(safe_mask.sum()),
                        "best_optimization_loss": best_loss,
                        "target_rgb_mse": final_mse,
                        "target_rgb_rmse": final_rmse,
                        "target_rgb_mae": final_mae,
                        "reference_chroma_rmse": chroma_rmse,
                        "old_palette": old_palette.tolist(),
                        "initial_palette": initial_palette.tolist(),
                        "new_palette": new_palette.tolist(),
                        "color_map_beta": color_map_beta.tolist(),
                    },
                    file,
                    indent=2,
                )

            print(f"-> 调试结果已保存: {debug_dir}")

        # ============================================================

        # ============================================================
        print(
            "-> 8. 自动触发 Stage 6，使用新调色板重渲染。"
        )
        # self.stage6_advanced_recoloring_blur()
        self.stage6_advanced_recoloring()


if __name__ == "__main__":
    parser = ArgumentParser(description="KaRF on 3DGS multi-class pipeline")
    lp = ModelParams(parser)
    parser.add_argument("--netwidth", type=int, default=64)
    parser.add_argument("--interval", type=int, default=6)
    parser.add_argument("--num_seman_class", type=int, default=2)
    parser.add_argument(
        "--orig_model_path",
        type=str,
        default="",
        help="Path to the original unstylized 3DGS model used as an optional background.",
    )
    parser.add_argument(
        "--ref_image",
        type=str,
        default="",
        help="Path to the reference image used by Stage 7.",
    )
    parser.add_argument(
        "--source_ref_image",
        type=str,
        default="",
        help="Optional unedited source image paired with the Stage 7 reference image.",
    )
    parser.add_argument(
        "--reference_class_id",
        type=int,
        default=1,
        help="Foreground semantic class modified by Stage 7.",
    )
    parser.add_argument(
        "--class_ids",
        type=str,
        default="",
        help="Comma-separated foreground class IDs. Empty means all foreground classes.",
    )
    parser.add_argument(
        "--stage1_num_views",
        type=int,
        default=1,
        help="Number of distributed views manually annotated in Stages 1-2.",
    )
    parser.add_argument(
        "--stage2_use_grabcut",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use GrabCut edge snapping after SAM prediction (1=yes, 0=no).",
    )
    parser.add_argument(
        "--stage2_grabcut_iterations",
        type=int,
        default=3,
        help="GrabCut iterations used for Stage 2 edge refinement.",
    )
    parser.add_argument(
        "--stage2_cleanup_kernel",
        type=int,
        default=3,
        help="Odd morphology kernel used to clean Stage 2 masks.",
    )
    parser.add_argument(
        "--stage2_min_component_area",
        type=int,
        default=64,
        help="Remove disconnected Stage 2 components smaller than this area.",
    )
    parser.add_argument(
        "--semantic_ignore_boundary",
        type=int,
        default=5,
        help="Width of uncertain Stage 2 boundaries ignored by Stage 3 loss.",
    )
    parser.add_argument(
        "--semantic_dice_weight",
        type=float,
        default=0.5,
        help="Weight of multi-class Dice loss in Stage 3.",
    )
    parser.add_argument(
        "--semantic_epochs",
        type=int,
        default=100,
        help="Number of Stage 3 semantic training epochs.",
    )
    parser.add_argument(
        "--palette_epochs",
        type=int,
        default=400,
        help="Number of Stage 5 palette training epochs per semantic class.",
    )
    parser.add_argument(
        "--stage6_dilate_kernel",
        type=int,
        default=3,
        help=(
            "Odd dilation-kernel size for Stage-6 blur mode. "
            "Use 1 to disable dilation."
        ),
    )
    parser.add_argument(
        "--stage6_dilate_iterations",
        type=int,
        default=1,
        help="Dilation iterations for Stage-6 blur mode. Use 0 to disable.",
    )
    parser.add_argument(
        "--stage6_blur_kernel",
        type=int,
        default=7,
        help=(
            "Odd Gaussian-blur kernel size for Stage-6 blur mode. "
            "Use 1 to disable Gaussian blur."
        ),
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        help=(
            "Stage to run: 1, 2, 3, 4, 5, 6, 6_blur, 7, or all."
        ),
    )

    args = get_combined_args(parser)
    pipeline = KaRFPipeline(args, lp)
    run_all = args.stage == "all"

    if run_all or args.stage == "1":
        pipeline.stage1_render_refs()
    if run_all or args.stage == "2":
        pipeline.stage2_interactive_segmentation()
    if run_all or args.stage == "3":
        pipeline.stage3_train_seman()
    if run_all or args.stage == "4":
        for semantic_class_id in pipeline.get_foreground_class_ids():
            pipeline.stage4_extract_features_and_palettes(semantic_class_id)
    if run_all or args.stage == "5":
        for semantic_class_id in pipeline.get_foreground_class_ids():
            pipeline.stage5_train_palette(semantic_class_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if run_all or args.stage == "6":
        pipeline.stage6_advanced_recoloring()
    if args.stage in {"6_blur", "6-blur", "6blur"}:
        pipeline.stage6_advanced_recoloring_blur()
    if args.stage == "7":
        pipeline.stage7_reference_transfer()
