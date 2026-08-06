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

        # Blender / NeRF-Synthetic 数据集检测
        self.is_blender = (
                os.path.isfile(os.path.join(source_path, "transforms_train.json"))
                and os.path.isfile(os.path.join(source_path, "transforms_test.json"))
        )

        # 必须在创建 Scene 之前开启 eval，
        # 否则标准 3DGS 数据读取器可能把 test 视角合并到 train 视角中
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

        # 保留 transforms_test.json 中的原始排列顺序，
        # 因为该顺序就是 Blender 视频视角的顺序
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
            # 如果这个名字之前出现过，说明它来自第二个(或第三个)文件夹，组号 +1
            count = name_counts.get(name, 0)
            cam.group_id = count
            name_counts[name] = count + 1
        # 多级排序：先严格按照 group_id (文件夹) 分离，然后在组内进行自然数字排序
        def sort_key(cam):
            parts = re.split(r'(\d+)', cam.image_name)
            key = [cam.group_id]  # 最高优先级：保证不同的文件夹绝不穿插！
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

        self.seman_net = semanKarf(args, self.geo_feat_dim, self.args.pos_pe).to(self.device)
        self.palette_net = PaletteKarf(args, self.geo_feat_dim, self.args.pos_pe, self.args.view_pe).to(self.device)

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

            # n_frames 对 Blender 不生效；
            # 帧数由 transforms_test.json 中的 frames 数量决定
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
        print(f"\n>> [Stage 1] Rendering reference views (direct rasterization) into {self.out_base}...")
        os.makedirs(f"{self.out_base}/stage1_refs", exist_ok=True)

        source_path = getattr(self.args, 'source_path', '').lower()

        if 'llff' in source_path:
            print("-> LLFF (forward-facing) dataset detected, rendering only 1 center view...")
            view_indices = [len(self.train_cameras) // 2]
            # view_indices = [0]
            # for i in range(1, len(self.train_cameras)):
            #     view_indices.append(i)
            # view_indices = [0, 10, 20]
        else:
            print(
                "-> Non-LLFF (360-degree) dataset detected. Automatically calculating 5 evenly distributed physical views...")

            # 1. 提取所有相机的 3D 物理中心坐标
            centers = torch.stack([cam.camera_center for cam in self.train_cameras]).detach().cpu().numpy()

            # 2. 计算场景的粗略几何中心 (假设所有相机围绕该中心拍摄)
            scene_center = centers.mean(axis=0)

            # 3. 计算从场景中心指向每个相机的方向向量，并进行归一化
            dirs = centers - scene_center
            dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)

            num_views_to_select = 1
            view_indices = [0]  # 选定第一张图为基准

            # 维护一个数组，记录所有未选相机到“已选相机集合”的最短空间角距离（初始为无穷大）
            min_angles_to_selected = np.full(len(dirs), np.inf)

            for _ in range(1, num_views_to_select):
                # 获取最新加入集合的相机的方向向量
                latest_selected_dir = dirs[view_indices[-1]]

                # 计算所有相机到这个最新相机的空间夹角（弧度）
                angles_to_latest = np.arccos(np.clip(dirs @ latest_selected_dir, -1.0, 1.0))

                # 更新所有相机到已选集合的最小夹角
                min_angles_to_selected = np.minimum(min_angles_to_selected, angles_to_latest)

                # 在所有相机中，挑出一个距离已选集合“最远”（即最小夹角最大）的相机
                best_next_idx = np.argmax(min_angles_to_selected)
                view_indices.append(int(best_next_idx))

            # -------------------- 用于验证挑选质量 --------------------
            selected_dirs = dirs[view_indices]
            dot_matrix = selected_dirs @ selected_dirs.T
            np.fill_diagonal(dot_matrix, 1.0)  # 排除自身与自身的比较 (点积为1)
            # 寻找最大点积（对应最小夹角）
            min_pairwise_angle = np.arccos(np.clip(np.max(dot_matrix), -1.0, 1.0))

            # 打印最终选出的视角，以及它们之间在 3D 空间中最狭窄的夹角
            print(f"-> Selected physically distributed views: {view_indices}")
            print(f"-> Min angle between these {num_views_to_select} views: {np.degrees(min_pairwise_angle):.1f}° (Target is ~{360 // num_views_to_select}°)")

            # print(
            #     "-> Non-LLFF (360-degree) dataset detected. Automatically calculating 3 physical views ~120° apart...")
            #
            # # 1. 提取所有相机的 3D 物理中心坐标
            # centers = torch.stack([cam.camera_center for cam in self.train_cameras]).detach().cpu().numpy()
            #
            # # 2. 计算场景的粗略几何中心 (假设所有相机围绕该中心拍摄)
            # scene_center = centers.mean(axis=0)
            #
            # # 3. 计算从场景中心指向每个相机的方向向量，并进行归一化
            # dirs = centers - scene_center
            # dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
            #
            # idx0 = 0  # 选定第一张图为基准
            # best_j, best_k = 1, 2
            # max_min_angle = -1
            #
            # # 计算 idx0 到其他所有相机的空间夹角（弧度）
            # angles_from_0 = np.arccos(np.clip(dirs @ dirs[idx0], -1.0, 1.0))
            #
            # # 4. 暴力搜索算法：寻找让这三个相机之间“最小夹角”达到最大的最优组合
            # for j in range(1, len(dirs)):
            #     # 如果 j 相机和 0 相机物理夹角太小（<1弧度，约57度），直接跳过以加速
            #     if angles_from_0[j] < 1.0:
            #         continue
            #
            #     angles_from_j = np.arccos(np.clip(dirs @ dirs[j], -1.0, 1.0))
            #
            #     # 寻找相机 k，使得它与 0 和 j 的夹角都尽可能大
            #     min_jk = np.minimum(angles_from_j, angles_from_0)
            #     k = np.argmax(min_jk)
            #
            #     current_min_angle = min(angles_from_0[j], min_jk[k])
            #
            #     # 如果当前的三者最小夹角，大于历史记录，则更新最优解
            #     if current_min_angle > max_min_angle:
            #         max_min_angle = current_min_angle
            #         best_j = j
            #         best_k = k
            #
            # view_indices = [int(idx0), int(best_j), int(best_k)]
            #
            # # 打印最终选出的三个视角，以及它们之间在3D空间中最狭窄的夹角
            # print(f"-> Selected physically distributed views: {view_indices}")
            # print(f"-> Min angle between these 3 views: {np.degrees(max_min_angle):.1f}° (Target is ~120°)")

        with torch.no_grad():
            for idx in view_indices:
                cam = self.train_cameras[idx]
                res = render(cam, self.gaussians, self.pipe, self.bg_color)
                img = res["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(f"{self.out_base}/stage1_refs/ref_{idx:04d}.png",
                            cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"-> Stage 1 saved reference images to {self.out_base}/stage1_refs.")

    # ==================== STAGE 2 ====================
    def stage2_interactive_segmentation(self):
        print(f"\n>> [Stage 2] Starting interactive SAM mask segmentation into {self.out_base}...")
        ref_dir = f"{self.out_base}/stage1_refs"
        part_dir = f"{self.out_base}/stage2_mask_part"
        mask_dir = f"{self.out_base}/stage2_mask"
        os.makedirs(part_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        try:
            from segment_anything import sam_model_registry, SamPredictor
            print("-> Loading SAM model...")
            sam = sam_model_registry["vit_h"](checkpoint="./model/sam_vit_h.pth")
            sam.to(device=self.device)
            predictor = SamPredictor(sam)
        except Exception as e:
            print("-> ⚠️ SAM load failed. Please ensure 'segment_anything' is installed and './model/sam_vit_h.pth' exists.")
            print("Error message:", e)
            return

        image_files = sorted([f for f in os.listdir(ref_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

        for img_name in image_files:
            img_path = os.path.join(ref_dir, img_name)
            name_no_ext, ext = os.path.splitext(img_name)
            image = cv2.imread(img_path)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            predictor.set_image(image_rgb)

            input_point, input_label = [], []
            selected_mask, masks, scores = None, None, None
            mask_idx, part_idx, input_stop = 0, 1, False

            def mouse_click(event, x, y, flags, param):
                nonlocal input_point, input_label, input_stop
                if not input_stop:
                    if event == cv2.EVENT_LBUTTONDOWN:
                        input_point.append([x, y]);
                        input_label.append(1)
                    elif event == cv2.EVENT_RBUTTONDOWN:
                        input_point.append([x, y]);
                        input_label.append(0)

            cv2.namedWindow("SAM Interactive")
            cv2.setMouseCallback("SAM Interactive", mouse_click)
            print(
                f"\n[{img_name}] Instructions: L-click=Foreground, R-click=Background, 'w'=Predict, 'a'/'d'=Switch, 's'=Save part, 'Space'=Clear, 'n'/'ESC'=Finish.")

            while True:
                display = image.copy()
                if selected_mask is not None:
                    display[selected_mask] = display[selected_mask] // 2 + np.array([0, 255, 0], dtype=np.uint8) // 2
                for pt, lbl in zip(input_point, input_label):
                    color = (0, 255, 0) if lbl == 1 else (0, 0, 255)
                    cv2.circle(display, tuple(pt), 5, color, -1)

                cv2.imshow("SAM Interactive", display)
                key = cv2.waitKey(20) & 0xFF

                if key == ord('w') and len(input_point) > 0:
                    pts, lbls = np.array(input_point), np.array(input_label)
                    masks, scores, _ = predictor.predict(point_coords=pts, point_labels=lbls, multimask_output=True)
                    mask_idx = np.argmax(scores)
                    selected_mask = masks[mask_idx]
                elif key == ord('a') and masks is not None:
                    mask_idx = max(0, mask_idx - 1)
                    selected_mask = masks[mask_idx]
                elif key == ord('d') and masks is not None:
                    mask_idx = min(len(masks) - 1, mask_idx + 1)
                    selected_mask = masks[mask_idx]
                elif key == ord('s') and selected_mask is not None:
                    mask_img = np.zeros_like(image)
                    random_color = np.random.randint(50, 255, size=3).tolist()
                    mask_img[selected_mask] = random_color
                    out_path = os.path.join(part_dir, f"{name_no_ext}_{part_idx}{ext}")
                    cv2.imwrite(out_path, mask_img)
                    print(f"  -> Saved mask part: {out_path}")
                    part_idx += 1
                    input_point, input_label, selected_mask, masks = [], [], None, None
                elif key == ord(' '):
                    input_point, input_label, selected_mask, masks = [], [], None, None
                elif key == ord('q') and len(input_point) > 0:
                    input_point.pop();
                    input_label.pop()
                elif key == ord('n') or key == 27:
                    break
            cv2.destroyWindow("SAM Interactive")

        print("\n-> Integrating partial masks and generating combined semantic grayscale image...")
        image_groups = {}
        for f in os.listdir(part_dir):
            if f.endswith(('.png', '.jpg', '.jpeg')):
                name_prefix, suffix = f.rsplit('_', 1)
                if name_prefix not in image_groups: image_groups[name_prefix] = {}
                image_groups[name_prefix][suffix] = f

        gray_value_mapping, gray_value_index = {}, 100
        for prefix, suffix_files in image_groups.items():
            combined_image = None
            unique_gray_values = []
            for suffix in sorted(suffix_files.keys()):
                if suffix not in gray_value_mapping:
                    gray_value_mapping[suffix] = gray_value_index
                    gray_value_index += 20 # ！！！！
                unique_gray_values.append(gray_value_mapping[suffix])

            for suffix, gray_value in zip(sorted(suffix_files.keys()), unique_gray_values):
                img_path = os.path.join(part_dir, suffix_files[suffix])
                image_array = np.array(Image.open(img_path).convert('RGB'))
                mask = (image_array != [0, 0, 0]).any(axis=-1)
                gray_image = np.zeros(image_array.shape[:2], dtype=np.uint8)
                gray_image[mask] = gray_value
                combined_image = gray_image if combined_image is None else np.maximum(combined_image, gray_image)

            first_file = list(suffix_files.values())[0]
            ext = os.path.splitext(first_file)[1]
            out_path = os.path.join(mask_dir, prefix + ext)
            Image.fromarray(combined_image).save(out_path)
            print(f"-> Successfully merged and saved combined semantic image: {out_path}")
        print("-> Stage 2 mask processing completed!")

    # ==================== STAGE 3 ====================
    def stage3_train_seman(self):
        print(f"\n>> [Stage 3] Training 3DGS-based semantic field (SemanKarf) into {self.out_base}...")
        mask_dir = f"{self.out_base}/stage2_mask"
        mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg'))])

        mask_imgs_list, cam_list, annotated_indices = [], [], []
        for f in mask_files:
            img_id = int(''.join(filter(str.isdigit, f)))
            annotated_indices.append(img_id)
            cam = self.train_cameras[img_id]
            mask_img = cv2.imread(os.path.join(mask_dir, f), cv2.IMREAD_GRAYSCALE)
            mask_imgs_list.append(mask_img)
            cam_list.append(cam)

        gray_semantic_img = np.stack(mask_imgs_list)
        semantic_classes = np.unique(gray_semantic_img).astype(np.uint8)

        mapped_semantic_img = np.zeros_like(gray_semantic_img)
        for i in range(semantic_classes.shape[0]):
            mapped_semantic_img[gray_semantic_img == semantic_classes[i]] = i

        self.args.num_seman_class = len(semantic_classes)
        self.seman_net = semanKarf(self.args, self.geo_feat_dim, self.args.pos_pe).to(self.device)

        optimizer = torch.optim.Adam([{'params': self.seman_net.parameters(), 'lr': 1e-3}])
        loss_fn = nn.CrossEntropyLoss()
        epochs = 400

        def seman_forward(x_in, geo_in):
            return self.seman_net(x_in, geo_in)

        self.seman_net.train()
        for epoch in range(epochs):
            total_loss = 0
            for idx, cam in enumerate(cam_list):
                gt_mask = torch.from_numpy(mapped_semantic_img[idx]).long().to(self.device).contiguous()
                gt_mask = torch.clamp(gt_mask, 0, self.args.num_seman_class - 1)
                x_embed, _ = self.get_kan_inputs(cam)

                chunk_size = 2 ** 17
                valid_logits_list = []

                for i in range(0, x_embed.shape[0], chunk_size):
                    x_chunk = x_embed[i: i + chunk_size]
                    geo_chunk = self.geo_feat[i: i + chunk_size]
                    chunk_out = checkpoint(seman_forward, x_chunk, geo_chunk, use_reentrant=False)
                    valid_logits_list.append(chunk_out)

                seman_logits = torch.cat(valid_logits_list, dim=0)
                rendered_seman = render_n_channels(seman_logits, cam, self.gaussians, self.pipe, self.bg_color).contiguous()

                # seman_logits = self.seman_net(x_embed, self.geo_feat)
                # rendered_seman = render_n_channels(seman_logits, cam, self.gaussians, self.pipe, self.bg_color).contiguous()
                loss = loss_fn(rendered_seman.unsqueeze(0), gt_mask.unsqueeze(0))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if epoch % 10 == 0:
                print(f"Epoch {epoch:04d}/{epochs} | Avg CE Loss: {total_loss / len(cam_list):.6f}")

        bmask_dir = f"{self.out_base}/stage3_bmask"
        semantic_dir = f"{self.out_base}/stage3_semantic"
        local_c_dir = f"{self.out_base}/stage3_local_c"
        video_mask_dir = f"{self.out_base}/stage3_video_mask"
        video_semantic_dir = f"{self.out_base}/stage3_video_semantic"

        os.makedirs(bmask_dir, exist_ok=True)
        os.makedirs(semantic_dir, exist_ok=True)
        os.makedirs(local_c_dir, exist_ok=True)
        os.makedirs(video_mask_dir, exist_ok=True)
        os.makedirs(video_semantic_dir, exist_ok=True)

        self.seman_net.eval()
        with torch.no_grad():
            infer_chunk_size = 2 ** 19  # 推理时也必须分块，65536是个安全的数值

            # Generate Train Masks
            for idx, cam in tqdm(enumerate(self.train_cameras), desc="Generating Train Masks"):
                x_embed, _ = self.get_kan_inputs(cam)

                # ------ 修改这里：将单次前向传播改为分块前向传播 ------
                valid_logits_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    valid_logits_list.append(self.seman_net(x_chunk, geo_chunk))
                seman_logits = torch.cat(valid_logits_list, dim=0)
                # -----------------------------------------------------

                rendered_seman = render_n_channels(seman_logits, cam, self.gaussians, self.pipe, self.bg_color)

                # bmask = (torch.argmax(rendered_seman, dim=0) > 0).float()
                # cv2.imwrite(os.path.join(bmask_dir, f"bmask_{idx:04d}.png"),
                #             (bmask.cpu().numpy() * 255).astype(np.uint8))

                pred_class = torch.argmax(rendered_seman, dim=0)
                bmask = (pred_class > 0).float()
                cv2.imwrite(
                    os.path.join(bmask_dir, f"bmask_{idx:04d}.png"),
                    (bmask.cpu().numpy() * 255).astype(np.uint8)
                )
                num_classes = self.args.num_seman_class
                semantic_gray = (
                        pred_class.float()
                        / max(num_classes - 1, 1)
                        * 255.0
                ).round().clamp(0, 255).byte()
                cv2.imwrite(
                    os.path.join(
                        semantic_dir,
                        f"semantic_{idx:04d}.png"
                    ),
                    semantic_gray.cpu().numpy()
                )

                # Save local_c strictly ONLY for the specific annotated views
                if idx in annotated_indices:
                    orig_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)
                    local_c = (orig_rgb * bmask.unsqueeze(0)).permute(1, 2, 0).cpu().numpy()
                    cv2.imwrite(os.path.join(local_c_dir, f"local_c_{idx:04d}.png"),
                                cv2.cvtColor((local_c * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

            # Generate Video Masks
            video_cams = self.get_video_cameras(n_frames=120)
            for idx, cam in tqdm(enumerate(video_cams), desc="Generating Video Masks"):
                x_embed, _ = self.get_kan_inputs(cam)

                # ------ 修改这里：视频视角的生成也必须分块 ------
                valid_logits_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    valid_logits_list.append(self.seman_net(x_chunk, geo_chunk))
                seman_logits = torch.cat(valid_logits_list, dim=0)
                # -----------------------------------------------

                rendered_seman = render_n_channels(seman_logits, cam, self.gaussians, self.pipe, self.bg_color)

                # bmask = (torch.argmax(rendered_seman, dim=0) > 0).float()
                # cv2.imwrite(os.path.join(video_mask_dir, f"video_mask_{idx:04d}.png"),
                #             (bmask.cpu().numpy() * 255).astype(np.uint8))

                pred_class = torch.argmax(rendered_seman, dim=0)
                bmask = (pred_class > 0).float()
                cv2.imwrite(
                    os.path.join(
                        video_mask_dir,
                        f"video_mask_{idx:04d}.png"
                    ),
                    (bmask.cpu().numpy() * 255).astype(np.uint8)
                )
                num_classes = self.args.num_seman_class
                semantic_gray = (
                        pred_class.float()
                        / max(num_classes - 1, 1)
                        * 255.0
                ).round().clamp(0, 255).byte()
                cv2.imwrite(
                    os.path.join(
                        video_semantic_dir,
                        f"video_semantic_{idx:04d}.png"
                    ),
                    semantic_gray.cpu().numpy()
                )

        torch.save({'seman': self.seman_net.state_dict()}, f"{self.out_base}/karf_seman.pth")
        print("-> Stage 3 semantic training and mask generation completed!")

    # ==================== STAGE 4 ====================
    def stage4_extract_features_and_palettes(self):
        print(f"\n>> [Stage 4] Extracting features and calculating palettes into {self.out_base}...")
        local_c_dir = f"{self.out_base}/stage3_local_c"
        feat_dir = f"{self.out_base}/stage4_features"
        raw_pal_dir = f"{self.out_base}/stage4_raw_palette"
        raw_weight_dir = f"{self.out_base}/stage4_raw_weight"
        final_pal_dir = f"{self.out_base}/stage4_palette"
        final_weight_dir = f"{self.out_base}/stage4_weight"
        for d in [feat_dir, raw_pal_dir, raw_weight_dir, final_pal_dir, final_weight_dir]:
            os.makedirs(d, exist_ok=True)

        local_c_files = sorted([f for f in os.listdir(local_c_dir) if f.endswith(('.png', '.jpg'))])
        if len(local_c_files) == 0:
            print("No images found in Stage 3 output, skipping Stage 4.")
            return

        hyper_script = "LoCoPalettes/SIGGRAPH18SSS/main_hyper.py"
        if not os.path.exists(hyper_script):
            print(f"Warning: No {hyper_script} found")
        else:
            print("-> 4.1 Running main_hyper.py to extract image features...")
            cmd = f"CUDA_VISIBLE_DEVICES=-1 python {hyper_script} --data-dir {local_c_dir} --feat-dir {feat_dir}"
            subprocess.run(cmd, shell=True, check=True)

        sys.path.insert(0, os.path.abspath("LoCoPalettes"))
        from LoCoPalettes.func.aux.weights import RGB_to_RGBXY, concat_RGBFEAXY, RGBXY_weights
        from LoCoPalettes.func.aux.simplify_convexhull import ConvexHull, get_faces_vertices, simplified_convex_hull
        import scipy.io as sio

        print(f"-> 4.2 Calculating palettes and weights for each view (Interval={self.args.interval})...")
        for img_file in tqdm(local_c_files, desc="Extracting Palettes"):
            base_name = os.path.splitext(img_file)[0]
            img_path = os.path.join(local_c_dir, img_file)
            feat_path = os.path.join(feat_dir, base_name + ".mat")
            image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB) / 255.0
            if not os.path.exists(feat_path):
                print(f"Skipping {base_name}, feature file not found {feat_path}")
                continue
            features = sio.loadmat(feat_path)['embedmap']
            og_hull = ConvexHull(image.reshape(-1, 3))
            hvertices, hfaces = get_faces_vertices(og_hull)
            palette = simplified_convex_hull(self.args.interval, hvertices, hfaces, '', True, False).vs
            img_rgbxy = RGB_to_RGBXY(image)
            weights = np.array(
                RGBXY_weights(palette, img_rgbxy, concat_RGBFEAXY(image, features).reshape(-1, features.shape[2] + 5)))

            with open(os.path.join(raw_pal_dir, f"palette_{base_name}.json"), 'w') as f:
                json.dump({"0": palette.tolist()}, f)
            with open(os.path.join(raw_weight_dir, f"weights_{base_name}.json"), 'w') as f:
                json.dump({"0": weights.tolist()}, f)

        print("-> 4.3 & 4.4 Aligning palettes by color distance and exporting weight maps rapidly...")
        import gc
        def color_distance(c1, c2):
            return np.sqrt(np.sum((np.array(c1) - np.array(c2)) ** 2))

        palette_files = sorted([f for f in os.listdir(raw_pal_dir) if f.endswith('.json')])
        if len(palette_files) > 0:
            with open(os.path.join(raw_pal_dir, palette_files[0]), 'r') as f:
                reference_palette = list(json.load(f)['0'])

            for filename in tqdm(palette_files, desc="Sorting and Saving Weights"):
                base_name = filename.replace('palette_', '').replace('.json', '')
                with open(os.path.join(raw_pal_dir, filename), 'r') as f:
                    target_palette = list(json.load(f)['0'])

                sorted_palette, sorted_indices = [None] * len(reference_palette), [0] * len(reference_palette)
                used_indices = set()
                for i, ref_color in enumerate(reference_palette):
                    distances = [(color_distance(ref_color, color), idx) for idx, color in enumerate(target_palette) if
                                 idx not in used_indices]
                    closest_index = min(distances, key=lambda x: x[0])[1]
                    sorted_palette[i] = target_palette[closest_index]
                    sorted_indices[i] = closest_index
                    used_indices.add(closest_index)

                with open(os.path.join(final_pal_dir, filename), 'w') as f:
                    json.dump({"0": sorted_palette}, f)

                weight_path = os.path.join(raw_weight_dir, f"weights_{base_name}.json")
                if os.path.exists(weight_path):
                    with open(weight_path, 'r') as f:
                        weights_data = json.load(f)['0']
                    weights_np = np.array(weights_data, dtype=np.float32)
                    del weights_data
                    sorted_weights_np = weights_np[:, sorted_indices]
                    img_path = os.path.join(local_c_dir, base_name + ".png")
                    if os.path.exists(img_path):
                        h, w = cv2.imread(img_path).shape[:2]
                        reshaped_weights = sorted_weights_np.reshape((h, w, self.args.interval)).transpose(2, 0, 1)
                        for i, img_array in enumerate(reshaped_weights):
                            w_img_gray = (img_array * 255).clip(0, 255).astype(np.uint8)
                            cv2.imwrite(os.path.join(final_weight_dir, f"{base_name}_{i:02d}.png"), w_img_gray)
                    del weights_np, sorted_weights_np, reshaped_weights
                    gc.collect()

        print("-> Stage 4 palette and weight extraction completely finished!")

    # ==================== STAGE 5 ====================
    def stage5_train_palette(self):
        print(f"\n>> [Stage 5] Training palette field (PaletteKarf) into {self.out_base}...")
        palette_dir = f"{self.out_base}/stage4_palette"
        init_color = None
        if os.path.exists(palette_dir):
            json_files = [f for f in os.listdir(palette_dir) if f.endswith('.json')]
            if json_files:
                with open(os.path.join(palette_dir, json_files[0]), 'r') as f:
                    palette_data = json.load(f)
                colors = []
                if isinstance(palette_data, list):
                    colors = palette_data
                elif isinstance(palette_data, dict):
                    for k, v in palette_data.items():
                        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], (list, tuple)):
                            colors = v; break
                        elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], (int, float)):
                            colors.append(v)
                if colors:
                    colors = np.array(colors)
                    if len(colors.shape) == 1: colors = colors.reshape(-1, 3)
                    if colors.max() > 1.0: colors = colors / 255.0
                    self.args.interval = colors.shape[0]
                    init_color = torch.from_numpy(colors).float().to(self.device)
                    print(f"-> Extracted palette from {json_files[0]}, interval updated to: {self.args.interval}")

        self.palette_net = PaletteKarf(self.args, self.geo_feat_dim, self.args.pos_pe, self.args.view_pe,
                                       init_color=init_color).to(self.device)

        pth_path = f"{self.out_base}/karf_palette.pth"
        skip_training = os.path.exists(pth_path)

        if skip_training:
            print(f"-> 🌟 Existing weights detected at {pth_path}, loading weights and skipping training process!")
            state_palette = torch.load(pth_path, map_location=self.device)
            self.palette_net.load_state_dict(state_palette['palette'] if 'palette' in state_palette else state_palette)

        weights_dir = f"{self.out_base}/stage4_weight"
        local_c_dir = f"{self.out_base}/stage3_local_c"
        bmask_dir = f"{self.out_base}/stage3_bmask"
        cam_list, all_gt_w, all_gt_rgb, all_gt_bmask = [], [], [], []

        all_files = [f for f in os.listdir(weights_dir) if f.endswith(('.png', '.jpg'))]
        view_dict = {}
        for f in all_files:
            nums = re.findall(r'\d+', f)
            if nums:
                vid = int(nums[0])
                if vid not in view_dict: view_dict[vid] = []
                view_dict[vid].append(f)

        for img_id in sorted(view_dict.keys()):
            if img_id >= len(self.train_cameras): continue
            cam = self.train_cameras[img_id]
            view_files = sorted(view_dict[img_id])
            if len(view_files) != self.args.interval:
                view_files = view_files[:self.args.interval]

            if len(view_files) == self.args.interval:
                cam_list.append(cam)
                if not skip_training:
                    weight_maps = []
                    for wf in view_files:
                        w_img = cv2.imread(os.path.join(weights_dir, wf), cv2.IMREAD_GRAYSCALE)
                        w_img = cv2.resize(w_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_LINEAR)
                        weight_maps.append(w_img.astype(np.float32) / 255.0)
                    gt_w = torch.from_numpy(np.stack(weight_maps)).float().to(self.device)
                    all_gt_w.append(gt_w)

                    local_c_path = os.path.join(local_c_dir, f"local_c_{img_id:04d}.png")
                    if os.path.exists(local_c_path):
                        rgb_img = cv2.imread(local_c_path)
                        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                        rgb_img = cv2.resize(rgb_img, (cam.image_width, cam.image_height),
                                             interpolation=cv2.INTER_LINEAR)
                        gt_rgb = torch.from_numpy(rgb_img).float().permute(2, 0, 1).to(self.device) / 255.0
                    else:
                        gt_rgb = torch.zeros((3, cam.image_height, cam.image_width), dtype=torch.float32, device=self.device)
                    all_gt_rgb.append(gt_rgb)

                    bmask_path = os.path.join(bmask_dir, f"bmask_{img_id:04d}.png")
                    if os.path.exists(bmask_path):
                        b_img = cv2.imread(bmask_path, cv2.IMREAD_GRAYSCALE)
                        b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)
                        gt_bmask = torch.from_numpy(b_img).float().to(self.device) / 255.0
                        gt_bmask = gt_bmask.unsqueeze(0)
                    else:
                        gt_bmask = torch.ones((1, cam.image_height, cam.image_width), device=self.device)
                    all_gt_bmask.append(gt_bmask)

        if not skip_training:
            optimizer = torch.optim.Adam([{'params': self.palette_net.parameters(), 'lr': 1e-3}])
            loss_fn = nn.MSELoss()
            epochs = 200

            def palette_forward(x_in, geo_in, d_in):
                return self.palette_net(x_in, geo_in, d_in)

            self.palette_net.train()
            for epoch in range(epochs):
                if epoch == 100:
                    self.palette_net.color.requires_grad_(False)
                total_loss_w, total_loss_rgb = 0, 0
                bg_black = torch.tensor([0, 0, 0], dtype=torch.float32, device=self.device)

                for idx, cam in enumerate(cam_list):
                    x_embed, d_embed = self.get_kan_inputs(cam)
                    # p_weights, p_rgb = self.palette_net(x_embed, self.geo_feat, d_embed)
                    gt_mask = all_gt_bmask[idx]

                    chunk_size = 2 ** 19
                    valid_w_list = []
                    valid_rgb_list = []

                    for i in range(0, x_embed.shape[0], chunk_size):
                        x_chunk = x_embed[i: i + chunk_size]
                        geo_chunk = self.geo_feat[i: i + chunk_size]
                        d_chunk = d_embed[i: i + chunk_size]
                        w_chunk, rgb_chunk = checkpoint(palette_forward, x_chunk, geo_chunk, d_chunk, use_reentrant=False)
                        valid_w_list.append(w_chunk)
                        valid_rgb_list.append(rgb_chunk)

                    p_weights = torch.cat(valid_w_list, dim=0)
                    p_rgb = torch.cat(valid_rgb_list, dim=0)

                    rendered_weights = render_n_channels(p_weights, cam, self.gaussians, self.pipe, bg_black).contiguous()
                    loss_w = loss_fn(rendered_weights * gt_mask, all_gt_w[idx] * gt_mask)

                    rendered_rgb = render(cam, self.gaussians, self.pipe, bg_black, override_color=p_rgb)["render"].contiguous()
                    loss_rgb = loss_fn(rendered_rgb * gt_mask, all_gt_rgb[idx] * gt_mask)

                    loss = loss_w + loss_rgb
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

                    total_loss_w += loss_w.item()
                    total_loss_rgb += loss_rgb.item()
                if epoch % 10 == 0:
                    print(
                        f"Epoch {epoch:04d}/{epochs} | Loss_W: {total_loss_w / len(cam_list):.6f} | Loss_RGB: {total_loss_rgb / len(cam_list):.6f}")

            torch.save({'palette': self.palette_net.state_dict()}, pth_path)

        self.palette_net.eval()
        with torch.no_grad():
            current_colors = self.palette_net.color.detach().clamp(0, 1).cpu().numpy()
            print("\n-> Current palette color values (RGB 0-1):")

            color_dir = f"{self.out_base}/stage5_colors"
            os.makedirs(color_dir, exist_ok=True)

            # --- Save the trained palette to JSON ---
            palette_json_dir = f"{self.out_base}/stage5_colors"
            os.makedirs(palette_json_dir, exist_ok=True)
            json_path = os.path.join(palette_json_dir, "stage6_recolor_palette.json")
            with open(json_path, 'w') as f:
                json.dump({"0": current_colors.tolist()}, f)
            print(f"-> Trained palette JSON saved to {json_path}")

            for i, c in enumerate(current_colors):
                print(f"   Palette {i}: {c}")
                color_img = np.ones((100, 100, 3), dtype=np.uint8) * (c * 255).astype(np.uint8)
                cv2.imwrite(os.path.join(color_dir, f"color_{i:02d}.png"), cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR))
            print(f"-> Palette color block images saved to {color_dir}")

        # 5.1 Save Validation Images for Train Views
        print("\n-> Rendering validation images for Train Views...")
        render_dir = f"{self.out_base}/stage5_train_render"
        weight_out_dir = f"{self.out_base}/stage5_train_weight"
        os.makedirs(render_dir, exist_ok=True);
        os.makedirs(weight_out_dir, exist_ok=True)
        bg_black = torch.tensor([0, 0, 0], dtype=torch.float32, device=self.device)

        self.palette_net.eval()
        with torch.no_grad():
            for idx, cam in tqdm(enumerate(self.train_cameras), desc="Rendering Train views"):
                x_embed, d_embed = self.get_kan_inputs(cam)
                infer_chunk_size = 2 ** 19  # 设定安全的推理分块大小
                valid_w_list = []
                valid_rgb_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    d_chunk = d_embed[i: i + infer_chunk_size]

                    w_chunk, rgb_chunk = self.palette_net(x_chunk, geo_chunk, d_chunk)
                    valid_w_list.append(w_chunk)
                    valid_rgb_list.append(rgb_chunk)

                p_weights = torch.cat(valid_w_list, dim=0)
                pal_rgb = torch.cat(valid_rgb_list, dim=0)

                orig_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)

                bmask_path = os.path.join(bmask_dir, f"bmask_{idx:04d}.png")
                if os.path.exists(bmask_path):
                    b_img = cv2.imread(bmask_path, cv2.IMREAD_GRAYSCALE)
                    b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)
                    mask_2d = torch.from_numpy(b_img).float().to(self.device) / 255.0
                    mask_2d = mask_2d.unsqueeze(0) > 0.5
                else:
                    mask_2d = torch.ones_like(orig_rgb[:1]) > 0.5

                res = render(cam, self.gaussians, self.pipe, self.bg_color, override_color=pal_rgb)
                final_rgb = torch.where(mask_2d, res["render"].clamp(0, 1), orig_rgb)

                img_bgr = cv2.cvtColor((final_rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                       cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(render_dir, f"train_input_{idx:04d}.png"), img_bgr)

                rendered_weights_2d = render_n_channels(p_weights, cam, self.gaussians, self.pipe, bg_black).clamp(0, 1)
                rendered_weights_2d = rendered_weights_2d * mask_2d.float()
                for w_idx in range(self.args.interval):
                    w_img_gray = (rendered_weights_2d[w_idx].cpu().numpy() * 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(weight_out_dir, f"train_input_{idx:04d}_w{w_idx}.png"), w_img_gray)

        # 5.2 Save Validation Images for Video Views
        print("\n-> Rendering validation images and weights for Video Views...")
        video_render_dir = f"{self.out_base}/stage5_video_render"
        video_weight_dir = f"{self.out_base}/stage5_video_weight"
        video_mask_dir = f"{self.out_base}/stage3_video_mask"
        os.makedirs(video_render_dir, exist_ok=True);
        os.makedirs(video_weight_dir, exist_ok=True)

        video_cams = self.get_video_cameras(n_frames=120)
        with torch.no_grad():
            for idx, cam in tqdm(enumerate(video_cams), desc="Rendering Video views"):
                x_embed, d_embed = self.get_kan_inputs(cam)
                infer_chunk_size = 2 ** 19
                valid_rgb_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    d_chunk = d_embed[i: i + infer_chunk_size]

                    _, rgb_chunk = self.palette_net(x_chunk, geo_chunk, d_chunk)
                    valid_rgb_list.append(rgb_chunk)

                pal_rgb = torch.cat(valid_rgb_list, dim=0)

                orig_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)

                v_mask_path = os.path.join(video_mask_dir, f"video_mask_{idx:04d}.png")
                if os.path.exists(v_mask_path):
                    b_img = cv2.imread(v_mask_path, cv2.IMREAD_GRAYSCALE)
                    b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)
                    mask_2d = torch.from_numpy(b_img).float().to(self.device) / 255.0
                    mask_2d = mask_2d.unsqueeze(0) > 0.5
                else:
                    mask_2d = torch.ones_like(orig_rgb[:1]) > 0.5

                res = render(cam, self.gaussians, self.pipe, self.bg_color, override_color=pal_rgb)
                final_rgb = torch.where(mask_2d, res["render"].clamp(0, 1), orig_rgb)

                img_bgr = cv2.cvtColor((final_rgb.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                       cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(video_render_dir, f"video_{idx:04d}.png"), img_bgr)

                rendered_weights_2d = render_n_channels(p_weights, cam, self.gaussians, self.pipe, bg_black).clamp(0, 1)
                rendered_weights_2d = rendered_weights_2d * mask_2d.float()
                for w_idx in range(self.args.interval):
                    w_img_gray = (rendered_weights_2d[w_idx].cpu().numpy() * 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(video_weight_dir, f"video_{idx:04d}_w{w_idx}.png"), w_img_gray)

        print("-> Stage 5 validation renders and weights completed!")

    # ==================== STAGE 6 (Advanced Recoloring) ====================
    def stage6_advanced_recoloring(self):
        print(f"\n>> [Stage 6] Advanced Recoloring Engine (Native 3DGS Re-rendering) into {self.out_base}...")

        # 1. Provide a dummy new_palette.json if not exists
        new_pal_path = f"{self.out_base}/stage6_recolor_palette.json"

        # Load base networks to extract current trained palette
        self.palette_net = PaletteKarf(self.args, self.geo_feat_dim, self.args.pos_pe, self.args.view_pe).to(
            self.device)
        state_palette = torch.load(f"{self.out_base}/karf_palette.pth", map_location=self.device)
        self.palette_net.load_state_dict(state_palette['palette'] if 'palette' in state_palette else state_palette)

        if not os.path.exists(new_pal_path):
            print(f"-> 📝 No custom palette found. Creating a template at {new_pal_path}...")
            orig_colors = self.palette_net.color.detach().cpu().numpy()
            new_colors = orig_colors.copy()
            new_colors[:, [0, 2]] = new_colors[:, [2, 0]]
            with open(new_pal_path, 'w') as f:
                json.dump({"0": new_colors.tolist()}, f)
            print("-> Please edit this JSON file with your desired RGB values [0.0 - 1.0] and re-run Stage 6!")

        # 2. Load the custom palette JSON
        with open(new_pal_path, 'r') as f:
            data = json.load(f)
            custom_colors = np.array(data["0"]) if "0" in data else np.array(data)
        if custom_colors.max() > 1.0:
            custom_colors = custom_colors / 255.0

        # 2.1 Export each Stage-6 palette color as an image block
        # Output: stage6_recolored/stage6_colors/color_00.png, ...
        stage6_color_dir = f"{self.out_base}/stage6_recolored/stage6_colors"
        os.makedirs(stage6_color_dir, exist_ok=True)

        custom_colors = np.asarray(
            custom_colors,
            dtype=np.float32
        ).reshape(-1, 3)

        custom_colors = np.clip(custom_colors, 0.0, 1.0)

        for color_idx, color_rgb in enumerate(custom_colors):
            color_uint8 = np.round(color_rgb * 255.0).astype(np.uint8)

            color_img = np.full(
                (100, 100, 3),
                color_uint8,
                dtype=np.uint8
            )

            color_path = os.path.join(
                stage6_color_dir,
                f"color_{color_idx:02d}.png"
            )

            cv2.imwrite(
                color_path,
                cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
            )

            print(
                f"   Stage-6 Palette {color_idx}: "
                f"{color_rgb} -> {color_path}"
            )

        print(
            f"-> Stage-6 palette color block images saved to "
            f"{stage6_color_dir}"
        )

        # 3. OVERRIDE Neural Network Colors
        self.palette_net.color = nn.Parameter(torch.from_numpy(custom_colors).float().to(self.device))
        self.palette_net.eval()
        print(f"-> 🎨 Successfully injected custom colors into the 3DGS Network!")

        # ---------------------------------------------------------
        # [加载原始模型]
        # ---------------------------------------------------------
        has_orig_bg = False
        if hasattr(self.args, 'orig_model_path') and self.args.orig_model_path != "":
            print(f"\n-> 🌟 Detected 'orig_model_path'. Loading original unstylized 3DGS for background...")
            orig_gaussians = GaussianModel(sh_degree=self.gaussians.max_sh_degree)

            search_path = os.path.join(self.args.orig_model_path, "point_cloud")
            if os.path.exists(search_path):
                iters = [int(f.split("_")[-1]) for f in os.listdir(search_path) if f.startswith("iteration_")]
                if iters:
                    best_iter = max(iters)
                    ply_path = os.path.join(search_path, f"iteration_{best_iter}", "point_cloud.ply")
                    orig_gaussians.load_ply(ply_path)
                    has_orig_bg = True
                    print(f"-> ✅ Successfully loaded original background from {ply_path}")
                else:
                    print(
                        f"-> ⚠️ Warning: No iterations found in {search_path}. Will only use stylized background.")
            else:
                print(f"-> ⚠️ Warning: {search_path} does not exist. Will only use stylized background.")

        # ---------------------------------------------------------
        # [精准创建4个输出文件夹]
        # ---------------------------------------------------------
        out_train_style_bg = f"{self.out_base}/stage6_recolored/train_StyleBG_StyleFG"
        out_video_style_bg = f"{self.out_base}/stage6_recolored/video_StyleBG_StyleFG"
        os.makedirs(out_train_style_bg, exist_ok=True)
        os.makedirs(out_video_style_bg, exist_ok=True)

        if has_orig_bg:
            out_train_orig_bg = f"{self.out_base}/stage6_recolored/train_OrigBG_StyleFG"
            out_video_orig_bg = f"{self.out_base}/stage6_recolored/video_OrigBG_StyleFG"
            os.makedirs(out_train_orig_bg, exist_ok=True)
            os.makedirs(out_video_orig_bg, exist_ok=True)

        bmask_dir = f"{self.out_base}/stage3_bmask"
        video_mask_dir = f"{self.out_base}/stage3_video_mask"

        with torch.no_grad():
            # =================== A) Render Train Views ===================
            for idx, cam in tqdm(enumerate(self.train_cameras), desc="Recoloring Train Views"):
                x_embed, d_embed = self.get_kan_inputs(cam)
                infer_chunk_size = 2 ** 19
                valid_rgb_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    d_chunk = d_embed[i: i + infer_chunk_size]
                    _, rgb_chunk = self.palette_net(x_chunk, geo_chunk, d_chunk)
                    valid_rgb_list.append(rgb_chunk)

                pal_rgb = torch.cat(valid_rgb_list, dim=0)

                # 获取 Mask
                bmask_path = os.path.join(bmask_dir, f"bmask_{idx:04d}.png")
                if os.path.exists(bmask_path):
                    b_img = cv2.imread(bmask_path, cv2.IMREAD_GRAYSCALE)
                    b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)
                    mask_2d = torch.from_numpy(b_img).float().to(self.device).unsqueeze(0) / 255.0 > 0.5
                else:
                    mask_2d = torch.ones((1, cam.image_height, cam.image_width), device=self.device) > 0.5

                # 1. 渲染前景 (风格化局部调色)
                res_fg = render(cam, self.gaussians, self.pipe, self.bg_color, override_color=pal_rgb)
                fg_rgb = res_fg["render"].clamp(0, 1)

                # 2. 渲染背景 (默认加载的场景，应该是风格化场景)
                bg_style_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)

                # -> 组合1: 风格化背景 + 风格化前景
                final_style_bg = torch.where(mask_2d, fg_rgb, bg_style_rgb)
                img_style_bgr = cv2.cvtColor((final_style_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                             cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(out_train_style_bg, f"recolor_train_{idx:04d}.png"), img_style_bgr)

                # -> 组合2: 原始背景 + 风格化前景
                if has_orig_bg:
                    bg_orig_rgb = render(cam, orig_gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)
                    final_orig_bg = torch.where(mask_2d, fg_rgb, bg_orig_rgb)
                    img_orig_bgr = cv2.cvtColor(
                        (final_orig_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(out_train_orig_bg, f"recolor_train_{idx:04d}.png"), img_orig_bgr)

            # =================== B) Render Video Views ===================
            video_cams = self.get_video_cameras(n_frames=120)
            for idx, cam in tqdm(enumerate(video_cams), desc="Recoloring Video Views"):
                x_embed, d_embed = self.get_kan_inputs(cam)
                infer_chunk_size = 2 ** 19
                valid_rgb_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    d_chunk = d_embed[i: i + infer_chunk_size]
                    _, rgb_chunk = self.palette_net(x_chunk, geo_chunk, d_chunk)
                    valid_rgb_list.append(rgb_chunk)

                pal_rgb = torch.cat(valid_rgb_list, dim=0)

                v_mask_path = os.path.join(video_mask_dir, f"video_mask_{idx:04d}.png")
                if os.path.exists(v_mask_path):
                    b_img = cv2.imread(v_mask_path, cv2.IMREAD_GRAYSCALE)
                    b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)
                    mask_2d = torch.from_numpy(b_img).float().to(self.device).unsqueeze(0) / 255.0 > 0.5
                else:
                    mask_2d = torch.ones((1, cam.image_height, cam.image_width), device=self.device) > 0.5

                res_fg = render(cam, self.gaussians, self.pipe, self.bg_color, override_color=pal_rgb)
                fg_rgb = res_fg["render"].clamp(0, 1)

                bg_style_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)
                final_style_bg = torch.where(mask_2d, fg_rgb, bg_style_rgb)
                img_style_bgr = cv2.cvtColor((final_style_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                             cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(out_video_style_bg, f"recolor_video_{idx:04d}.png"), img_style_bgr)

                if has_orig_bg:
                    bg_orig_rgb = render(cam, orig_gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)
                    final_orig_bg = torch.where(mask_2d, fg_rgb, bg_orig_rgb)
                    img_orig_bgr = cv2.cvtColor(
                        (final_orig_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(out_video_orig_bg, f"recolor_video_{idx:04d}.png"), img_orig_bgr)

        print(
            f"-> ✨ Stage 6 Finished! Check 'stage6_recolored' for 'OrigBG_StyleFG' and 'StyleBG_StyleFG' folders.")

    # ==================== STAGE 6 (Advanced Recoloring) ====================
    def stage6_advanced_recoloring_blur(self):
        print(f"\n>> [Stage 6] Advanced Recoloring Engine (Native 3DGS Re-rendering) into {self.out_base}...")

        # 1. Provide a dummy new_palette.json if not exists
        new_pal_path = f"{self.out_base}/stage6_recolor_palette.json"

        # Load base networks to extract current trained palette
        self.palette_net = PaletteKarf(self.args, self.geo_feat_dim, self.args.pos_pe, self.args.view_pe).to(
            self.device)
        state_palette = torch.load(f"{self.out_base}/karf_palette.pth", map_location=self.device)
        self.palette_net.load_state_dict(state_palette['palette'] if 'palette' in state_palette else state_palette)

        if not os.path.exists(new_pal_path):
            print(f"-> 📝 No custom palette found. Creating a template at {new_pal_path}...")
            orig_colors = self.palette_net.color.detach().cpu().numpy()
            new_colors = orig_colors.copy()
            new_colors[:, [0, 2]] = new_colors[:, [2, 0]]
            with open(new_pal_path, 'w') as f:
                json.dump({"0": new_colors.tolist()}, f)
            print("-> Please edit this JSON file with your desired RGB values [0.0 - 1.0] and re-run Stage 6!")

        # 2. Load the custom palette JSON
        with open(new_pal_path, 'r') as f:
            data = json.load(f)
            custom_colors = np.array(data["0"]) if "0" in data else np.array(data)
        if custom_colors.max() > 2.0:
            custom_colors = custom_colors / 255.0

        # 2.1 Export each Stage-6 palette color as an image block
        # Output: stage6_recolored/stage6_colors/color_00.png, ...
        stage6_color_dir = f"{self.out_base}/stage6_recolored/stage6_colors"
        os.makedirs(stage6_color_dir, exist_ok=True)

        custom_colors = np.asarray(
            custom_colors,
            dtype=np.float32
        ).reshape(-1, 3)

        custom_colors = np.clip(custom_colors, 0.0, 1.0)

        for color_idx, color_rgb in enumerate(custom_colors):
            color_uint8 = np.round(color_rgb * 255.0).astype(np.uint8)

            color_img = np.full(
                (100, 100, 3),
                color_uint8,
                dtype=np.uint8
            )

            color_path = os.path.join(
                stage6_color_dir,
                f"color_{color_idx:02d}.png"
            )

            cv2.imwrite(
                color_path,
                cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
            )

            print(
                f"   Stage-6 Palette {color_idx}: "
                f"{color_rgb} -> {color_path}"
            )

        print(
            f"-> Stage-6 palette color block images saved to "
            f"{stage6_color_dir}"
        )

        # 3. OVERRIDE Neural Network Colors
        self.palette_net.color = nn.Parameter(torch.from_numpy(custom_colors).float().to(self.device))
        self.palette_net.eval()
        print(f"-> 🎨 Successfully injected custom colors into the 3DGS Network!")

        # ---------------------------------------------------------
        # [加载原始模型]
        # ---------------------------------------------------------
        has_orig_bg = False
        if hasattr(self.args, 'orig_model_path') and self.args.orig_model_path != "":
            print(f"\n-> 🌟 Detected 'orig_model_path'. Loading original unstylized 3DGS for background...")
            orig_gaussians = GaussianModel(sh_degree=self.gaussians.max_sh_degree)

            search_path = os.path.join(self.args.orig_model_path, "point_cloud")
            if os.path.exists(search_path):
                iters = [int(f.split("_")[-1]) for f in os.listdir(search_path) if f.startswith("iteration_")]
                if iters:
                    best_iter = max(iters)
                    ply_path = os.path.join(search_path, f"iteration_{best_iter}", "point_cloud.ply")
                    orig_gaussians.load_ply(ply_path)
                    has_orig_bg = True
                    print(f"-> ✅ Successfully loaded original background from {ply_path}")
                else:
                    print(
                        f"-> ⚠️ Warning: No iterations found in {search_path}. Will only use stylized background.")
            else:
                print(f"-> ⚠️ Warning: {search_path} does not exist. Will only use stylized background.")

        # ---------------------------------------------------------
        # [精准创建4个输出文件夹]
        # ---------------------------------------------------------
        out_train_style_bg = f"{self.out_base}/stage6_recolored/train_StyleBG_StyleFG"
        out_video_style_bg = f"{self.out_base}/stage6_recolored/video_StyleBG_StyleFG"
        os.makedirs(out_train_style_bg, exist_ok=True)
        os.makedirs(out_video_style_bg, exist_ok=True)

        if has_orig_bg:
            out_train_orig_bg = f"{self.out_base}/stage6_recolored/train_OrigBG_StyleFG"
            out_video_orig_bg = f"{self.out_base}/stage6_recolored/video_OrigBG_StyleFG"
            os.makedirs(out_train_orig_bg, exist_ok=True)
            os.makedirs(out_video_orig_bg, exist_ok=True)

        bmask_dir = f"{self.out_base}/stage3_bmask"
        video_mask_dir = f"{self.out_base}/stage3_video_mask"

        # ✨ 专门针对 779x520 分辨率设置的柔和处理核
        dilate_kernel = np.ones((3, 3), np.uint8)  # 轻度向外扩2像素，吃掉缝隙
        blur_ksize = (1, 1)  # 轻度边缘羽化，使色彩过渡平滑

        with torch.no_grad():
            # =================== A) Render Train Views ===================
            for idx, cam in tqdm(enumerate(self.train_cameras), desc="Recoloring Train Views"):
                x_embed, d_embed = self.get_kan_inputs(cam)
                infer_chunk_size = 2 ** 19
                valid_rgb_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    d_chunk = d_embed[i: i + infer_chunk_size]
                    _, rgb_chunk = self.palette_net(x_chunk, geo_chunk, d_chunk)
                    valid_rgb_list.append(rgb_chunk)

                pal_rgb = torch.cat(valid_rgb_list, dim=0)

                # 获取 Mask 并应用羽化
                bmask_path = os.path.join(bmask_dir, f"bmask_{idx:04d}.png")
                if os.path.exists(bmask_path):
                    b_img = cv2.imread(bmask_path, cv2.IMREAD_GRAYSCALE)
                    b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)

                    # 1. 膨胀
                    b_img = cv2.dilate(b_img, dilate_kernel, iterations=1)
                    # 2. 高斯模糊 (生成软掩码)
                    b_img = cv2.GaussianBlur(b_img, blur_ksize, 0)

                    # 3. 提取为 [0.0, 1.0] 的浮点 Tensor，千万不要加 > 0.5
                    mask_2d_soft = torch.from_numpy(b_img).float().to(self.device).unsqueeze(0) / 255.0
                else:
                    mask_2d_soft = torch.ones((1, cam.image_height, cam.image_width), device=self.device)

                res_fg = render(cam, self.gaussians, self.pipe, self.bg_color, override_color=pal_rgb)
                fg_rgb = res_fg["render"].clamp(0, 1)

                bg_style_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)

                # ✨ 放弃 torch.where，使用纯浮点 Alpha 混合！
                final_style_bg = mask_2d_soft * fg_rgb + (1.0 - mask_2d_soft) * bg_style_rgb
                img_style_bgr = cv2.cvtColor((final_style_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                             cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(out_train_style_bg, f"recolor_train_{idx:04d}.png"), img_style_bgr)

                if has_orig_bg:
                    bg_orig_rgb = render(cam, orig_gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)
                    final_orig_bg = mask_2d_soft * fg_rgb + (1.0 - mask_2d_soft) * bg_orig_rgb
                    img_orig_bgr = cv2.cvtColor(
                        (final_orig_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(out_train_orig_bg, f"recolor_train_{idx:04d}.png"), img_orig_bgr)

            # =================== B) Render Video Views ===================
            video_cams = self.get_video_cameras(n_frames=120)
            for idx, cam in tqdm(enumerate(video_cams), desc="Recoloring Video Views"):
                x_embed, d_embed = self.get_kan_inputs(cam)
                infer_chunk_size = 2 ** 19
                valid_rgb_list = []
                for i in range(0, x_embed.shape[0], infer_chunk_size):
                    x_chunk = x_embed[i: i + infer_chunk_size]
                    geo_chunk = self.geo_feat[i: i + infer_chunk_size]
                    d_chunk = d_embed[i: i + infer_chunk_size]
                    _, rgb_chunk = self.palette_net(x_chunk, geo_chunk, d_chunk)
                    valid_rgb_list.append(rgb_chunk)

                pal_rgb = torch.cat(valid_rgb_list, dim=0)

                # 视频视角 Mask 同理处理
                v_mask_path = os.path.join(video_mask_dir, f"video_mask_{idx:04d}.png")
                if os.path.exists(v_mask_path):
                    b_img = cv2.imread(v_mask_path, cv2.IMREAD_GRAYSCALE)
                    b_img = cv2.resize(b_img, (cam.image_width, cam.image_height), interpolation=cv2.INTER_NEAREST)

                    b_img = cv2.dilate(b_img, dilate_kernel, iterations=1)
                    b_img = cv2.GaussianBlur(b_img, blur_ksize, 0)

                    mask_2d_soft = torch.from_numpy(b_img).float().to(self.device).unsqueeze(0) / 255.0
                else:
                    mask_2d_soft = torch.ones((1, cam.image_height, cam.image_width), device=self.device)

                res_fg = render(cam, self.gaussians, self.pipe, self.bg_color, override_color=pal_rgb)
                fg_rgb = res_fg["render"].clamp(0, 1)

                bg_style_rgb = render(cam, self.gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)

                # ✨ 视频视角也使用 Alpha 混合
                final_style_bg = mask_2d_soft * fg_rgb + (1.0 - mask_2d_soft) * bg_style_rgb
                img_style_bgr = cv2.cvtColor((final_style_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                             cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(out_video_style_bg, f"recolor_video_{idx:04d}.png"), img_style_bgr)

                if has_orig_bg:
                    bg_orig_rgb = render(cam, orig_gaussians, self.pipe, self.bg_color)["render"].clamp(0, 1)
                    final_orig_bg = mask_2d_soft * fg_rgb + (1.0 - mask_2d_soft) * bg_orig_rgb
                    img_orig_bgr = cv2.cvtColor(
                        (final_orig_bg.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(out_video_orig_bg, f"recolor_video_{idx:04d}.png"), img_orig_bgr)

        print(
            f"-> ✨ Stage 6 Finished! Check 'stage6_recolored' for 'OrigBG_StyleFG' and 'StyleBG_StyleFG' folders.")

    # ==================== STAGE 7 (Reference-Guided Color Transfer) ===================

    def stage7_reference_transfer(self):
        """
        Stage 7:
        1) 从原图 -> 编辑参考图拟合鲁棒的二次颜色映射；
        2) 把颜色映射施加到当前 3DGS 的基础前景渲染，构造与当前模型兼容的目标图；
        3) 在 Oklab 空间校准参考图的亮度/色度分布；
        4) 使用有界最小二乘初始化调色板；
        5) 固定空间权重，只优化 Kx3 调色板，重点约束色度和少量高光/暗部颜色。
        """
        print(
            f"\n>> [Stage 7] 高精度参考图颜色迁移 "
            f"(鲁棒颜色映射 + Oklab 调色板优化) into {self.out_base}..."
        )

        # ============================================================
        # 可调参数
        # ============================================================
        use_stage3_mask_intersection = True
        erode_kernel_size = 5

        # 原图 -> 参考图的二次颜色映射
        poly_ridge = 2e-3
        poly_irls_steps = 6
        poly_max_samples = 150000

        # 将模型兼容目标的颜色统计向参考图靠拢
        lightness_stat_strength = 0.20
        chroma_stat_strength = 0.85
        direct_lightness_blend = 0.05 # change if lightness too high！！！
        direct_chroma_blend = 0.20

        # 有界最小二乘初始化
        palette_init_prior = 2e-3

        # 调色板非线性精修
        optimize_steps = 900
        optimize_lr = 3e-2
        max_opt_pixels = 180000
        early_stop_patience = 140

        # 损失权重：颜色不像时，优先调高 loss_chroma_weight
        loss_rgb_weight = 1.00
        loss_chroma_weight = 2.80
        loss_lightness_weight = 0.35
        loss_stats_weight = 0.55
        loss_init_prior_weight = 0.002
        loss_old_prior_weight = 0.0002

        # 权重覆盖过低的像素不参与求解
        min_weight_sum = 1e-4
        save_debug_images = True
        random_seed = 2026

        rng = np.random.default_rng(random_seed)

        # ============================================================
        # 内部工具函数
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

            # identity prior：无编辑时保持 RGB 恒等映射
            identity_beta = np.zeros((10, 3), dtype=np.float64)
            identity_beta[1, 0] = 1.0
            identity_beta[2, 1] = 1.0
            identity_beta[3, 2] = 1.0

            robust_weights = np.ones_like(base_weights)
            beta = identity_beta.copy()
            eye = np.eye(features.shape[1], dtype=np.float64)

            # 常数项不应被过强约束，二次项适当增强正则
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

            # 参考图与模型同视角时，少量直接注入参考色度，可避免紫蓝高光被平均掉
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
        # 0. 检查参考图与视角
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
        # 1. 获取调色前原图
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
        # 2. SAM 选择前景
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
                        f"Mask {mask_idx}/{len(masks)-1} | s=Save | a/d=Switch",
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
        # 3. 加载调色板网络并渲染权重
        # ============================================================
        palette_path = os.path.join(
            self.out_base,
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

        # W*C 是 Stage 6 更换 palette 后的线性前景表达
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

        # 所有拟合都在 3DGS 原生分辨率完成，避免上采样权重造成误差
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
        # 4. 构造可靠掩码
        # ============================================================
        stage3_mask = None
        stage3_mask_path = os.path.join(
            self.out_base,
            "stage3_bmask",
            f"bmask_{view_idx:04d}.png",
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

        # 内部像素和覆盖充分的像素权重大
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
        # 5. 原图 -> 编辑参考图：鲁棒颜色映射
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

        # 将编辑映射施加到当前模型的基础前景，而不是直接逼近真实参考图
        target_rgb = _apply_polynomial_map(
            linear_base_rgb,
            color_map_beta,
        )

        # Oklab 统计校准：重点恢复参考图更强的蓝色/紫色和稀有高光
        target_rgb = _calibrate_target_in_oklab(
            target_rgb,
            reference_rgb,
            safe_mask,
        )
        target_rgb[~safe_mask] = linear_base_rgb[~safe_mask]

        # 稀有颜色（高光、深色裂纹）获得更高权重，避免被大面积中间蓝平均掉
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
        # 6. 有界最小二乘初始化 palette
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
        # 7. 在 Oklab 空间精修 Kx3 调色板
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

            # 色度统计比亮度统计更重要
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
        # 8. 评估和保存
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
            self.out_base,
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
            self.out_base,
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
                self.out_base,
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
        # 9. 自动触发 Stage 6
        # ============================================================
        print(
            "-> 8. 自动触发 Stage 6，使用新调色板重渲染。"
        )
        # self.stage6_advanced_recoloring_blur()
        self.stage6_advanced_recoloring()

if __name__ == "__main__":
    parser = ArgumentParser(description="Karf on 3DGS Full Pipeline")
    lp = ModelParams(parser)
    parser.add_argument("--netwidth", type=int, default=64)
    parser.add_argument("--interval", type=int, default=6)
    parser.add_argument("--num_seman_class", type=int, default=2)
    parser.add_argument("--orig_model_path", type=str, default="",
                        help="Path to original unstylized 3DGS model for background compositing")

    # [新增] 接收参考图片的路径
    parser.add_argument("--ref_image", type=str, default="", help="Path to the reference 2D image for recoloring")

    # Options: 1, 2, 3, 4, 5, 6, 7 or all
    parser.add_argument("--stage", type=str, default="all", help="Running stage: 1, 2, 3, 4, 5, 6, 7 or all")

    args = get_combined_args(parser)
    pipeline = KaRFPipeline(args, lp)
    run_all = (args.stage == "all")

    if run_all or args.stage == "1":
        pipeline.stage1_render_refs()
    if run_all or args.stage == "2":
        pipeline.stage2_interactive_segmentation()
    if run_all or args.stage == "3":
        pipeline.stage3_train_seman()
    if run_all or args.stage == "4":
        pipeline.stage4_extract_features_and_palettes()
    if run_all or args.stage == "5":
        pipeline.stage5_train_palette()
    if run_all or args.stage == "6":
        pipeline.stage6_advanced_recoloring()
        # pipeline.stage6_advanced_recoloring_blur()
    if args.stage == "7":
        pipeline.stage7_reference_transfer()

    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair --stage all --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --stage all --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --stage 1 --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --stage 2 --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --stage 3 --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --stage 4 --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --stage 5 --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/blender/chair -m output/model_chair_stylized --orig_model_path output/model_chair --stage 6 --resolution 1 --interval 4
    # python karf_pipeline.py -s ./data/mip/counter -m output/model_counter --stage 7 --resolution 4 --interval 4 --ref_image /home/cwd/桌面/kags/pipeline_output/counter/022.png