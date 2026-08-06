#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import os
from argparse import ArgumentParser
from os import makedirs

import numpy as np
import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.general_utils import safe_state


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
    return np.stack([vec0, vec1, vec2, pos], axis=1)


def poses_avg(poses):
    hwf = poses[0, :3, -1:]
    center = poses[:, :3, 3].mean(axis=0)
    vec2 = normalize(poses[:, :3, 2].sum(axis=0))
    up = poses[:, :3, 1].sum(axis=0)
    return np.concatenate([viewmatrix(vec2, up, center), hwf], axis=1)


def focus_point_fn(poses):
    directions = poses[:, :3, 2:3]
    origins = poses[:, :3, 3:4]
    m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
    mt_m = np.transpose(m, [0, 2, 1]) @ m
    return np.linalg.inv(mt_m.mean(axis=0)) @ (
        mt_m @ origins
    ).mean(axis=0)[:, 0]


def pad_poses(poses):
    bottom = np.broadcast_to(
        [0, 0, 0, 1.0],
        poses[..., :1, :4].shape,
    )
    return np.concatenate([poses[..., :3, :4], bottom], axis=-2)


def unpad_poses(poses):
    return poses[..., :3, :4]


def transform_poses_pca(poses):
    translations = poses[:, :3, 3]
    translation_mean = translations.mean(axis=0)
    centered = translations - translation_mean

    eigenvalues, eigenvectors = np.linalg.eig(centered.T @ centered)
    indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, indices]
    rotation = eigenvectors.T

    if np.linalg.det(rotation) < 0:
        rotation = np.diag(np.array([1, 1, -1])) @ rotation

    transform = np.concatenate(
        [rotation, rotation @ -translation_mean[:, None]],
        axis=-1,
    )
    poses_recentered = unpad_poses(transform @ pad_poses(poses))
    transform = np.concatenate(
        [transform, np.eye(4)[3:]],
        axis=0,
    )

    if poses_recentered.mean(axis=0)[2, 1] < 0:
        poses_recentered = (
            np.diag(np.array([1, -1, -1])) @ poses_recentered
        )
        transform = (
            np.diag(np.array([1, -1, -1, 1])) @ transform
        )

    scale_factor = 1.0 / np.max(
        np.abs(poses_recentered[:, :3, 3])
    )
    poses_recentered[:, :3, 3] *= scale_factor
    transform = (
        np.diag(np.array([scale_factor] * 3 + [1])) @ transform
    )

    return poses_recentered, transform


def integrate_weights_np(weights):
    cumulative = np.minimum(
        1,
        np.cumsum(weights[..., :-1], axis=-1),
    )
    shape = cumulative.shape[:-1] + (1,)
    return np.concatenate(
        [np.zeros(shape), cumulative, np.ones(shape)],
        axis=-1,
    )


def invert_cdf_np(u, t, weight_logits):
    weights = np.exp(weight_logits)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    cumulative_weights = integrate_weights_np(weights)
    return np.interp(u, cumulative_weights, t)


def sample_np(rand, t, weight_logits, num_samples):
    eps = np.finfo(np.float32).eps

    if not rand:
        u = np.linspace(0, 1.0 - eps, num_samples)
        u = np.broadcast_to(
            u,
            t.shape[:-1] + (num_samples,),
        )
    else:
        u_max = eps + (1 - eps) / num_samples
        max_jitter = (
            (1 - u_max) / (num_samples - 1) - eps
        )
        u = (
            np.linspace(0, 1 - u_max, num_samples)
            + np.random.rand(
                *t.shape[:-1],
                num_samples,
            )
            * max_jitter
        )

    return invert_cdf_np(u, t, weight_logits)


def generate_ellipse_path(
    poses,
    n_frames=120,
    const_speed=True,
    z_variation=0.0,
    z_phase=0.0,
):
    poses, transform = transform_poses_pca(poses)
    center = focus_point_fn(poses)
    offset = np.array([center[0], center[1], center[2] * 0])

    scale = np.percentile(
        np.abs(poses[:, :3, 3] - offset),
        90,
        axis=0,
    )
    low = -scale + offset
    high = scale + offset

    z_low = np.percentile(
        poses[:, :3, 3],
        10,
        axis=0,
    )
    z_high = np.percentile(
        poses[:, :3, 3],
        90,
        axis=0,
    )

    def get_positions(theta):
        return np.stack(
            [
                low[0]
                + (high - low)[0]
                * (np.cos(theta) * 0.5 + 0.5),
                low[1]
                + (high - low)[1]
                * (np.sin(theta) * 0.5 + 0.5),
                z_variation
                * (
                    z_low[2]
                    + (z_high - z_low)[2]
                    * (
                        np.cos(
                            theta + 2 * np.pi * z_phase
                        )
                        * 0.5
                        + 0.5
                    )
                ),
            ],
            axis=-1,
        )

    theta = np.linspace(
        0,
        2.0 * np.pi,
        n_frames + 1,
        endpoint=True,
    )
    positions = get_positions(theta)

    if const_speed:
        lengths = np.linalg.norm(
            positions[1:] - positions[:-1],
            axis=-1,
        )
        theta = sample_np(
            None,
            theta,
            np.log(lengths),
            n_frames + 1,
        )
        positions = get_positions(theta)

    positions = positions[:-1]

    average_up = poses[:, :3, 1].mean(axis=0)
    average_up = average_up / np.linalg.norm(average_up)
    up_axis = np.argmax(np.abs(average_up))
    up = np.eye(3)[up_axis] * np.sign(average_up[up_axis])

    render_poses = []
    for position in positions:
        render_pose = np.eye(4)
        render_pose[:3] = viewmatrix(
            position - center,
            up,
            position,
        )
        render_pose = np.linalg.inv(transform) @ render_pose
        render_pose[:3, 1:3] *= -1
        render_poses.append(np.linalg.inv(render_pose))

    return render_poses


def render_path_spiral(
    poses,
    n_frames=120,
    rotations=2,
    z_rate=0.5,
):
    camera_to_world = poses_avg(poses)
    up = normalize(poses[:, :3, 1].sum(axis=0))

    radii = np.percentile(
        np.abs(poses[:, :3, 3]),
        90,
        axis=0,
    )
    radii = np.array(list(radii) + [1.0])

    focus_point = focus_point_fn(poses)
    focal_distance = np.linalg.norm(
        camera_to_world[:3, 3] - focus_point
    )

    if focal_distance < 0.1:
        focal_distance = 1.5

    render_poses = []

    for theta in np.linspace(
        0.0,
        2.0 * np.pi * rotations,
        n_frames + 1,
    )[:-1]:
        position = np.dot(
            camera_to_world[:3, :4],
            np.array(
                [
                    np.cos(theta),
                    -np.sin(theta),
                    -np.sin(theta * z_rate),
                    1.0,
                ]
            )
            * radii,
        )

        direction = normalize(
            position
            - np.dot(
                camera_to_world[:3, :4],
                np.array([0, 0, -focal_distance, 1.0]),
            )
        )

        render_pose = np.eye(4)
        render_pose[:3] = viewmatrix(
            direction,
            up,
            position,
        )
        render_pose[:3, 1:3] *= -1
        render_poses.append(np.linalg.inv(render_pose))

    return render_poses


# ==========================================
# MiniCam
# ==========================================


class MiniCam:
    def __init__(
        self,
        width,
        height,
        fovy,
        fovx,
        znear,
        zfar,
        world_view_transform,
        full_proj_transform,
        projection_matrix,
    ):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        self.projection_matrix = projection_matrix
        self.camera_center = world_view_transform.inverse()[3, :3]


# ==========================================
# Build video cameras
# ==========================================


def is_blender_dataset(dataset):
    source_path = os.path.abspath(
        getattr(dataset, "source_path", "")
    )

    return (
        os.path.isfile(
            os.path.join(source_path, "transforms_train.json")
        )
        and os.path.isfile(
            os.path.join(source_path, "transforms_test.json")
        )
    )


def get_video_cameras(
    dataset,
    scene,
    n_frames=120,
):
    source_path_abs = os.path.abspath(
        getattr(dataset, "source_path", "")
    )

    is_blender = is_blender_dataset(dataset)

    # Blender: directly use the test cameras loaded from transforms_test.json.
    # The number of rendered views therefore equals the number of frames in
    # transforms_test.json, and --video_frames is ignored for Blender.
    if is_blender:
        test_cameras = list(scene.getTestCameras())

        if len(test_cameras) == 0:
            test_json_path = os.path.join(
                source_path_abs,
                "transforms_test.json",
            )
            raise RuntimeError(
                "Blender dataset was detected, but no test cameras "
                f"were loaded from {test_json_path}. Ensure that "
                "transforms_test.json exists and eval mode is enabled."
            )

        print(
            f"-> Using {len(test_cameras)} Blender test views "
            "from transforms_test.json for video rendering."
        )
        return test_cameras

    # LLFF / Mip-NeRF 360: generate a trajectory from training cameras.
    views = list(scene.getTrainCameras())

    if len(views) == 0:
        raise RuntimeError(
            "No training cameras are available for trajectory generation."
        )

    poses = []
    for view in views:
        world_to_camera = (
            view.world_view_transform
            .transpose(0, 1)
            .detach()
            .cpu()
            .numpy()
        )
        camera_to_world = np.linalg.inv(world_to_camera)
        camera_to_world[:, 1:3] *= -1
        poses.append(camera_to_world)

    poses = np.stack(poses, axis=0)

    source_path_lower = getattr(
        dataset,
        "source_path",
        "",
    ).lower()

    if "llff" in source_path_lower:
        print(
            f"-> Generating an LLFF spiral trajectory "
            f"with {n_frames} frames."
        )
        render_poses = render_path_spiral(
            poses,
            n_frames=n_frames,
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

    video_cameras = []
    base_camera = views[0]

    for pose in render_poses:
        world_to_camera = torch.as_tensor(
            pose,
            dtype=torch.float32,
            device="cuda",
        )
        world_view_transform = world_to_camera.transpose(0, 1)

        projection_matrix = base_camera.projection_matrix
        full_projection_transform = (
            world_view_transform.unsqueeze(0)
            .bmm(projection_matrix.unsqueeze(0))
            .squeeze(0)
        )

        video_cameras.append(
            MiniCam(
                width=base_camera.image_width,
                height=base_camera.image_height,
                fovy=base_camera.FoVy,
                fovx=base_camera.FoVx,
                znear=getattr(base_camera, "znear", 0.01),
                zfar=getattr(base_camera, "zfar", 100.0),
                world_view_transform=world_view_transform,
                full_proj_transform=full_projection_transform,
                projection_matrix=projection_matrix,
            )
        )

    return video_cameras


# ==========================================
# Rendering
# ==========================================


def render_video_set(
    model_path,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
):
    render_path = os.path.join(
        model_path,
        "video",
        f"ours_{iteration}",
        "renders",
    )
    makedirs(render_path, exist_ok=True)

    for index, view in enumerate(
        tqdm(views, desc="Rendering video views")
    ):
        rendering = render(
            view,
            gaussians,
            pipeline,
            background,
        )["render"]

        torchvision.utils.save_image(
            rendering,
            os.path.join(
                render_path,
                f"{index:05d}.png",
            ),
        )


def render_optional_set(
    model_path,
    name,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
):
    render_path = os.path.join(
        model_path,
        name,
        f"ours_{iteration}",
        "renders",
    )
    ground_truth_path = os.path.join(
        model_path,
        name,
        f"ours_{iteration}",
        "gt",
    )

    makedirs(render_path, exist_ok=True)
    makedirs(ground_truth_path, exist_ok=True)

    for index, view in enumerate(
        tqdm(views, desc=f"Rendering {name} views")
    ):
        rendering = render(
            view,
            gaussians,
            pipeline,
            background,
        )["render"]

        torchvision.utils.save_image(
            rendering,
            os.path.join(
                render_path,
                f"{index:05d}.png",
            ),
        )

        if hasattr(view, "original_image"):
            ground_truth = view.original_image[0:3, :, :]
            torchvision.utils.save_image(
                ground_truth,
                os.path.join(
                    ground_truth_path,
                    f"{index:05d}.png",
                ),
            )


def render_sets(
    dataset,
    iteration,
    pipeline,
    video_frames,
    render_train,
    render_test,
):
    with torch.no_grad():
        is_blender = is_blender_dataset(dataset)

        # Blender test cameras are only loaded when eval=True. This must be
        # set before Scene is created.
        if is_blender:
            setattr(dataset, "eval", True)

        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(
            dataset,
            gaussians,
            load_iteration=iteration,
            shuffle=False,
        )

        train_cameras = list(scene.getTrainCameras())
        test_cameras = list(scene.getTestCameras())

        print(
            f"Loaded {len(train_cameras)} train cameras "
            f"and {len(test_cameras)} test cameras."
        )

        background_color = (
            [1, 1, 1]
            if dataset.white_background
            else [0, 0, 0]
        )
        background = torch.tensor(
            background_color,
            dtype=torch.float32,
            device="cuda",
        )

        video_cameras = get_video_cameras(
            dataset=dataset,
            scene=scene,
            n_frames=video_frames,
        )

        render_video_set(
            model_path=dataset.model_path,
            iteration=scene.loaded_iter,
            views=video_cameras,
            gaussians=gaussians,
            pipeline=pipeline,
            background=background,
        )

        if render_train:
            render_optional_set(
                model_path=dataset.model_path,
                name="train",
                iteration=scene.loaded_iter,
                views=train_cameras,
                gaussians=gaussians,
                pipeline=pipeline,
                background=background,
            )

        if render_test:
            render_optional_set(
                model_path=dataset.model_path,
                name="test",
                iteration=scene.loaded_iter,
                views=test_cameras,
                gaussians=gaussians,
                pipeline=pipeline,
                background=background,
            )


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Render KaRF video views"
    )

    model = ModelParams(
        parser,
        sentinel=True,
    )
    pipeline = PipelineParams(parser)

    parser.add_argument(
        "--iteration",
        default=-1,
        type=int,
    )
    parser.add_argument(
        "--video_frames",
        default=120,
        type=int,
        help=(
            "Number of generated trajectory frames for LLFF/Mip-NeRF 360. "
            "Ignored for Blender, which uses transforms_test.json."
        ),
    )
    parser.add_argument(
        "--render_train",
        action="store_true",
    )
    parser.add_argument(
        "--render_test",
        action="store_true",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
    )

    args = get_combined_args(parser)

    print("Rendering " + args.model_path)
    safe_state(args.quiet)

    render_sets(
        dataset=model.extract(args),
        iteration=args.iteration,
        pipeline=pipeline.extract(args),
        video_frames=args.video_frames,
        render_train=args.render_train,
        render_test=args.render_test,
    )
