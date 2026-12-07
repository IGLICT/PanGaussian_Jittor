"""Frozen 3DGS scene, COLMAP cameras and the original maximum-weight rasterizer."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import jittor as jt
from .raster import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    frozen_opacity,
    frozen_shape,
)
from PIL import Image
from plyfile import PlyData, PlyElement
from utils import read_write_model as colmap
from utils.graphics_utils import getProjectionMatrix


@dataclass
class View:
    name: str
    width: int
    height: int
    raster: GaussianRasterizer


def read_views(scene, stride=1, exclude=()):
    sparse = scene / "sparse" / "0"
    if (sparse / "images.bin").is_file():
        poses = colmap.read_images_binary(sparse / "images.bin", read_points=False)
        intrinsics = colmap.read_cameras_binary(sparse / "cameras.bin")
    else:
        poses = colmap.read_images_text(sparse / "images.txt", read_points=False)
        intrinsics = colmap.read_cameras_text(sparse / "cameras.txt")
    sizes = None
    size_manifest = scene / "image_sizes.json"
    if not (scene / "images").is_dir() and size_manifest.is_file():
        # Prepared-mask training and interactive queries only need the registered
        # image dimensions. The manifest is measured from the original RGBs.
        sizes = json.loads(size_manifest.read_text())
    views = []
    ordered = sorted(
        poses.values(),
        key=lambda p: [
            int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)
        ],
    )
    for pose in ordered[::stride]:
        name = str(Path(pose.name).with_suffix(""))
        if name in exclude:
            continue
        camera = intrinsics[pose.camera_id]
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model == "SIMPLE_PINHOLE":
            fx, cx, cy = camera.params
            fy = fx
        else:
            raise ValueError(f"Use undistorted COLMAP cameras, got {camera.model}")
        if sizes is None:
            with Image.open(scene / "images" / pose.name) as im:
                w, h = im.size
        else:
            w, h = sizes[pose.name]
            if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
                raise ValueError(f"Invalid registered image dimensions for {pose.name}")
        tanx, tany = camera.width / (2 * fx), camera.height / (2 * fy)
        proj = getProjectionMatrix(
            0.01, 100.0, 2 * math.atan(tanx), 2 * math.atan(tany)
        )
        proj[0, 2] = 2 * cx / camera.width - 1
        proj[1, 2] = 2 * cy / camera.height - 1
        world = np.eye(4, dtype=np.float32)
        world[:3, :3] = colmap.qvec2rotmat(pose.qvec)
        world[:3, 3] = pose.tvec
        settings = GaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=tanx,
            tanfovy=tany,
            bg=jt.zeros((3,)),
            scale_modifier=1.0,
            viewmatrix=jt.array(world.T.copy()),
            projmatrix=jt.array((proj @ world).T.copy()),
            sh_degree=0,
            campos=jt.array(np.linalg.inv(world)[:3, 3].copy()),
            prefiltered=False,
            debug=False,
        )
        views.append(View(name, w, h, GaussianRasterizer(settings)))
    return views


class FrozenScene:
    def __init__(self, path, *, stream_vertices=False, load_semantics=False):
        self.path = Path(path)
        self.vertices = PlyData.read(str(self.path))["vertex"].data
        vertices = self.vertices
        fields = {
            "xyz": ("x", "y", "z"),
            "scales": [f"scale_{j}" for j in range(3)],
            "rotation": [f"rot_{j}" for j in range(4)],
            "opacity": ["opacity"],
            "colors": [f"f_dc_{j}" for j in range(3)],
        }
        if load_semantics:
            columns = [f"segfeat_{i}" for i in range(16)]
            if not set(columns).issubset(vertices.dtype.names):
                raise ValueError(f"Expected 16 segfeat columns in {self.path}")
            fields["semantic_features"] = columns
        n = len(vertices)
        use_windows = stream_vertices and isinstance(vertices, np.memmap)
        for name, columns in fields.items():
            # Read only this attribute in each window of the structured PLY.
            packed = np.empty((n, len(columns)), dtype=np.float32)
            for start in range(0, n, 65536):
                end = min(start + 65536, n)
                block = (
                    vertex_window(vertices, start, end)
                    if use_windows
                    else vertices[start:end]
                )
                for j, key in enumerate(columns):
                    packed[start:end, j] = block[key]
            setattr(self, name, jt.array(packed).stop_grad().sync())
        self.scales, self.rotation = frozen_shape(self.scales, self.rotation)
        self.opacity = frozen_opacity(self.opacity)
        self.colors = (self.colors * 0.28209479 + 0.5).maximum(0)
        self.screen = jt.zeros_like(self.xyz)
        if use_windows:
            self.vertices = None

    def render(self, view, features=None):
        result = self._rasterize(view, features, self.colors)
        return result[2], result[3], result[-1]

    def _rasterize(self, view, features, colors):
        return view.raster(
            means3D=self.xyz,
            means2D=self.screen,
            opacities=self.opacity,
            colors_precomp=colors,
            scales=self.scales,
            rotations=self.rotation,
            extra_attrs=features,
        )

    @jt.no_grad()
    def render_surface(self, view, features):
        """Backproject opacity-normalized rendered depth along each pixel's camera ray."""
        cfg = view.raster.raster_settings
        vm = cfg.viewmatrix
        z = self.xyz @ vm[:3, 2] + vm[3, 2]
        channels = jt.stack((z, jt.ones_like(z), jt.zeros_like(z)), dim=1)
        rgb, _, _, _, _, rendered = self._rasterize(view, features, channels)
        # Black background gives sum(w*z) and sum(w) in the first two channels.
        z_sum, opacity = rgb[:2]
        depth = z_sum / opacity.maximum(1e-8)
        proj = jt.array(
            np.linalg.solve(vm.numpy(), cfg.projmatrix.numpy()).astype("f4")
        )
        x = (jt.arange(view.width) + 0.5) * (2 / view.width) - 1
        y = (jt.arange(view.height) + 0.5) * (2 / view.height) - 1
        xx = (x - proj[2, 0]) * cfg.tanfovx
        yy = (y - proj[2, 1]) * cfg.tanfovy
        ray = jt.stack(
            (xx.expand_as(depth), yy[:, None].expand_as(depth), jt.ones_like(depth)),
            dim=-1,
        )
        world = cfg.campos + depth[..., None] * (ray @ vm[:3, :3].t())
        world = jt.where(opacity[..., None] > 0, world, 0)
        return rendered, world

    def write_features(self, path, features):
        """Preserve trained geometry/appearance and emit a legacy GUI-compatible PLY."""
        path.parent.mkdir(parents=True, exist_ok=True)
        vertices = self.vertices
        if vertices is None:
            vertices = PlyData.read(str(self.path), mmap="r")["vertex"].data
        base = [key for key in vertices.dtype.names if not key.startswith("segfeat_")]
        dims = [f"segfeat_{i}" for i in range(features.shape[1])]
        dtype = [(k, vertices.dtype[k]) for k in base] + [(k, "f4") for k in dims]
        # plyfile describes the header from the dtype and count. A broadcast
        # view provides both without allocating a scene-sized vertex buffer.
        dtype = np.dtype(dtype).newbyteorder("<")
        buffer = np.empty(min(32768, len(vertices)), dtype=dtype)
        placeholder = np.broadcast_to(np.empty(1, dtype=dtype), (len(vertices),))
        header = PlyData(
            [PlyElement.describe(placeholder, "vertex")], byte_order="<"
        ).header
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as output:
            output.write((header + "\n").encode("ascii"))
            for start in range(0, len(vertices), 32768):
                stop = min(start + 32768, len(vertices))
                batch = buffer[: stop - start]
                source = vertices[start:stop]
                if self.vertices is None:
                    source = vertex_window(vertices, start, stop)
                for k in base:
                    batch[k] = source[k]
                for i, k in enumerate(dims):
                    batch[k] = features[start:stop, i]
                batch.tofile(output)
        tmp.replace(path)


def vertex_window(vertices, start, stop):
    """Map just these contiguous binary PLY records so earlier pages can leave RSS."""
    return np.memmap(
        vertices.filename,
        dtype=vertices.dtype,
        mode="r",
        offset=vertices.offset + start * vertices.dtype.itemsize,
        shape=(stop - start,),
    )
