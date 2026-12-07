"""Jittor operators for tiled Gaussian splatting and frozen-view ray sampling."""

import ctypes
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jittor as jt

jt.flags.use_cuda = 1
ROOT = Path(__file__).resolve().parent.parent / "rasterizer"
LIB = ROOT / "libpangaussian_jt.so"
HEADER = '#include "cuda_rasterizer/rasterizer_impl.h"\n#include "sample_rays.cuh"\n'
OPTIONS = {
    f'FLAGS: -I"{ROOT}" -I"{ROOT}/cuda_rasterizer" -L"{ROOT}" -lpangaussian_jt': 1
}


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: jt.Var
    scale_modifier: float
    viewmatrix: jt.Var
    projmatrix: jt.Var
    sh_degree: int
    campos: jt.Var
    prefiltered: bool = False
    debug: bool = False


@lru_cache(maxsize=1)
def library():
    if not LIB.is_file():
        raise RuntimeError(
            "Build the PanGaussian CUDA kernels with bash rasterizer/build.sh"
        )
    lib = ctypes.CDLL(str(LIB))
    for name in ("pg_geometry_bytes", "pg_bin_bytes", "pg_image_bytes"):
        func = getattr(lib, name)
        func.argtypes = [ctypes.c_int]
        func.restype = ctypes.c_size_t
    return lib


def kernel(shapes, types, inputs, code, **data):
    with jt.flag_scope(compile_options=OPTIONS):
        return jt.code(
            shapes,
            types,
            inputs,
            cuda_header=HEADER,
            cuda_src=code,
            data={key: float(value) for key, value in data.items()},
        )


def frozen_shape(log_scales, quaternions):
    return kernel(
        [log_scales.shape, quaternions.shape],
        ["float32", "float32"],
        [log_scales, quaternions],
        "CudaRasterizer::activateShape(in0_shape0, in0_p, in1_p, out0_p, out1_p);",
    )


def frozen_opacity(logits):
    (opacity,) = kernel(
        [logits.shape],
        ["float32"],
        [logits],
        "CudaRasterizer::activateOpacity(in0_shape0, in0_p, out0_p);",
    )
    return opacity


def project(cfg, xyz, sh, colors, opacity, scales, rot):
    n = xyz.shape[0]
    if not n:
        raise ValueError("The Gaussian scene is empty")
    geom, radii, count = kernel(
        [(library().pg_geometry_bytes(n),), (n,), (1,)],
        ["uint8", "int32", "int32"],
        [
            xyz,
            sh,
            colors,
            opacity,
            scales,
            rot,
            cfg.viewmatrix,
            cfg.projmatrix,
            cfg.campos,
        ],
        """
        int count = CudaRasterizer::Rasterizer::prepare((char*)out0_p, in0_shape0,
            data["degree"], in1_shape1, data["w"], data["h"], in0_p,
            in1_shape0 ? in1_p : nullptr, in2_shape0 ? in2_p : nullptr, in3_p, in4_p,
            data["scale"], in5_p, in6_p, in7_p, in8_p, data["tx"], data["ty"], out1_p);
        cudaMemcpy(out2_p, &count, sizeof(int), cudaMemcpyHostToDevice);
        """,
        degree=cfg.sh_degree,
        w=cfg.image_width,
        h=cfg.image_height,
        scale=cfg.scale_modifier,
        tx=cfg.tanfovx,
        ty=cfg.tanfovy,
    )
    return geom, radii, int(count.item())


class Splat(jt.Function):
    def execute(self, xyz, screen, opacity, scales, rot, sh, colors, attrs, cfg):
        geom, radii, count = project(cfg, xyz, sh, colors, opacity, scales, rot)
        w, h, n, channels = (
            cfg.image_width,
            cfg.image_height,
            xyz.shape[0],
            attrs.shape[1],
        )
        bins, image, rgb, pid, weight, point_weight, extra = kernel(
            [
                (library().pg_bin_bytes(count),),
                (library().pg_image_bytes(w * h),),
                (3, h, w),
                (h, w),
                (h, w),
                (n,),
                (max(channels, 1), h, w),
            ],
            ["uint8", "uint8", "float32", "int32", "float32", "float32", "float32"],
            [geom, radii, cfg.bg, colors, attrs],
            """
            cudaMemset(out5_p, 0, out5->size);
            if (!in4_shape1) cudaMemset(out6_p, 0, out6->size);
            CudaRasterizer::Rasterizer::draw((char*)in0_p, (char*)out0_p, (char*)out1_p,
                in1_shape0, data["count"], out2_shape2, out2_shape1, in4_shape1,
                in2_p, in3_shape0 ? in3_p : nullptr, in4_shape1 ? in4_p : nullptr,
                in1_p, out2_p, in4_shape1 ? out6_p : nullptr, out3_p, out4_p, out5_p, false);
            """,
            count=count,
        )
        self.saved = (
            cfg,
            xyz,
            sh,
            colors,
            scales,
            rot,
            attrs,
            radii,
            geom,
            bins,
            image,
            count,
        )
        return rgb, radii, pid, weight, point_weight, extra

    def grad(self, d_rgb, _radii, _pid, _weight, _point_weight, d_extra):
        cfg, xyz, sh, colors, scales, rot, attrs, radii, geom, bins, image, count = (
            self.saved
        )
        n, h, w = xyz.shape[0], cfg.image_height, cfg.image_width
        d_rgb = jt.zeros((3, h, w)) if d_rgb is None else d_rgb
        d_extra = (
            jt.zeros((max(1, attrs.shape[1]), h, w)) if d_extra is None else d_extra
        )
        shapes = [
            (n, 3),
            (n, 2, 2),
            (n, 1),
            (n, 3),
            (n, 3),
            (n, 6),
            sh.shape,
            (n, 3),
            (n, 4),
            attrs.shape,
        ]
        clear = "\n".join(
            f"if (out{i}->size) cudaMemset(out{i}_p, 0, out{i}->size);"
            for i in range(10)
        )
        screen, _, opacity, dc, pos, _, d_sh, scaling, rotation, features = kernel(
            shapes,
            ["float32"] * len(shapes),
            [
                xyz,
                sh,
                colors,
                scales,
                rot,
                attrs,
                cfg.bg,
                cfg.viewmatrix,
                cfg.projmatrix,
                cfg.campos,
                radii,
                geom,
                bins,
                image,
                d_rgb,
                d_extra,
            ],
            clear
            + """
            CudaRasterizer::Rasterizer::backward(in0_shape0, data["degree"], in1_shape1, data["count"],
                in5_shape1, in6_p, in14_shape2, in14_shape1, in0_p, in1_shape0 ? in1_p : nullptr,
                in2_shape0 ? in2_p : nullptr, in3_p, data["scale"], in4_p, nullptr,
                in5_shape1 ? in5_p : nullptr, in7_p, in8_p, in9_p, data["tx"], data["ty"],
                in10_p, (char*)in11_p, (char*)in12_p, (char*)in13_p, in14_p,
                in5_shape1 ? in15_p : nullptr, out0_p, out1_p, out2_p, out3_p, out4_p, out5_p,
                in1_shape0 ? out6_p : nullptr, out7_p, out8_p, in5_shape1 ? out9_p : nullptr, false);
            """,
            degree=cfg.sh_degree,
            count=count,
            scale=cfg.scale_modifier,
            tx=cfg.tanfovx,
            ty=cfg.tanfovy,
        )
        return (
            pos,
            screen,
            opacity,
            scaling,
            rotation,
            d_sh if sh.shape[0] else None,
            dc if colors.shape[0] else None,
            features if attrs.shape[1] else None,
            None,
        )


class GaussianRasterizer:
    def __init__(self, raster_settings):
        self.raster_settings = raster_settings

    def __call__(
        self,
        *,
        means3D,
        means2D,
        opacities,
        scales,
        rotations,
        shs=None,
        colors_precomp=None,
        extra_attrs=None,
    ):
        if (shs is None) == (colors_precomp is None):
            raise ValueError("Provide spherical harmonics or precomputed RGB")
        if extra_attrs is not None and tuple(extra_attrs.shape) != (
            means3D.shape[0],
            16,
        ):
            raise ValueError("Expected one 16-dimensional feature per Gaussian")
        return Splat.apply(
            means3D,
            means2D,
            opacities,
            scales,
            rotations,
            jt.empty((0, 0, 3)) if shs is None else shs,
            jt.empty((0, 3)) if colors_precomp is None else colors_precomp,
            jt.empty((0, 0)) if extra_attrs is None else extra_attrs,
            self.raster_settings,
        )


def frozen_geometry(scene, cfg):
    geom, radii, count = project(
        cfg,
        scene.xyz,
        jt.empty((0, 0, 3)),
        scene.colors,
        scene.opacity,
        scene.scales,
        scene.rotation,
    )
    n = scene.xyz.shape[0]
    w, h = cfg.image_width, cfg.image_height
    tiles = ((w + 15) // 16) * ((h + 15) // 16)
    _, _, ranges, order, xy, conic = kernel(
        [
            (library().pg_bin_bytes(count),),
            (library().pg_image_bytes(tiles),),
            (tiles, 2),
            (count,),
            (n, 2),
            (n, 4),
        ],
        ["uint8", "uint8", "int32", "int32", "float32", "float32"],
        [geom, radii],
        """
        auto g = (char*)in0_p, b = (char*)out0_p, im = (char*)out1_p;
        CudaRasterizer::Rasterizer::draw(g,b,im,in1_shape0,out3_shape0,data["w"],data["h"],0,
            nullptr,nullptr,nullptr,in1_p,nullptr,nullptr,nullptr,nullptr,nullptr,true);
        auto gs = CudaRasterizer::GeometryState::fromChunk(g, in1_shape0);
        auto bs = CudaRasterizer::BinningState::fromChunk(b, out3_shape0);
        auto is = CudaRasterizer::ImageState::fromChunk(im, out2_shape0);
        cudaMemcpy(out2_p,is.ranges,out2->size,cudaMemcpyDeviceToDevice);
        if (out3->size) cudaMemcpy(out3_p,bs.point_list,out3->size,cudaMemcpyDeviceToDevice);
        cudaMemcpy(out4_p,gs.means2D,out4->size,cudaMemcpyDeviceToDevice);
        cudaMemcpy(out5_p,gs.conic_opacity,out5->size,cudaMemcpyDeviceToDevice);
        """,
        w=w,
        h=h,
    )
    visible = jt.where(radii > 0)[0].int32()
    remap = jt.zeros((n,), "int32")
    remap[visible] = jt.arange(visible.shape[0])
    return ranges, remap[order], visible, xy[visible], conic[visible]


def sampled_weights(view, pixels, geometry):
    pixels = pixels.int32()
    n = pixels.shape[0]
    inputs = [pixels, *geometry]
    args = 'in0_shape0, data["w"], data["h"], in0_p, (const int2*)in1_p, in2_p, in3_p, (const float2*)in4_p, (const float4*)in5_p'
    (counts,) = kernel(
        [(n,)],
        ["int32"],
        inputs,
        f"if(in0_shape0) ray_weights<false><<<(in0_shape0+3)/4,128>>>({args},out0_p,nullptr,nullptr,nullptr,nullptr);",
        w=view.width,
        h=view.height,
    )
    starts = jt.concat([jt.zeros((1,), "int64"), counts.int64().cumsum(0)])
    total = int(starts[-1].item())
    if not total:
        return jt.empty((0,), "int32"), starts, jt.empty((0,)), jt.empty((0,), "int32")
    ids, weights, rows = kernel(
        [(total,), (total,), (total,)],
        ["int32", "float32", "int32"],
        [*inputs, starts],
        f"ray_weights<true><<<(in0_shape0+3)/4,128>>>({args},nullptr,(const int64_t*)in6_p,out0_p,out1_p,out2_p);",
        w=view.width,
        h=view.height,
    )
    return ids, starts, weights, rows
