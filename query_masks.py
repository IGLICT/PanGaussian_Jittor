"""Transfer a foreground/background prompt to other registered camera views."""

import argparse
from pathlib import Path

import numpy as np
import jittor as jt
from PIL import Image

from pangaussian.scene_io import FrozenScene, read_views


def scores(features, coords, positive, negative, decay):
    def similarity(f, x, anchors):
        af, ax = anchors
        delta = x[:, None, :] - ax[None, :, :]
        dist = delta.sqr().sum(2).sqrt()
        return (f @ af.t() + 1) * (-decay * dist).exp()

    size = max(1, 2_000_000 // max(len(positive[0]), len(negative[0])))
    blocks = []
    for start in range(0, len(features), size):
        f, x = features[start : start + size], coords[start : start + size]
        values = jt.sort(similarity(f, x, positive), dim=1)[0]
        index = (values.shape[1] - 1) * 0.95
        low, high = int(np.floor(index)), int(np.ceil(index))
        pos = values[:, low] + (index - low) * (values[:, high] - values[:, low])
        neg = similarity(f, x, negative).max(1)
        blocks.append((pos - 0.15 * neg).sync())
    return jt.concat(blocks)


def prompt(path, view):
    with Image.open(path) as image:
        if image.size != (view.width, view.height):
            raise ValueError(f"Prompt {path} must match the reference image dimensions")
        return jt.array(np.asarray(image.convert("L")) > 128).flatten()


@jt.no_grad()
def run(a):
    views = {v.name: v for v in read_views(a.scene)}
    reference = views[a.reference]
    selected = [views[n] for n in a.views] if a.views else list(views.values())
    if any(Path(v.name).is_absolute() or ".." in Path(v.name).parts for v in selected):
        raise ValueError("Camera names must be relative image paths")
    feature_path = a.model / f"hierarchy_level/level_{a.level}/features.npy"
    if feature_path.is_file():
        scene = FrozenScene(a.scene / "point_cloud.ply", stream_vertices=True)
        raw = np.load(feature_path, mmap_mode="c", allow_pickle=False)
        if raw.shape != (len(scene.xyz), 16):
            raise ValueError("Expected a 16-dimensional feature for each Gaussian")
        features = jt.array(np.asarray(raw)).float32()
    else:
        # Historical releases store geometry and features together in the level PLY.
        ply = a.model / f"point_cloud/level_{a.level}/Final/point_cloud.ply"
        if not ply.is_file():
            raise FileNotFoundError(f"No semantic field at {feature_path} or {ply}")
        scene = FrozenScene(ply, stream_vertices=True, load_semantics=True)
        features = scene.semantic_features
        del scene.semantic_features
    field = jt.normalize(features, dim=1)
    del features

    def render(v):
        features, xyz = scene.render_surface(v, field)
        return jt.normalize(features.flatten(1).t(), dim=1), xyz.reshape(-1, 3)

    f, x = render(reference)
    pos, neg = prompt(a.positive, reference), prompt(a.negative, reference)
    distinct = jt.logical_not(pos & neg)
    groups = []
    for marked in (pos & distinct, neg & distinct):
        ids = jt.where(marked)[0]
        if not len(ids):
            raise ValueError("Provide distinct foreground and background marks")
        if a.max_anchors and len(ids) > a.max_anchors:
            ids = ids[:: (len(ids) + a.max_anchors - 1) // a.max_anchors]
        groups.append((f[ids], x[ids]))
    medians = [
        float(np.median(scores(gf, gx, *groups, a.decay).numpy())) for gf, gx in groups
    ]
    threshold = (medians[0] + medians[1]) / 2
    del f, x
    for view in selected:
        features, xyz = render(view)
        mask = scores(features, xyz, *groups, a.decay) > threshold
        dest = a.output / (view.name + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(
            (mask.reshape(view.height, view.width).numpy().astype(np.uint8) * 255)
        ).save(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scene", "model", "positive", "negative", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--reference",
        required=True,
        help="reference camera name without its file extension",
    )
    p.add_argument(
        "--views",
        nargs="+",
        help="output camera names (default: all registered cameras)",
    )
    p.add_argument("--level", type=int, default=0)
    p.add_argument(
        "--decay", type=float, default=0.5, help="spatial decay per scene unit"
    )
    p.add_argument(
        "--max-anchors",
        type=int,
        default=0,
        help="optional cap per prompt; 0 uses all marked pixels",
    )
    args = p.parse_args()
    if args.max_anchors < 0 or args.decay < 0 or args.level < 0:
        p.error("anchor count, decay and level must be nonnegative")
    run(args)
