import math
from collections import defaultdict
from functools import lru_cache
from tempfile import TemporaryFile

import numpy as np
import jittor as jt
from jittor import nn
from scipy.spatial import cKDTree

from .random_stream import FieldRandomStream
from .sampled import sampled_features


def field_initialization(n, dims, membership, previous, rng):
    with jt.no_grad():
        proto = jt.normalize(rng.normal((membership.shape[0], dims)))
        if previous is None:
            # A community contributes once to each Gaussian it covers, independent
            # of the number of camera masks that voted for that membership.
            classes = np.repeat(
                np.arange(len(proto), dtype=np.int32), np.diff(membership.indptr)
            )
            points = jt.array(membership.indices.astype(np.int32, copy=False))
            sums = proto[jt.array(classes)].reindex_reduce(
                "add", [n, dims], ["@e0(i0)", "i1"], extras=[points]
            )
            random_field = jt.normalize(rng.normal((n, dims)))
            data = jt.where(
                sums.sqr().sum(1, keepdims=True) > 0, jt.normalize(sums), random_field
            )
        else:
            data = jt.array(np.asarray(previous))
            children = []
            for c in range(len(proto)):
                ids = membership.indices[
                    membership.indptr[c] : membership.indptr[c + 1]
                ]
                anchor = proto[c]
                if len(ids):
                    sample = jt.array(ids[:: max(1, len(ids) // 4096)].copy())
                    anchor = jt.normalize((data[sample].mean(0) + 0.5 * anchor)[None])[
                        0
                    ]
                children.append(anchor)
            proto = jt.stack(children)
        data.sync()
        proto.sync()
    return data.start_grad(), proto.stop_grad()


def balanced_proto_loss(feat, labels):
    classes, inv, nums = np.unique(labels, return_inverse=True, return_counts=True)
    inv = jt.array(inv.astype(np.int32)).stop_grad()
    nums = jt.array(nums.astype(np.float32)).stop_grad()
    means = (
        feat.reindex_reduce(
            "add", [len(classes), feat.shape[1]], ["@e0(i0)", "i1"], extras=[inv]
        )
        / nums[:, None]
    )
    spread = (
        (feat - means[inv])
        .norm(dim=1)
        .reindex_reduce("add", [len(classes)], ["@e0(i0)"], extras=[inv])
    )
    temperature = (
        (10 * spread / (nums * (nums + 1000.0).log())).clamp(0.5, 1.0).detach()
    )
    ce = nn.cross_entropy_loss(feat @ means.t() / temperature, inv, reduction="none")
    return (ce / nums[inv]).sum() / len(classes)


def optimize(
    scene,
    views,
    rows,
    ids,
    labels,
    membership,
    steps,
    batch,
    lr,
    seed,
    previous=None,
    views_per_step=2,
    scratch=None,
    sampler=None,
    balanced_pixels=False,
    squared_anchor=False,
):
    jt.set_global_seed(seed)
    rng = FieldRandomStream(seed)
    random = np.random.default_rng(seed)
    field, proto = field_initialization(len(labels), 16, membership, previous, rng)
    opt = jt.optim.Adam([field], lr=lr)
    by_view = defaultdict(list)
    for j, row in enumerate(rows):
        by_view[row.view].append(j)
    # Interleaved int32 records allow gathering the sampled pixel and label
    # together. Only one dense image target is allocated while building the file.
    ranges = {}
    class_ranges = {}
    total = 0
    with TemporaryFile(dir=scratch) as backing:
        for i in sorted(by_view):
            view = views[i]
            target = np.full(view.width * view.height, -1, np.int32)
            for j in sorted(by_view[i], key=lambda j: -len(rows[j].pixels)):
                target[rows[j].pixels] = ids[j]
            pix = np.flatnonzero(target >= 0).astype(np.int32)
            if balanced_pixels:
                pix = pix[np.argsort(target[pix], kind="stable")]
                _, starts, sizes = np.unique(
                    target[pix], return_index=True, return_counts=True
                )
                class_ranges[i] = (starts, sizes)
            np.stack((pix, target[pix]), axis=1).tofile(backing)
            ranges[i] = (total, len(pix))
            total += len(pix)
        if not total:
            raise ValueError("No usable image supervision")
        backing.flush()
        records = np.memmap(backing, mode="r", dtype=np.int32, shape=(total, 2))
    del by_view, target, pix
    valid = np.flatnonzero(labels >= 0).astype(np.int32)
    if not len(valid) or not ranges:
        raise ValueError("No usable graph supervision")
    # Mix uniform and class-balanced point samples so rare communities get updates.
    grouped = valid[np.argsort(labels[valid], kind="stable")]
    _, starts, sizes = np.unique(labels[grouped], return_counts=True, return_index=True)
    schedule = []
    log = []
    for step in range(steps):
        normalized = jt.normalize(field) if sampler is None else None
        rays = []
        feature_batches, label_batches = [], []
        for _ in range(min(views_per_step, len(ranges))):
            if not schedule:
                schedule = list(random.permutation(list(ranges)))
            i = schedule.pop()
            offset, count = ranges[i]
            sample = random.choice(
                count,
                size=min(max(1, batch // views_per_step), count),
                replace=False,
            )
            if balanced_pixels and len(sample) > 1:
                starts_view, sizes_view = class_ranges[i]
                # Keep half of the uniform draw and give small visible classes
                # equal probability in the other half of the pixel batch.
                k = len(sample) // 2
                classes_view = random.integers(len(starts_view), size=k)
                sample[:k] = starts_view[classes_view] + random.integers(
                    sizes_view[classes_view]
                )
            image_ids, image_labels = records[offset + sample].T
            image_ids = jt.array(image_ids.copy()).int32().stop_grad()
            if sampler is None:
                _, _, rendered = scene.render(views[i], normalized)
                feature_batches.append(
                    jt.normalize(rendered.flatten(1)[:, image_ids].t())
                )
                del rendered
            else:
                rays.append(sampler.weights(views[i], image_ids))
            label_batches.append(image_labels)
        classes = random.integers(len(starts), size=batch // 2)
        by_class = grouped[
            starts[classes]
            + (random.random(len(classes)) * sizes[classes]).astype(np.int64)
        ]
        uniform = valid[rng.indices(len(valid), batch - len(classes)).numpy()]
        sampled_points = np.concatenate([uniform, by_class]).astype(np.int32)
        y = labels[sampled_points]
        points = jt.array(sampled_points).stop_grad()
        if sampler is None:
            feat3 = normalized[points]
        else:
            feature_batches, feat3 = sampled_features(field, rays, points)
        loss2 = balanced_proto_loss(
            jt.concat(feature_batches), np.concatenate(label_batches)
        )
        loss3 = balanced_proto_loss(feat3, y)
        _, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
        residual = feat3 - proto[jt.array(y).int32()]
        distance = residual.sqr().sum(dim=1) if squared_anchor else residual.norm(dim=1)
        anchor = (distance / jt.array(counts[inv].astype(np.float32))).sum() / len(
            counts
        )
        weight = 0.5 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
        loss = loss2 + loss3 + weight * anchor
        if not np.isfinite(loss.item()):
            raise FloatingPointError(f"Nonfinite objective at step {step}")
        # Jittor adds epsilon before bias correction. Scale it so the corrected
        # second moment has the same 1e-8 denominator offset at every step.
        opt.eps = 1e-8 * math.sqrt(1 - opt.betas[1] ** (step + 1))
        opt.step(loss)
        jt.sync_all()
        del normalized, feature_batches, feat3, rays
        if step in (0, steps - 1) or (step + 1) % 50 == 0:
            entry = {
                "step": step + 1,
                "rendered": float(loss2.item()),
                "direct": float(loss3.item()),
                "anchor": float(anchor.item()),
                "anchor_weight": weight,
            }
            log.append(entry)
            print(entry, flush=True)
    del opt
    return jt.normalize(field.detach()), log


@lru_cache(maxsize=3)
def hdbscan_class(backend):
    if backend in ("auto", "cuml"):
        try:
            from cuml.cluster import HDBSCAN

            return HDBSCAN
        except ImportError:
            if backend == "cuml":
                raise
    elif backend != "cpu":
        raise ValueError(f"Unknown HDBSCAN backend {backend}")
    try:
        from hdbscan import HDBSCAN
    except ImportError:
        from sklearn.cluster import HDBSCAN
    return HDBSCAN


def cluster(
    xyz, features, voxel, limit, min_cluster, *, point_ids=None, backend="auto"
):
    if len(xyz) < min_cluster:
        return np.zeros(len(xyz), np.int32)
    origin = xyz.min(axis=0)
    while True:
        cells = np.floor((xyz - origin) / voxel).astype(np.int32)
        # Packed voxel keys permit one representative per occupied cell.
        span = cells.max(0).astype(np.int64) + 1
        keys = (cells[:, 0].astype(np.int64) * span[1] + cells[:, 1]) * span[2] + cells[
            :, 2
        ]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        first = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
        if np.count_nonzero(first) <= limit:
            idx = order[first]
            inv = np.empty(len(keys), np.int32)
            inv[order] = np.cumsum(first, dtype=np.int32) - 1
            break
        voxel *= 1.4
    del cells, keys, order, sorted_keys, first
    if len(idx) < min_cluster:
        return np.zeros(len(xyz), np.int32)
    estimator = hdbscan_class(backend)
    engine = estimator(
        min_cluster_size=min_cluster,
        min_samples=min(30, min_cluster - 1),
        cluster_selection_epsilon=0.1,
        allow_single_cluster=True,
        **(
            {"output_type": "numpy"} if estimator.__module__.startswith("cuml.") else {}
        ),
    )
    y = np.asarray(
        engine.fit_predict(features[idx if point_ids is None else point_ids[idx]]),
        dtype=np.int32,
    )
    ok = y >= 0
    if not ok.any():
        return np.full(len(xyz), -1, np.int32)
    if not ok.all():
        _, nn = cKDTree(xyz[idx[ok]]).query(xyz[idx[~ok]], workers=4)
        y[~ok] = y[ok][nn]
    return y[inv]
