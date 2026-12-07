"""Sample the original depth-sorted rays of a frozen 3DGS scene."""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import jittor as jt
from .raster import frozen_geometry, sampled_weights


class FrozenViews:
    def __init__(self, scene, scratch, budget_bytes, *, storage="disk"):
        if storage not in ("disk", "recompute"):
            raise ValueError(f"Unknown frozen-view storage mode: {storage}")
        self.storage = storage
        self.scene = scene
        self.scratch = Path(scratch)
        self.budget = budget_bytes
        self.resident = OrderedDict()
        self.bytes = 0
        self.saved = {}

    @jt.no_grad()
    def geometry(self, view):
        if view.name in self.resident:
            self.resident.move_to_end(view.name)
            return self.resident[view.name][0]
        if view.name not in self.saved:
            scene = self.scene
            s = view.raster.raster_settings
            arrays = frozen_geometry(scene, s)
            size = sum(t.numel() * np.dtype(str(t.dtype)).itemsize for t in arrays)
            if self.storage == "disk":
                path = self.scratch / f"frozen-{len(self.saved)}.bin"
                layout = []
                with path.open("wb") as stream:
                    for tensor in arrays:
                        # The CUDA traversal reads float2 and float4 vectors.
                        stream.write(bytes((-stream.tell()) % 16))
                        start = stream.tell()
                        tensor.numpy().tofile(stream)
                        layout.append(
                            (
                                start,
                                tuple(tensor.shape),
                                str(tensor.dtype),
                                tensor.numel() * np.dtype(str(tensor.dtype)).itemsize,
                            )
                        )
                self.saved[view.name] = path, layout
                size = layout[-1][0] + layout[-1][-1]
        else:
            path, layout = self.saved[view.name]
            arrays = [
                jt.array(
                    np.asarray(
                        np.memmap(
                            path, dtype=dtype, mode="r", offset=offset, shape=shape
                        )
                    )
                ).stop_grad()
                if size
                else jt.empty(shape, dtype)
                for offset, shape, dtype, size in layout
            ]
            size = layout[-1][0] + layout[-1][-1]
        if size <= self.budget:
            while self.bytes + size > self.budget:
                _, (_, old_size) = self.resident.popitem(last=False)
                self.bytes -= old_size
            self.resident[view.name] = (arrays, size)
            self.bytes += size
        return arrays

    def weights(self, view, pixels):
        return sampled_weights(view, pixels, self.geometry(view))


def sampled_features(field, rays, points):
    direct = jt.normalize(field[points])
    rendered = []
    for ids, starts, weights, rows in rays:
        pixels = starts.shape[0] - 1
        if ids.numel():
            contributions = jt.normalize(field[ids]) * weights[:, None]
            blend = contributions.reindex_reduce(
                "add", [pixels, field.shape[1]], ["@e0(i0)", "i1"], extras=[rows]
            )
        else:
            blend = jt.zeros((pixels, field.shape[1]))
        rendered.append(jt.normalize(blend))
    return rendered, direct
