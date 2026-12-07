"""Undo and redo edits to selected Gaussian rows without copying the scene."""

from dataclasses import dataclass

import numpy as np
import jittor as jt


@dataclass
class Edit:
    kind: str
    ids: np.ndarray
    values: np.ndarray
    before: int
    after: int

    @property
    def size(self):
        return self.ids.nbytes + self.values.nbytes


class EditHistory:
    def __init__(self):
        self.undo_stack = []
        self.redo_stack = []
        self.version = self.saved = self.sequence = 0

    def record(self, kind, ids, previous):
        self.sequence += 1
        edit = Edit(
            kind,
            ids.numpy().astype(np.int32, copy=True),
            previous.numpy().copy(),
            self.version,
            self.sequence,
        )
        self.version = edit.after
        self.redo_stack.clear()
        self.undo_stack.append(edit)
        # Keep the latest operation even if one very large selection exceeds the budget.
        while len(self.undo_stack) > 1 and (
            len(self.undo_stack) > 12
            or sum(e.size for e in self.undo_stack) > (128 << 20)
        ):
            self.undo_stack.pop(0)

    @jt.no_grad()
    def step(self, cloud, *, redo=False):
        source, target = (
            (self.redo_stack, self.undo_stack)
            if redo
            else (self.undo_stack, self.redo_stack)
        )
        if not source:
            return None
        edit = source[-1]
        tensor = cloud._xyz if edit.kind == "move" else cloud._opacity
        ids = jt.array(edit.ids)
        current = tensor[ids].numpy().copy()
        tensor[ids] = jt.array(edit.values)
        edit.values = current
        target.append(source.pop())
        self.version = edit.after if redo else edit.before
        return edit.kind
