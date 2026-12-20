"""
@author: Heerozh (Zhang Jianhao)
@copyright: Copyright 2019-2020, Heerozh. All rights reserved.
@license: GPL-3.0-only
@email: heeroz@gmail.com
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .engine import FactorEngine


# --------------- sparse masks ---------------


def on_valid_slots(result: str) -> Callable:
    """
    Marks the `compute` of a cross-section, so with a sparse mask it gets only the slots that the
    mask leaves, see `ValidSlots`. It promises that the result is the same with or without the
    other slots, they are NaN in its inputs.

    The mark is on the method and not on the class, so a subclass with a `compute` of its own gets
    the full grid again.

    :param result: 'slots' if `compute` returns a value for each slot, and NaN for a NaN. 'group' if
        it returns one value for the whole group, which the masked slots get too.
    """
    assert result in ("slots", "group")

    def mark(compute):
        compute.on_valid_slots = result
        return compute

    return mark


class ValidSlots:
    """
    The slots of a group that a mask leaves, packed to the left of a narrow grid. With a universe of
    300 a date has 300 columns then, instead of one for every asset that traded.
    """

    def __init__(self, engine: "FactorEngine", mask: torch.Tensor, group: str, width: int):  # noqa: UP037
        self._engine = engine
        self._group = group
        self._shape = mask.shape
        self.valid = torch.arange(width, device=mask.device) < mask.sum(dim=1)[:, None]
        # Both are in the order of the groups, and in a group in the order of its slots. So they
        # are the same slots one by one, as numbers into the flattened grids.
        self._packed = self.valid.view(-1).nonzero()[:, 0]
        self._slots = {group: mask.reshape(-1).nonzero()[:, 0]}

    def pack(self, data: torch.Tensor, group: str) -> torch.Tensor:
        """The values of the slots, `data` is in the layout of `group`."""
        if group not in self._slots:
            rows = self._engine.get_group_(self._group).rows(self._slots[self._group])
            self._slots[group] = self._engine.get_group_(group).cells(rows).long()
        ret = data.new_full(self.valid.shape, np.nan)
        ret.view(-1)[self._packed] = data.take(self._slots[group])
        return ret

    def unpack(self, result: torch.Tensor) -> torch.Tensor:
        """The result of each slot in the full grid again, the masked ones are NaN."""
        ret = result.new_full(self._shape, np.nan)
        ret.view(-1)[self._slots[self._group]] = result.take(self._packed)
        return ret

    def unpack_group(self, result: torch.Tensor) -> torch.Tensor:
        """The result of each group for all of its slots."""
        return result[:, :1].expand(*self._shape, *result.shape[2:])


# --------------- results of masks ---------------


class ComputedMask:
    """The result of a mask factor, for all the groups it is read in."""

    def __init__(self, engine: "FactorEngine", values: torch.Tensor, group: str):  # noqa: UP037
        self._engine = engine
        self._group = group
        self._grids = {group: values}
        self._slots = {}

    def in_group(self, group: str) -> torch.Tensor:
        """In the layout of `group`."""
        return self._once(self._grids, group, self._regroup)

    def slots(self, group: str) -> ValidSlots | None:
        """The slots it leaves in `group`, None if they are too many to gain anything."""
        return self._once(self._slots, group, self._find_slots)

    def _once(self, results: dict, group: str, compute: Callable):
        if not isinstance(group, str):
            return compute(group)
        if group not in results:
            results[group] = compute(group)
            self._engine.finish_stream_()
        return results[group]

    def _regroup(self, group):
        return self._engine.regroup_(self._grids[self._group], self._group, group, "mask")

    def _find_slots(self, group):
        # in the group it was computed in, a mask like `~x` is also True on the padding
        mask = self.in_group(group) & ~self._engine.get_group_padding_mask(group)
        # two at least, `quantile` has a rule of its own for a single column
        width = max(int(mask.sum(dim=1).max()), 2)
        if width * 2 > mask.shape[1]:
            return None
        return ValidSlots(self._engine, mask, group, width)


class KeptFilter(ComputedMask):
    """
    The result of the filter of an engine. The engine keeps it after a run, and the next one only
    has to compute its factors, as long as nothing that the filter depends on changes: `key` is for
    the rows and the settings of the run, the rest is in the graph of the filter.

    :param selected: numbers of the rows that are in the output of the run, in order
    """

    def __init__(self, engine, values, group, selected: torch.Tensor, key: tuple):
        super().__init__(engine, values, group)
        self.selected = selected
        self.selected_on_cpu = selected.cpu().numpy()
        self._key = key
        self._cells = {}
        self._graph = None

    def cells(self, group: str) -> torch.Tensor:
        """Where the selected rows are in the grid of `group`."""
        return self._once(self._cells, group, self._find_cells)

    def _find_cells(self, group):
        return self._engine.get_group_(group).cells(self.selected)

    def remember(self, filter_) -> None:
        """Call this after the run, some factors set their attributes when they are computed."""
        self._graph = _graph_state(filter_)

    def is_result_of(self, filter_, key: tuple) -> bool:
        return self._key == key and _is_same(self._graph, _graph_state(filter_))


# The attributes that a run sets on a factor for itself, or clears after it, and the ones of their
# classes that the engine counts.
_RUN_STATE = {
    "_aligned",
    "_aligned_hash",
    "_cache",
    "_cache_hash",
    "_cache_stream",
    "_clean_required",
    "_computing_on_cpu",
    "_data",
    "_engine",
    "_mask_out",
    "_memo_run",
    "_memo_universe",
    "_ref_count",
    "_run_number",
    "_scale",
    "_total_backwards",
    "_universe_backwards",
    "_universe_delay",
}


def _graph_state(factor) -> tuple:
    """
    All factors of the graph with their attributes, and the ones of their classes. A container of a
    factor is copied, to notice a change in it. A change inside any other object, like a tensor, an
    array or a container of a class, goes unnoticed.
    """
    from .factor import BaseFactor

    factors, seen = [factor], {id(factor)}

    def copy(value):
        if isinstance(value, BaseFactor) and id(value) not in seen:
            seen.add(id(value))
            factors.append(value)
        elif isinstance(value, (list, tuple)):
            return tuple(copy(v) for v in value)
        elif isinstance(value, dict):
            return tuple((k, copy(v)) for k, v in value.items())
        elif isinstance(value, set):
            return frozenset(value)
        return value

    state = []
    for node in factors:  # it grows on the way
        attributes = vars(node)
        names = sorted(attributes.keys() - _RUN_STATE)
        state.append((node, *((name, copy(attributes[name])) for name in names)))
    for cls in dict.fromkeys(cls for node in factors for cls in type(node).__mro__[:-1]):
        attributes = vars(cls).items()
        state.append((cls, *(value for name, value in attributes if name not in _RUN_STATE)))
    return tuple(state)


def _is_same(left, right) -> bool:
    """Plain values by value, anything else has to be the same object."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, tuple):
        return len(left) == len(right) and all(map(_is_same, left, right))
    # no `==` on all the others: the one of a factor gives a factor, the one of a tensor a tensor
    plain = (bool, int, float, str, frozenset, np.generic)
    return isinstance(left, plain) and bool(left == right)
