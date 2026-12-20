"""
@author: Heerozh (Zhang Jianhao)
@copyright: Copyright 2019-2020, Heerozh. All rights reserved.
@license: GPL-3.0-only
@email: heeroz@gmail.com
"""

import functools
import itertools
from collections.abc import Callable

import numpy as np
import torch

from ..config import Global
from .constants import DeviceConstant


class ParallelGroupBy:
    """
    Fast parallel group by. Rows become a grid of [group, place in the group], the groups in the
    order of their keys and the rows of a group in their own order. A row with a negative key is in
    no group: nothing reads it, and its result is missing.
    """

    def __init__(self, keys: torch.Tensor):
        rows = len(keys)
        sorted_keys, order = torch.sort(keys, stable=True)
        ungrouped = int((sorted_keys < 0).sum())
        order = order[ungrouped:]
        n = len(order)
        _, sizes = torch.unique_consecutive(sorted_keys[ungrouped:], return_counts=True)
        del sorted_keys
        if ungrouped > 0:
            # one more group that is all padding, where the rows without a group have their slot
            sizes = torch.nn.functional.pad(sizes, (0, 1))
        groups, width = len(sizes), max(int(sizes.max()), 1)
        # int32 takes half of the memory, and the grid has to be huge to need more
        index = torch.int32 if groups * width < 2**31 else torch.int64
        places = torch.arange(width, device=keys.device)
        starts = sizes.cumsum(0) - sizes
        # class members
        self._data_shape = (groups, width)
        self._padding_mask = places >= sizes[:, None]
        # the rows in the order of the groups, see `sort`
        self._order = order.to(index)
        # where each slot of the grid finds its value in that order, the padding after the last one
        self._positions = (starts[:, None] + places).masked_fill_(self._padding_mask, n).to(index)
        # where each row finds its value in the grid
        cells = (~self._padding_mask).view(-1).nonzero()[:, 0]
        self._no_group = (groups - 1) * width if ungrouped > 0 else None
        inverse = order.new_full((rows,), self._no_group or 0).index_copy_(0, order, cells)
        self._inverse_indices = inverse.to(index)

    @property
    def padding_mask(self):
        return self._padding_mask

    def sort(self, data: torch.Tensor) -> torch.Tensor:
        """
        The rows of `data` in the order of the groups, then one value for all the padding. A column
        that is split again and again is kept this way, `lay_out` reads it from start to end.
        """
        if data.dtype in {torch.int8, torch.int16, torch.int32, torch.int64}:
            raise ValueError("tensor cannot be any type of int, recommended to use float32")
        ret = data.new_empty(len(self._order) + 1)
        torch.index_select(data, 0, self._order, out=ret[:-1])
        ret[-1] = False if data.dtype == torch.bool else np.nan
        return ret

    def lay_out(self, sorted_data: torch.Tensor) -> torch.Tensor:
        """The grid of what `sort` returned."""
        return sorted_data.index_select(0, self._positions.view(-1)).view(self._data_shape)

    def split(self, data: torch.Tensor) -> torch.Tensor:
        return self.lay_out(self.sort(data))

    def cells(self, rows: torch.Tensor) -> torch.Tensor:
        """Where these rows are in the grid, as numbers into the flattened one."""
        return self._inverse_indices.index_select(0, rows)

    def rows(self, cells: torch.Tensor) -> torch.Tensor:
        """The rows in these cells of the flattened grid."""
        return self._order.index_select(0, self._positions.view(-1).index_select(0, cells))

    def revert(self, split_data: torch.Tensor, dbg_str="None", cells=None) -> torch.Tensor:
        """The grid in the order of the rows, only the rows of `cells` if there are any."""
        if tuple(split_data.shape) != self._data_shape:
            if tuple(split_data.shape[:2]) == self._data_shape[:2]:
                raise ValueError(
                    f"The downstream needs shape{self._data_shape}, "
                    f'and the input factor "{dbg_str}" is shape{tuple(split_data.shape)}. '
                    "Look like this factor has multiple return values, "
                    "using slice to select a value before using it, for example: "
                    "`factor[0]`."
                )
            else:
                raise ValueError(
                    f"The return data shape{tuple(split_data.shape)} of Factor `{dbg_str}` "
                    f"must same as input{self._data_shape}."
                )
        cells = self._inverse_indices if cells is None else cells
        data = split_data.reshape(-1).index_select(0, cells)
        if self._no_group is not None:
            # whatever was computed from padding, like `~x` of a filter
            data.masked_fill_(
                cells == self._no_group, False if data.dtype == torch.bool else np.nan
            )
        return data

    def create(self, dtype, values, nan_fill=np.nan):
        ret = torch.full(self._data_shape, values, dtype=dtype, device=self._order.device)
        ret.masked_fill_(self._padding_mask, nan_fill)
        return ret


class DummyParallelGroupBy:
    def __init__(self, shape, device, dim=-1):
        self.dim = dim
        self._padding_mask = torch.full(shape, False, device=device).unsqueeze(dim)

    @property
    def padding_mask(self):
        return self._padding_mask

    def sort(self, data: torch.Tensor) -> torch.Tensor:
        return data

    def lay_out(self, sorted_data: torch.Tensor) -> torch.Tensor:
        return sorted_data.unsqueeze(self.dim)

    def split(self, data: torch.Tensor) -> torch.Tensor:
        return self.lay_out(data)

    def cells(self, rows: torch.Tensor) -> torch.Tensor:
        return rows

    def revert(self, split_data: torch.Tensor, dbg_str="None", cells=None) -> torch.Tensor:
        data = torch.atleast_1d(split_data.squeeze())  # or a single row has no dimension left
        return data if cells is None else data[cells]

    def create(self, dtype, values, nan_fill=np.nan):
        ret = torch.full(
            self._padding_mask.shape, values, dtype=dtype, device=self._padding_mask.device
        ).squeeze()
        return ret


def unmasked_sum(data: torch.Tensor, mask: torch.Tensor, dim=1, inplace=False) -> torch.Tensor:
    if not inplace:
        data = data.clone()
    data.masked_fill_(mask, 0)  # much faster than data[isnan] = 0
    return data.sum(dim=dim)


def unmasked_prod(data: torch.Tensor, mask: torch.Tensor, dim=1, inplace=False) -> torch.Tensor:
    if not inplace:
        data = data.clone()
    data.masked_fill_(mask, 1)
    return data.prod(dim=dim)


def nansum(data: torch.Tensor, dim=1, inplace=False) -> torch.Tensor:
    mask = torch.isnan(data)
    return unmasked_sum(data, mask, dim, inplace=inplace)


def nanprod(data: torch.Tensor, dim=1, inplace=False) -> torch.Tensor:
    mask = torch.isnan(data)
    return unmasked_prod(data, mask, dim, inplace=inplace)


def _lowest(data: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """
    The lowest value of each group, to measure a mean or a variance from. From any other level the
    mean of equal values rounds away from them. It is 0 if it's not finite, inf can't be subtracted.
    """
    lowest = data.masked_fill(mask, np.inf).amin(dim=dim, keepdim=True)
    return lowest.masked_fill_(torch.isinf(lowest), 0)


def unmasked_mean(data, mask, dim=1, inplace=False):
    total = unmasked_sum(data, mask, dim, inplace=inplace)
    total.div_((~mask).sum(dim=dim))
    return total


def nanmean(data: torch.Tensor, dim=1, inplace=False) -> torch.Tensor:
    mask = torch.isnan(data)
    lowest = _lowest(data, mask, dim)
    data = data.sub_(lowest) if inplace else data - lowest
    return unmasked_mean(data, mask, dim, inplace=True) + lowest.squeeze(dim)


def nanaverage(data: torch.Tensor, weight, dim=1, weight_sum=None) -> torch.Tensor:
    """Weighted mean of the samples valid in both. `weight_sum` replaces the sum of weights."""
    weighted = data * weight
    mask = torch.isnan(weighted)
    if weight_sum is None:
        weight_sum = weight.masked_fill(mask, 0).sum(dim=dim, dtype=weighted.dtype)
        lowest = _lowest(data, mask, dim)
        spread = unmasked_sum((data - lowest) * weight, mask, dim=dim, inplace=True)
        mean = spread / weight_sum + lowest.squeeze(dim)
    else:
        mean = unmasked_sum(weighted, mask, dim=dim, inplace=True) / weight_sum
    return mean.masked_fill_(mask.all(dim=dim), np.nan)


def unmasked_var(data: torch.Tensor, mask, dim=1, ddof=0) -> torch.Tensor:
    data = data - _lowest(data, mask, dim)
    mean = unmasked_sum(data, mask, dim)
    n = (~mask).sum(dim=dim)
    mean.div_(n)
    # one sample has no spread to measure, whatever the ddof
    too_few = n <= max(ddof, 1)
    n.sub_(ddof)
    if dim == len(data.shape) - 1:
        mean.unsqueeze_(-1)
        n.unsqueeze_(-1)

    var = (data - mean) ** 2 / n
    var.masked_fill_(mask, 0)
    return var.sum(dim=dim).masked_fill_(too_few, np.nan)


def nanvar(data: torch.Tensor, dim=1, ddof=0) -> torch.Tensor:
    mask = torch.isnan(data)
    return unmasked_var(data, mask, dim, ddof)


def nanstd(data: torch.Tensor, dim=1, ddof=0) -> torch.Tensor:
    return nanvar(data, dim, ddof).sqrt()


def nanmax(data: torch.Tensor, dim=1) -> torch.Tensor:
    data = data.clone()
    isnan = torch.isnan(data)
    data.masked_fill_(isnan, -np.inf)
    return data.max(dim=dim)[0].masked_fill_(isnan.all(dim=dim), np.nan)


def nanmin(data: torch.Tensor, dim=1) -> torch.Tensor:
    data = data.clone()
    isnan = torch.isnan(data)
    data.masked_fill_(isnan, np.inf)
    return data.min(dim=dim)[0].masked_fill_(isnan.all(dim=dim), np.nan)


def masked_last(data: torch.Tensor, mask: torch.Tensor, dim=1, reverse=False) -> torch.Tensor:
    if reverse:
        w = DeviceConstant.get(data.device).r_linspace(mask.shape[-1], dtype=torch.float)
    else:
        w = DeviceConstant.get(data.device).linspace(mask.shape[-1], dtype=torch.float)

    w = mask.float() + w
    last = w.argmax(dim=dim)
    ret = data.gather(dim, last.unsqueeze(-1)).squeeze(-1)
    ret_mask = mask.gather(dim, last.unsqueeze(-1)).squeeze(-1)
    ret = torch.masked_fill(ret, ~ret_mask, np.nan)
    return ret


def masked_first(data: torch.Tensor, mask: torch.Tensor, dim=1) -> torch.Tensor:
    return masked_last(data, mask, dim, reverse=True)


def nanlast(data: torch.Tensor, dim=1, offset=0) -> torch.Tensor:
    # offset: Ignore the first n(offset) data
    if offset > 0:
        s = [slice(None)] * len(data.shape)
        s[dim] = slice(offset, None)
        data = data[tuple(s)]
    mask = ~torch.isnan(data)
    return masked_last(data, mask, dim)


def pad_2d(data: torch.Tensor, including_inf=False, including_nan=True) -> torch.Tensor:
    mask = None
    if including_nan:
        mask = torch.isnan(data)
    if including_inf:
        mask = (mask | torch.isinf(data)) if mask is not None else torch.isinf(data)
    idx = torch.arange(0, mask.shape[1], device=data.device).expand(mask.shape[0], mask.shape[1])
    idx = idx.masked_fill(mask, 0)
    idx = idx.cummax(dim=1).values
    return torch.gather(data, 1, idx)


def sort_nan_last(data: torch.Tensor, dim=1, stable=False):
    """
    `torch.sort`, with every NaN after the numbers. CUDA sorts a NaN with a sign before them if
    there are more than 128 values, so a rank would count it. The NaN of an invalid operation, like
    0 / 0 or inf - inf, has one in float64, and on a CPU also in float32, so a column can bring it.
    """
    return torch.sort(data.nan_to_num(np.nan, np.inf, -np.inf), dim=dim, stable=stable)


def rankdata(data: torch.Tensor, dim=1, ascending=True, method="average", normalize=False):
    methods = ("average", "dense", "ordinal")
    if method not in methods:
        raise ValueError(f"The `method` of a rank is one of {methods}, not {method!r}.")
    nans = torch.isnan(data)
    # Ascending sort of the negated data keeps NaNs last. A descending sort puts them first, and
    # a fill value to move them would tie with a real inf.
    if ascending:
        keys = data
    elif data.dtype == torch.bool:
        keys = ~data
    else:
        keys = -data
    # ordinal gives ties ranks in the order they appear, torch.sort only keeps it with stable=True
    arr, sorter = sort_nan_last(keys, dim, stable=method == "ordinal")
    rank, inv = torch.sort(sorter.to(torch.int32), dim=dim)
    del sorter

    if method == "ordinal":
        ret = inv.to(Global.float_type) + 1.0
    else:
        flt = DeviceConstant.get(inv.device).arange(np.prod(inv.shape[:dim]), dtype=inv.dtype)
        inv += (flt * inv.shape[dim]).view(*inv.shape[:dim], 1)

        obs = arr != arr.roll(1, dims=dim)
        obs.narrow(dim, 0, 1).fill_(True)  # the first value has no previous, roll wrapped it
        del arr

        if method == "average":
            lower = rank.masked_fill(~obs, 0)
            upper = rank.masked_fill(~obs.roll(-1, dims=dim), rank.shape[dim]).flip(dims=[dim])
            del rank, obs
            lower = lower.cummax(dim=dim).values
            upper = upper.cummin(dim=dim).values.flip(dims=[dim])

            avg = (upper + lower + 2) * 0.5
            ret = torch.take(avg, inv)
        elif method == "dense":
            dense = obs.cumsum(dim=dim).to(Global.float_type)
            ret = torch.take(dense, inv)

    ret.masked_fill_(nans, np.nan)
    if normalize:
        # like `pct=True` of pandas: a share of the valid values, or of the distinct ones of `dense`
        count = nanmax(ret, dim=dim) if method == "dense" else (~nans).sum(dim=dim)
        ret /= count.unsqueeze(dim)
    return ret


def unmasked_covariance(x, y, mask, dim=1, ddof=0):
    x = x - unmasked_mean(x, dim=dim, mask=mask).unsqueeze(-1)
    y = y - unmasked_mean(y, dim=dim, mask=mask).unsqueeze(-1)
    xy = x * y
    xy = unmasked_sum(xy, mask, dim, inplace=True)
    n = (~mask).sum(dim=dim)
    too_few = n <= max(ddof, 1)
    return xy.div_(n - ddof).masked_fill_(too_few, np.nan)


def covariance(x, y, dim=1, ddof=0):
    mask = torch.isnan(x * y)
    return unmasked_covariance(x, y, mask, dim, ddof)


def pearsonr(x, y, dim=1, ddof=0):
    mask = torch.isnan(x * y)
    # Measured from its lowest value a constant is exactly 0, and divides to NaN below. From any
    # other level the rounding of the mean would pass as variance, also on nearly constant data.
    x = x - x.masked_fill(mask, np.inf).amin(dim=dim, keepdim=True)
    y = y - y.masked_fill(mask, np.inf).amin(dim=dim, keepdim=True)
    cov = unmasked_covariance(x, y, mask, dim, ddof)
    x_var = unmasked_var(x, mask, dim, ddof)
    y_var = unmasked_var(y, mask, dim, ddof)
    cov.div_(x_var.sqrt_().mul_(y_var.sqrt_()))
    return cov


def spearman(rank_x, rank_y, dim=1):
    return pearsonr(rank_x, rank_y, dim=dim)


def linear_regression_1d(x, y, dim=1):
    mask = torch.isnan(x * y)
    x_bar = unmasked_mean(x, mask, dim=dim).unsqueeze(-1)
    y_bar = unmasked_mean(y, mask, dim=dim).unsqueeze(-1)
    demean_x = x - x_bar
    demean_y = y - y_bar
    cov = unmasked_mean(demean_x * demean_y, mask, dim=dim, inplace=True)
    x_var = unmasked_mean(demean_x.square_(), mask, dim=dim, inplace=True)
    slope = cov / x_var
    # x_bar is rounded, so x_var of a constant x can be above 0, compare the values instead
    lowest = x.masked_fill(mask, np.inf).amin(dim=dim)
    highest = x.masked_fill(mask, -np.inf).amax(dim=dim)
    slope.masked_fill_((lowest == highest) & ((~mask).sum(dim=dim) > 1), 0)
    intcp = y_bar.squeeze(dim=-1) - slope * x_bar.squeeze(dim=-1)
    return slope, intcp


def quantile(data, bins, dim=1):
    if data.dtype == torch.bool:
        data = data.char()
    mask = torch.isnan(data)
    if data.shape[dim] == 1:  # if only one asset in universe
        return data.new_full(data.shape, 0, dtype=Global.float_type).masked_fill_(mask, np.nan)

    x, _ = sort_nan_last(data, dim)
    # get non-nan size of each row
    act_size = data.shape[dim] - mask.sum(dim=dim)
    # get each bin's cut indices of each row by non-nan size, in integers, because a float q
    # rounds a cut that is on a whole index to the index before it
    k = torch.arange(bins + 1, device=data.device)
    k = k.view(-1, *[1 for _ in range(dim)])
    q_index = k * (act_size - 1).clamp_(min=0) // bins

    # get quantile values of each row. A cut between two neighbours can stay on the lower one:
    # no value is between them, so interpolating it would not move any value to another bin.
    dim_len = data.shape[dim]
    offset = torch.arange(0, q_index[0].nelement(), device=data.device) * dim_len
    offset = offset.reshape(q_index[0].shape)
    q_index += offset
    b = x.take(q_index).unsqueeze(-1)

    ret = data.new_full(data.shape, np.nan, dtype=Global.float_type)
    ret[data <= b[1]] = 0  # the first bin includes the lowest value
    for start, end, tile in zip(b[1:-1], b[2:], range(1, bins)):
        ret[(data > start) & (data <= end)] = tile
    return ret.masked_fill_((act_size < 2).unsqueeze(-1), np.nan)


def masked_kth_value_1d(
    data, universe_mask, k_percents, even_mean=True, nan_policy: str | float = "omit", dim=1
):
    """
    :param data:
    :param universe_mask:
    :param k_percents: percent position array of universe
    :param even_mean: if percent indivisible, mean with adjacent
    :param nan_policy:
        omit: ignore nans
        float type: fill with this value
    :param dim:
    :return:
        list or kth values
    """

    # fill out of mask with inf
    data = data.masked_fill(~universe_mask, np.inf)
    nans = torch.isnan(data)
    universe_count = universe_mask.sum(dim=dim)
    if type(nan_policy) is float:
        data.masked_fill_(nans, nan_policy)
    else:
        data.masked_fill_(nans, np.inf)
        universe_count -= nans.sum(dim=dim)

    # sort
    sorted_data, _ = data.sort(dim=dim)
    # gather kth
    empty = (universe_count == 0).unsqueeze(-1)
    rtn = []
    kth = []
    for k in k_percents:
        if even_mean:
            if k < 0:
                kth_in_universe = universe_count - abs(k) * (universe_count - 1)
            else:
                kth_in_universe = k * (universe_count - 1)
        else:
            if k < 0:
                kth_in_universe = universe_count - (abs(k) * universe_count).long() - 1
            else:
                kth_in_universe = k * universe_count

        kth_odd = kth_in_universe.long().unsqueeze(-1)
        kth_odd.clamp_(0, data.shape[dim])
        kth_value = sorted_data.gather(dim=dim, index=kth_odd)
        kth_even = None

        if even_mean:
            kth_even = (kth_in_universe + 0.6).long().unsqueeze(-1)
            kth_even.clamp_(0, data.shape[dim])
            even_value = sorted_data.gather(dim=dim, index=kth_even)
            kth_value = (kth_value + even_value) / 2
        rtn.append(kth_value.masked_fill_(empty, np.nan))
        kth.append([kth_odd, kth_even])

    return rtn, kth


def rescale(data: torch.Tensor, multipliers: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    `data` with `multipliers`, in the scale of `target`. Through a ratio, which is exactly 1 on the
    bars without an event, `data * multipliers / target` would round them, a flat series would get
    a spread.
    """
    dtype = torch.result_type(data, multipliers)
    return data * (multipliers.to(dtype) / target.to(dtype))


def clamp_1d_(data, min_, max_):
    min_mask = data < min_
    max_mask = data > max_
    min_ = min_.expand(min_.shape[0], data.shape[1])
    max_ = max_.expand(max_.shape[0], data.shape[1])

    data.masked_scatter_(min_mask, min_.masked_select(min_mask))
    data.masked_scatter_(max_mask, max_.masked_select(max_mask))
    return data


# ------------------------------------ windows in blocks ------------------------------------
# Statistics of rolling windows that cost the same for every `win`. Time is cut into blocks of
# `win` bars, so a window is two parts: the bars of the block it ends in, its head, and the last
# bars of the block before, its tail. Sums that start again in every block, one forward and one
# backward, give all heads and all tails.
#
# The difference of two running sums over all bars is less work, but it's not the sum of a window,
# it keeps the rounding of every bar before. After a value of 1e9 the spread of a window of ones is
# noise, and after an inf it's NaN for good. A ratio with a denominator near 0 has such values all
# the time. Here a window is made of its own values only, the same as in `Rolling.agg`.
#
# The layout is [asset, place in the block, block]. The places of tails are reversed, and they have
# no last block, because tail[:, :, i] belongs to the windows that end in block i + 1.
#
# The order of the additions depends on where a window is cut, and with it the last bit of a float64
# result. Windows with the same values must not differ there, a rank would make a difference of it.
# So if the dates of the bars are known, the blocks start on the same dates for all assets, see
# `_DateBlocks`. In float32 the results tie without that, the sums are float64.
#
# All windows of a block share its sums, so they have to be in one scale. But a price changes its
# scale with an event, and a window is in the scale of its last bar. So the blocks take the series
# as it is, which is right for a window without an event inside. `_run_over_events` does the others.


class _BarBlocks:
    """Blocks of `win` bars from the first bar of each asset on."""

    def __init__(self, win: int):
        self._win = win

    def parts(self, x: torch.Tensor, fill: float | bool = np.nan) -> tuple:
        """The heads and the tails of an [asset, bar] series, `fill` is for places without a bar."""
        win = self._win
        full, rest = divmod(x.shape[1], win)
        blocks = x.new_empty((x.shape[0], win, full + (rest > 0)))
        blocks[:, :, :full] = x[:, : full * win].unflatten(1, (full, win)).transpose(1, 2)
        if rest:
            blocks[:, :rest, -1] = x[:, -rest:]
            blocks[:, rest:, -1] = fill
        return blocks, blocks[:, :, :-1].flip(1)

    def unfold(self, blocks: torch.Tensor, out: torch.Tensor) -> None:
        """Blocks to the [asset, bar] of `out`."""
        win = self._win
        full, rest = divmod(out.shape[1], win)
        out[:, : full * win].unflatten(1, (full, win)).copy_(blocks[:, :, :full].transpose(1, 2))
        if rest:
            out[:, -rest:] = blocks[:, :rest, -1]


class _DateBlocks:
    """
    Blocks of `win` dates, the same ones for all assets. A halt leaves fewer bars in them, but a
    tail is always the last `win` bars before its block. So the place where a window is cut only
    depends on its own dates, also after a halt.

    :param dates: [asset, bar], the number of the date of each bar
    """

    def __init__(self, win: int, dates: torch.Tensor):
        assets, bars = dates.shape
        block = torch.div(dates, win, rounding_mode="floor")
        block = (block - block[:, :1]).long()
        count = int(block[:, -1].max()) + 1
        self._shape = assets, win, count
        numbers = torch.arange(count + 1, device=dates.device).expand(assets, -1)
        begins = torch.searchsorted(block, numbers.contiguous())
        size = begins.diff(dim=1)

        # The bars of a block are on its first places. Only the first block ends on its last place,
        # then it's the tail of the next one, like all full blocks.
        first_place = begins[:, :-1].clone()
        first_place[:, 0] = size[:, 0] - win
        place = torch.arange(bars, device=dates.device) - first_place.gather(1, block)
        self._cells = place.mul_(count).add_(block)

        # after a halt the tail goes back further than the block before
        halted = (size[:, :-1] != win) & (size[:, 1:] > 0)
        halted[:, :1] = False
        asset, tail = halted.nonzero(as_tuple=True)
        self._halted = asset, slice(None), tail
        own = begins[asset, tail + 1][:, None] - 1 - torch.arange(win, device=dates.device)
        self._own_bars = asset[:, None], own.masked_fill_(own < 0, bars)

    def parts(self, x: torch.Tensor, fill: float | bool = np.nan) -> tuple:
        head = x.new_full(self._shape, fill)
        head.view(len(x), -1).scatter_(1, self._cells, x)
        tail = head[:, :, :-1].flip(1)
        if len(self._own_bars[0]) > 0:
            padded = torch.nn.functional.pad(x, (0, 1), value=fill)
            tail[self._halted] = padded[self._own_bars]
        return head, tail

    def unfold(self, blocks: torch.Tensor, out: torch.Tensor) -> None:
        out.copy_(blocks.reshape(len(out), -1).gather(1, self._cells))


def _join(head: torch.Tensor, tail: torch.Tensor, join: Callable) -> None:
    """
    Both parts to the statistic of each window, in `head`. The first block has no tail, and on the
    last place of a block the window is the whole block.
    """
    with_tail = head[:, :-1, 1:]
    join(with_tail, tail, out=with_tail)


def _sum_up(head: torch.Tensor, tail: torch.Tensor, inplace=False, dtype=torch.float64) -> tuple:
    """The sums of the windows, and the ones of the tails. `inplace` overwrites the parts."""
    if inplace:
        total, behind = head.cumsum_(1), tail.cumsum_(1)
    else:
        total, behind = (part.cumsum(1, dtype=dtype) for part in (head, tail))
    behind = behind[:, :-1].flip(1)
    _join(total, behind, torch.add)
    return total, behind


def _find_late_blocks(missing: list[tuple]) -> list[tuple | None]:
    """
    Which blocks start with missing bars, and have a value after them, while the block before has
    one too. The windows that end on those first bars are only a tail, none of the values after
    them is in it. The other windows of the block start from one of those, see `_Deviations`.

    :param missing: the parts of the missing bars, for every chunk of assets
    :return: the numbers of the assets and of the blocks, for every chunk on its own. None for a
        chunk without one. Only a gap inside a series makes a block late, so most have none, and all
        chunks are counted at once, because the program waits for the GPU here.
    """
    late = [head[:, 0, 1:] & ~head[:, :, 1:].all(1) & ~tail.all(1) for head, tail in missing]
    found = []
    for blocks, size in zip(late, torch.stack([blocks.sum() for blocks in late]).tolist()):
        asset, block = blocks.nonzero(as_tuple=True) if size > 0 else (None, None)
        found.append((asset, block + 1) if size > 0 else None)
    return found


class _Samples:
    """
    The valid bars of each window.

    :param missing: the heads and the tails
    :param late: what `_find_late_blocks` returns
    """

    def __init__(self, missing: tuple, late: tuple | None):
        self.missing, self.tail_missing = missing
        self.count, tail_count = _sum_up(*(~part for part in missing), dtype=torch.int32)

        self.has_late = late is not None
        if self.has_late:
            asset, block = late
            # indices of the late blocks: all windows, the windows with a tail, and those tails
            self.late = asset, slice(None), block
            self.late_tailed = asset, slice(None, -1), block
            self.late_tails = asset, slice(None), block - 1
            self.late_tail_count = tail_count[self.late_tails]

    def moment_to_variance(self, moment: torch.Tensor, ddof: int, min_count: int) -> torch.Tensor:
        """Divides what `_co_moment` returns, in place. NaN below `min_count` samples."""
        counts = torch.arange(self.missing.shape[1] + 1, device=self.missing.device)
        factor = (counts * (counts - ddof)).double().reciprocal_()
        factor.masked_fill_(counts < max(ddof + 1, 2, min_count), np.nan)
        return moment.mul_(factor.index_select(0, self.count.view(-1)).view(self.count.shape))


class _Deviations:
    """
    A series measured from a value of each window, its `level`. From there the sums of equal values
    are exactly 0, and the others stay as small as the spread, so they keep their digits. Windows
    that end in one block share its first valid value, or the last one before it if it has none.
    Only a late block has both: the windows that end before its first valid bar use the other one.

    :param for_mean: Measure from 0 if the level fits in float32. The sum of such values is exact,
        and divided by their count equal ones are themselves again. So all windows with the same sum
        have the same mean, like the share of days with a gain, and a rank sees that they tie. From
        two levels it would be rounded in two ways.
    """

    def __init__(self, parts: tuple, samples: _Samples, for_mean=False):
        head, tail = parts
        missing, tail_missing = samples.missing, samples.tail_missing
        # the first place that isn't missing, 0 if all of them are
        first = missing.to(torch.uint8).argmin(1, keepdim=True)
        last = tail_missing.to(torch.uint8).argmin(1, keepdim=True)
        level = head.gather(1, first).double()
        before = tail.gather(1, last).double()
        if for_mean:
            for values in (level, before):
                values.masked_fill_(values == values.float(), 0)
        empty = missing.gather(1, first)[:, :, 1:]
        level[:, :, 1:] = torch.where(empty, before, level[:, :, 1:])
        # an inf can't be subtracted, and it is in all of the windows that would be measured from it
        level.nan_to_num_(0, 0, 0)
        tail_level = level[:, :, 1:]
        if samples.has_late:
            late_level = before[samples.late_tails].nan_to_num_(0, 0, 0)
            tail_level = tail_level.clone()
            tail_level[samples.late_tails] = late_level

        self.head = (head - level).masked_fill_(missing, 0)
        self.tail = (tail - tail_level).masked_fill_(tail_missing, 0)
        self.total, behind = _sum_up(self.head, self.tail)
        self._level, self._samples = level, samples
        if samples.has_late:
            # from the first valid bar on, a window is measured from that one, and its tail too
            level = level[samples.late]
            places = torch.arange(missing.shape[1], device=missing.device)
            begun = places >= first[samples.late]
            self._late_level = torch.where(begun, level, late_level)
            self.late_shift = torch.where(begun, late_level - level, 0)[:, :-1]
            self.late_behind = behind[samples.late_tails]
            self.total[samples.late_tailed] += samples.late_tail_count * self.late_shift

    def to_values(self, total: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """`level + total / weight`, a mean of the deviations as a mean of the series."""
        ret = torch.addcdiv(self._level, total, weight)
        if self._samples.has_late:
            late = self._samples.late
            ret[late] = torch.addcdiv(self._late_level, total[late], weight[late])
        return ret


def _co_moment(samples: _Samples, x: _Deviations, y: _Deviations) -> torch.Tensor:
    """
    The sum of (x - mean of x) * (y - mean of y) in each window, times the number of samples. Then
    it needs no mean, and is exact for whole numbers, from whatever level they are measured. If both
    are the same series, its deviations are overwritten.
    """
    if x is y:
        total, _ = _sum_up(x.head.square_(), x.tail.square_(), inplace=True)
    else:
        total, _ = _sum_up(x.head * y.head, x.tail * y.tail, inplace=True)
    if samples.has_late:
        moved = x.late_shift * y.late_behind + y.late_shift * x.late_behind
        moved += samples.late_tail_count * (x.late_shift * y.late_shift)
        total[samples.late_tailed] += moved
    return total.mul_(samples.count).addcmul_(x.total, y.total, value=-1)


def _block_sum(samples, x, min_count=0):
    head, tail = x
    total, _ = _sum_up(
        head.masked_fill_(samples.missing, 0), tail.masked_fill_(samples.tail_missing, 0)
    )
    return total.masked_fill_(samples.count < min_count, np.nan) if min_count > 0 else total


def _block_extreme(samples, x, scan, join, worst, min_count=1):
    """The highest value by `cummax`, `maximum` and -inf, or the lowest one."""
    head, tail = x
    extreme = scan(head.masked_fill_(samples.missing, worst), 1).values
    behind = scan(tail.masked_fill_(samples.tail_missing, worst), 1).values
    _join(extreme, behind[:, :-1].flip(1), join)
    return extreme.masked_fill_(samples.count < min_count, np.nan)


def _block_mean(samples, x):
    deviations = _Deviations(x, samples, for_mean=True)
    return deviations.to_values(deviations.total, samples.count)  # 0 / 0 without a value


def _block_average(samples, x, weight):
    deviations = _Deviations(x, samples)
    head, tail = weight
    head.masked_fill_(samples.missing, 0)
    tail.masked_fill_(samples.tail_missing, 0)
    weights, behind = _sum_up(head, tail)
    total, _ = _sum_up(deviations.head.mul_(head), deviations.tail.mul_(tail), inplace=True)
    if samples.has_late:
        total[samples.late_tailed] += deviations.late_shift * behind[samples.late_tails]
    return deviations.to_values(total, weights)


def _block_var(samples, x, ddof=0, min_count=0):
    deviations = _Deviations(x, samples)
    moment = _co_moment(samples, deviations, deviations)
    return samples.moment_to_variance(moment, ddof, min_count)


def _block_zscore(samples, x):
    deviations = _Deviations(x, samples)
    # the last bar of a window is in its head
    score = (deviations.head * samples.count).sub_(deviations.total)
    score.masked_fill_(samples.missing, np.nan)
    # equal values, and a single one, are 0 / 0
    return score.div_(_co_moment(samples, deviations, deviations).sqrt_())


def _block_cov(samples, x, y, ddof, min_count):
    dx, dy = _Deviations(x, samples), _Deviations(y, samples)
    moment = _co_moment(samples, dx, dy)
    # the terms with an inf don't always cancel to NaN
    moment.masked_fill_(~torch.isfinite(dx.total * dy.total), np.nan)
    return samples.moment_to_variance(moment, ddof, min_count)


def _block_corr(samples, x, y, min_count):
    dx, dy = _Deviations(x, samples), _Deviations(y, samples)
    moment = _co_moment(samples, dx, dy)
    # Its square is the product of two ratios. Both are exactly 1 for a series with itself, but the
    # roots of two variances leave noise around 1, and a window over that takes it for a series.
    # Equal values, and a single pair, are 0 / 0.
    square = moment / _co_moment(samples, dx, dx)
    square.mul_(moment / _co_moment(samples, dy, dy))
    corr = square.sqrt_().copysign_(moment)
    return corr.masked_fill_(samples.count < min_count, np.nan) if min_count > 2 else corr


def _run_in_blocks(
    statistic: Callable, series: list, win: int, out: torch.Tensor, dates: torch.Tensor = None
) -> None:
    """
    `statistic` of all windows of the [asset, bar] series, without any adjustment.

    :param dates: see `_DateBlocks`, without them the blocks start on the first bar of each asset
    """
    assets, bars = out.shape
    step = max(Rolling._block_bars // bars, 1)
    chunks = [slice(start, start + step) for start in range(0, assets, step)]
    if dates is None:
        layouts = [_BarBlocks(win)] * len(chunks)
    else:
        layouts = [_DateBlocks(win, dates[rows]) for rows in chunks]
    # by the product like in the kernels, so a pair of inf and 0 is missing too
    gaps = torch.isnan(functools.reduce(torch.mul, series))
    missing = [blocks.parts(gaps[rows], True) for blocks, rows in zip(layouts, chunks)]
    for rows, blocks, parts, late in zip(chunks, layouts, missing, _find_late_blocks(missing)):
        samples = _Samples(parts, late)
        blocks.unfold(statistic(samples, *(blocks.parts(x[rows]) for x in series)), out[rows])


def _find_events(scales: list[torch.Tensor]) -> tuple:
    """The bars that have another multiplier than the one before, as their assets and bars."""
    changed = functools.reduce(torch.logical_or, [m[:, 1:] != m[:, :-1] for m in scales])
    asset, bar = changed.nonzero(as_tuple=True)
    return asset, bar + 1


def _run_over_events(
    statistic: Callable, series: list, events: tuple, win: int, out: torch.Tensor
) -> None:
    """
    `statistic` of the windows with an event inside, the others in `out` stay. Each event gets a
    series of its own, of the bars around it in the scale of its bar. That is the scale of all
    windows that end from there up to the next event.

    :param series: pairs of a series and its multipliers, or None
    """
    bars = out.shape[1]
    asset, bar = events
    number = asset * bars + bar
    following = torch.nn.functional.pad(number[1:], (0, 1), value=out.numel())
    # how many windows have the event inside, and end before the next one and the end of the asset
    windows = (torch.minimum(following, (asset + 1) * bars) - number).clamp_(max=win - 1)

    places = torch.arange(1 - win, win - 1, device=out.device)
    step = max(Rolling._block_bars // len(places), 1)
    chunks = zip(*(t.split(step) for t in (asset, bar, windows)))
    for asset, bar, windows in chunks:
        around = bar[:, None] + places
        outside = (around < 0) | (around >= bars)
        index = asset[:, None], around.clamp_(0, bars - 1)
        own_series = []
        for x, scale in series:
            x = x[index]
            if scale is not None:
                x = rescale(x, scale[index], scale[asset, bar][:, None])
            own_series.append(x.masked_fill(outside, np.nan))
        result = out.new_empty(around.shape)
        _run_in_blocks(statistic, own_series, win, result)
        event, window = (places[win - 1 :] < windows[:, None]).nonzero(as_tuple=True)
        out[asset[event], bar[event] + window] = result[event, win - 1 + window]


def _bars_in_gaps(missing: torch.Tensor, reach: int) -> tuple:
    """
    The last valid bar before each missing one, if it's at most `reach` bars away, and that missing
    bar. Both are numbers into the flattened [asset, bar].
    """
    bars = missing.shape[1]
    valid = ~missing
    asset, bar = (valid[:, :-1] & missing[:, 1:]).nonzero(as_tuple=True)
    next_asset, next_bar = (missing[:, :-1] & valid[:, 1:]).nonzero(as_tuple=True)
    before = asset * bars + bar
    after = next_asset * bars + next_bar + 1
    # A gap ends at the next valid bar, or with the asset. A single valid bar between two gaps is
    # in both lists, it ends the one before it.
    end = torch.nn.functional.pad(after, (0, 1), value=missing.numel())
    end = end[torch.searchsorted(after, before, right=True)]
    end = torch.minimum(end, (asset + 1) * bars)
    length = (end - before - 1).clamp_(max=reach)
    source = before.repeat_interleave(length)
    start = (length.cumsum(0) - length).repeat_interleave(length, output_size=len(source))
    return source, source + 1 + torch.arange(len(source), device=missing.device) - start


def _need_samples(result: torch.Tensor, data: torch.Tensor, min_count: int, dim=2) -> torch.Tensor:
    """NaN where `data` has less than `min_count` valid values."""
    if min_count <= 0:
        return result
    return result.masked_fill_((~torch.isnan(data)).sum(dim=dim) < min_count, np.nan)


def _zscore_of_last(data: torch.Tensor) -> torch.Tensor:
    # from the lowest value, so rounding doesn't give equal values a spread
    samples = data - nanmin(data, dim=2).unsqueeze(-1)
    std = nanstd(samples, dim=2)
    std = std.masked_fill(std == 0, np.nan)
    return (samples[:, :, -1] - nanmean(samples, dim=2)) / std


class Rolling:
    """
    The last `win` bars of every bar of `x`, in the scale of that bar.

    The named statistics cost about the same for every `win`, except `nanprod`. Only windows with an
    event inside cost more, and there are few. `agg` runs any function on the windows, but it reads
    all of them, so its time and memory grow with `win`.
    """

    _split_multi = 1  # 0.5-1 recommended, you can tune this for kernel performance
    # How many bars of all assets the named statistics work on at once. The largest of them is the
    # correlation, it needs up to 150 bytes for each.
    _block_bars = 2**22

    @classmethod
    def unfold(cls, x, win, fill=np.nan):
        nan_stack = x.new_full((x.shape[0], win - 1), fill)
        new_x = torch.cat((nan_stack, x), dim=1)
        return new_x.unfold(1, win, 1)

    def __init__(
        self,
        x: torch.Tensor,
        win: int,
        _adjustment: torch.Tensor = None,
        fill=np.nan,
        dates: torch.Tensor = None,
    ):
        """
        :param fill: value of the window before the first data. Note that nan is True for bool
            tensor.
        :param dates: the number of the date of each bar of `x`, ascending. With them the statistics
            of windows with the same values on the same dates are equal to the last bit.
        """
        # todo win should support negative value
        self.win = win
        self.device = x.device
        self._x = x
        self._multipliers = _adjustment
        self._fill = fill
        self._dates = dates
        self._values = self._adjustments = self._adjustment_last = None

    # The windows are unfolded on the first use, the named statistics do without them.

    @property
    def values(self) -> torch.Tensor:
        """The values of the windows as they are, not adjusted, [asset, bar, win]."""
        if self._values is None:
            self._values = self.unfold(self._x, self.win, self._fill)
            # one memory for both, so a write into the windows reaches the statistics too
            self._x = self._values[:, :, -1]
        return self._values

    @property
    def adjustments(self) -> torch.Tensor | None:
        """The multipliers of the values, [asset, bar, win], or None."""
        if self._adjustments is None and self._multipliers is not None:
            self._adjustments = self.unfold(self._multipliers, self.win)
            self._multipliers = self._adjustments[:, :, -1]
        return self._adjustments

    @property
    def adjustment_last(self) -> torch.Tensor | None:
        """The last valid multiplier of each window, [asset, bar, 1], or None."""
        if self._adjustment_last is None and self._multipliers is not None:
            last = Rolling(self._multipliers, self.win).last_nonnan()
            self._adjustment_last = last[:, :, None]
        return self._adjustment_last

    @property
    def split(self) -> list[tuple[int, int]]:
        """The chunks of bars that `agg` runs on, one by one."""
        assets, bars = self._x.shape
        # rolling multiplication will consume lot of memory, split it by size
        memory_usage = assets * bars * self.win * self.win / (1024.0**3)
        memory_usage *= Rolling._split_multi
        step = max(int(bars / memory_usage), 1)
        boundary = [*range(0, bars, step), bars]
        return list(itertools.pairwise(boundary))

    def cpu(self):
        self._x = self._x.cpu()
        if self._multipliers is not None:
            self._multipliers = self._multipliers.cpu()
        if self._dates is not None:
            self._dates = self._dates.cpu()
        # not the windows, unfolded they would fill the memory
        self._values = self._adjustments = self._adjustment_last = None
        self.device = self._x.device
        return self

    def adjust(self, s=None, e=None) -> torch.Tensor:
        """this will contiguous tensor consume lot of memory, limit e-s size"""
        if self.adjustments is not None:
            return rescale(
                self.values[:, s:e], self.adjustments[:, s:e], self.adjustment_last[:, s:e]
            )
        else:
            return self.values[:, s:e]

    def __repr__(self):
        return "spectre.parallel.Rolling object contains:\n" + self.values.__repr__()

    def agg(self, op: Callable, *others: Rolling):
        """
        Call `op` on the split rolling data one by one, pass in all the adjusted values,
        and finally aggregate them into a whole.
        """
        assert all(r.win == self.win for r in others), "`others` must have same `win` with `self`"
        seq = [
            op(self.adjust(s, e), *[r.adjust(s, e) for r in others]).contiguous()
            for s, e in self.split
        ]
        return torch.cat(seq, dim=1)

    @property
    def _is_series(self) -> bool:
        """Numbers, and nothing before the first bar. The rest is for `agg`."""
        numbers = self._x.is_floating_point()
        if self._multipliers is not None:
            numbers = numbers and self._multipliers.is_floating_point()
        return numbers and self._fill != self._fill

    @functools.cached_property
    def _scale_has_gaps(self) -> bool:
        return self._multipliers is not None and bool(torch.isnan(self._multipliers).any())

    def _complete(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The series, and its multipliers without NaN. A value without one is missing."""
        x, multipliers = self._x, self._multipliers
        if self._scale_has_gaps:
            x = x.masked_fill(torch.isnan(multipliers), np.nan)
            # first forward, a window is in the scale of its last valid multiplier
            multipliers = pad_2d(pad_2d(multipliers).flip(1)).flip(1).nan_to_num_(1)
        return x, multipliers

    def _in_blocks(self, statistic: Callable, op: Callable, *others: Rolling, axis=2, rounds=True):
        """
        Runs `statistic` on the series in blocks. It has to give the same as `agg(op, *others)`,
        which does what can't be done in blocks.

        :param rounds: False if the result is one of the values, whatever the order they are read in
        """
        assert all(r.win == self.win for r in others), "`others` must have same `win` with `self`"
        if axis not in (2, -1) or not all(r._is_series for r in (self, *others)):
            return self.agg(op, *others)

        series = [r._complete() for r in (self, *others)]
        types = [tensor.dtype for pair in series for tensor in pair if tensor is not None]
        out = self._x.new_empty(self._x.shape, dtype=functools.reduce(torch.promote_types, types))
        win = min(self.win, out.shape[1])  # a longer window has the same bars
        scales = [scale for _, scale in series if scale is not None]
        events = _find_events(scales) if scales and win > 1 else ((), ())
        if len(events[0]) > out.numel() // 4:
            return self.agg(op, *others)  # faster than a series for each of them

        dates = None
        if rounds and out.dtype == torch.float64:
            dates = next((r._dates for r in (self, *others) if r._dates is not None), None)
        _run_in_blocks(statistic, [x for x, _ in series], win, out, dates)
        if len(events[0]) > 0:
            _run_over_events(statistic, series, events, win, out)
        # without the sign of 0 / 0, see `sort_nan_last`, a factor can have a sort of its own
        return out.nan_to_num_(np.nan, np.inf, -np.inf)

    def loc(self, i):
        if i == -1:
            # last doesn't need to adjust, just return directly. But not the series itself, that
            # can be a result other factors still have to read.
            return self._x.clone()
        if not (isinstance(i, int) and self._is_series):
            return self.agg(lambda x: x[:, :, i])

        bars = self._x.shape[1]
        back = min(self.win - 1 - range(self.win)[i], bars)
        x, multipliers = self._complete()
        ret = x[:, : bars - back]
        if multipliers is not None:
            ret = rescale(ret, multipliers[:, : bars - back], multipliers[:, back:])
        return torch.nn.functional.pad(ret, (back, 0), value=np.nan)

    def last(self):
        return self.loc(-1)

    def last_nonnan(self, offset=0):
        """The last valid value of the window, `offset`: ignore the first n bars of it."""
        if not (self._is_series and 0 <= offset < self.win):
            return self.agg(lambda x: nanlast(x, dim=2, offset=offset))

        x, multipliers = self._complete()
        out_type = x.dtype if multipliers is None else torch.result_type(x, multipliers)
        ret = x.to(out_type, copy=True, memory_format=torch.contiguous_format)
        # a valid last bar is the result, in its own scale, only the missing ones have to look back
        source, target = _bars_in_gaps(torch.isnan(x), reach=self.win - 1 - offset)
        found = x.take(source)
        if multipliers is not None:
            found = rescale(found, multipliers.take(source), multipliers.take(target))
        ret.view(-1)[target] = found
        return ret

    def first(self):
        return self.loc(0)

    def count(self):
        """How many values of the window are valid."""
        if not self._is_series:
            return self.agg(lambda x: (~torch.isnan(x)).to(Global.float_type).sum(dim=2))
        missing = torch.isnan(self._x)
        if self._multipliers is not None:
            missing |= torch.isnan(self._multipliers)
        # whole numbers have no rounding, so here the difference of two running sums is exact
        running = (~missing).cumsum(1, dtype=torch.int32)
        count = running.clone()
        count[:, self.win :] -= running[:, : -self.win]
        return count.to(Global.float_type)

    def sum(self, axis=2):
        def statistic(samples, x):
            return _block_sum(samples, x, min_count=self.win)

        return self._in_blocks(statistic, lambda x: x.sum(dim=axis), axis=axis)

    def nansum(self, axis=2, min_count=0):
        """A window with less than `min_count` valid values is NaN, an empty one is 0 by default."""

        def op(x):
            return _need_samples(nansum(x, dim=axis), x, min_count, axis)

        def statistic(samples, x):
            return _block_sum(samples, x, min_count)

        return self._in_blocks(statistic, op, axis=axis)

    def nanprod(self, axis=2):
        return self.agg(lambda x: nanprod(x, dim=axis))

    def mean(self, axis=2):
        return self.sum(axis) / self.win

    def nanmean(self, axis=2):
        return self._in_blocks(_block_mean, lambda x: nanmean(x, dim=axis), axis=axis)

    def nanaverage(self, weight: Rolling):
        """The mean weighted by another series, of the bars valid in both."""
        return self._in_blocks(_block_average, lambda x, w: nanaverage(x, w, dim=2), weight)

    def _spread(self, op: Callable, axis=2, root=False, **options):
        def statistic(samples, x):
            variance = _block_var(samples, x, **options)
            # here, because a variance can be too large for float32 while its root isn't
            return variance.sqrt_() if root else variance

        return self._in_blocks(statistic, op, axis=axis)

    def std(self, axis=2):
        # unbiased=False eq ddof=0
        def op(x):
            return x.std(unbiased=False, dim=axis)

        if self.win == 1:
            return self.agg(op)  # it's 0, in blocks a single bar has no spread
        return self._spread(op, axis, min_count=self.win, root=True)

    def nanstd(self, axis=2, ddof=0):
        return self._spread(lambda x: nanstd(x, dim=axis, ddof=ddof), axis, ddof=ddof, root=True)

    def var(self, axis=2):
        def op(x):
            return x.var(unbiased=False, dim=axis)

        if self.win == 1:
            return self.agg(op)
        return self._spread(op, axis, min_count=self.win)

    def nanvar(self, axis=2, ddof=0):
        return self._spread(lambda x: nanvar(x, dim=axis, ddof=ddof), axis, ddof=ddof)

    def _highest(self, op: Callable, min_count=1):
        def statistic(samples, x):
            return _block_extreme(samples, x, torch.cummax, torch.maximum, -np.inf, min_count)

        return self._in_blocks(statistic, op, rounds=False)

    def _lowest(self, op: Callable, min_count=1):
        def statistic(samples, x):
            return _block_extreme(samples, x, torch.cummin, torch.minimum, np.inf, min_count)

        return self._in_blocks(statistic, op, rounds=False)

    def max(self):
        return self._highest(lambda x: x.max(dim=2)[0], min_count=self.win)

    def min(self):
        return self._lowest(lambda x: x.min(dim=2)[0], min_count=self.win)

    def nanmax(self):
        return self._highest(lambda x: nanmax(x, dim=2))

    def nanmin(self):
        return self._lowest(lambda x: nanmin(x, dim=2))

    def zscore(self):
        """The distance of the last bar to the mean of the window, in standard deviations."""
        return self._in_blocks(_block_zscore, _zscore_of_last)

    def cov(self, other: Rolling, ddof=1, min_count=None):
        """
        Covariance with another series, of the bars valid in both. A window with less than
        `min_count` of them is NaN.
        """
        min_count = min_count or 0

        def op(x, y):
            return _need_samples(covariance(x, y, dim=2, ddof=ddof), x * y, min_count)

        def statistic(samples, x, y):
            return _block_cov(samples, x, y, ddof, min_count)

        return self._in_blocks(statistic, op, other)

    def corr(self, other: Rolling, ddof=1, min_count=None):
        """
        Correlation with another series, of the bars valid in both. A window with less than
        `min_count` of them is NaN. `ddof` cancels out, it only needs more bars than that.
        """
        min_count = min_count or 0

        def op(x, y):
            return _need_samples(pearsonr(x, y, dim=2, ddof=ddof), x * y, min_count)

        def statistic(samples, x, y):
            return _block_corr(samples, x, y, max(ddof + 1, 2, min_count))

        return self._in_blocks(statistic, op, other)

    def mul(self, other: Rolling) -> Rolling:
        """The windows of the product of two series, each in its own scale of the last bar."""
        assert other.win == self.win, "`other` must have same `win` with `self`"
        (x, scale), (y, other_scale) = self._complete(), other._complete()
        product = x * y
        if scale is None:
            scale = other_scale
        elif other_scale is not None:
            # in the type of the result, so it isn't rounded to float32 for a float64 series
            dtype = torch.promote_types(product.dtype, torch.result_type(scale, other_scale))
            scale = scale.to(dtype) * other_scale.to(dtype)
        dates = self._dates if self._dates is not None else other._dates
        return Rolling(product, self.win, scale, self._fill * other._fill, dates)
