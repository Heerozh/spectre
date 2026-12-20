"""
@author: Heerozh (Zhang Jianhao)
@copyright: Copyright 2019-2020, Heerozh. All rights reserved.
@license: GPL-3.0-only
@email: heeroz@gmail.com
"""

import itertools
from collections.abc import Callable

import numpy as np
import torch

from ..config import Global
from .constants import DeviceConstant


class ParallelGroupBy:
    """Fast parallel group by"""

    GROUPBY_SORT_IN_GPU = False  # Enable it if your GPU >20G VRAM

    def __init__(self, keys: torch.Tensor):
        assert keys.min() >= 0
        n = keys.shape[0]
        # sort by key (keep key in GPU device)
        relative_key = keys + torch.linspace(0, 0.9, n, dtype=torch.double, device=keys.device)
        sorted_keys, sorted_indices = torch.sort(relative_key)
        sorted_keys, sorted_indices = sorted_keys.int(), sorted_indices.cpu()
        # get group boundary
        diff = sorted_keys[1:] - sorted_keys[:-1]
        boundary = (diff.nonzero(as_tuple=True)[0] + 1).tolist()
        boundary = np.array([0] + boundary + [n])
        del relative_key, sorted_keys, diff
        # get inverse indices
        width = np.diff(boundary).max()
        groups = len(boundary) - 1
        inverse_indices = sorted_indices.new_full((groups, width), n + 1)
        for start, end, i in zip(boundary[:-1], boundary[1:], range(groups)):
            inverse_indices[i, 0 : (end - start)] = sorted_indices[start:end]
        # flatten inverse_indices for sorting
        inverse_indices = inverse_indices.view(-1)
        # sorting in CPU or GPU?
        if self.GROUPBY_SORT_IN_GPU:
            inverse_indices = inverse_indices.to(keys.device, non_blocking=True)
            inverse_indices = torch.sort(inverse_indices)[1][:n]
        else:
            inverse_indices = torch.sort(inverse_indices)[1][:n]
            inverse_indices = inverse_indices.to(keys.device, non_blocking=True)
        # for fast split
        take_indices = sorted_indices.new_full((groups, width), -1)
        for start, end, i in zip(boundary[:-1], boundary[1:], range(groups)):
            take_indices[i, 0 : (end - start)] = sorted_indices[start:end]
        take_indices = take_indices.to(keys.device, non_blocking=True)
        # class members
        self._boundary = boundary
        self._sorted_indices = take_indices
        self._padding_mask = take_indices == -1
        self._inverse_indices = inverse_indices
        self._width = width
        self._groups = groups
        self._data_shape = (groups, width)

    @property
    def padding_mask(self):
        return self._padding_mask

    def split(self, data: torch.Tensor) -> torch.Tensor:
        ret = torch.take(data, self._sorted_indices)
        if ret.dtype in {torch.int8, torch.int16, torch.int32, torch.int64}:
            print(data)
            raise ValueError("tensor cannot be any type of int, recommended to use float32")
        if ret.dtype == torch.bool:
            ret.masked_fill_(self._padding_mask, False)
        else:
            ret.masked_fill_(self._padding_mask, np.nan)
        return ret

    def revert(self, split_data: torch.Tensor, dbg_str="None") -> torch.Tensor:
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
        return torch.take(split_data, self._inverse_indices)

    def create(self, dtype, values, nan_fill=np.nan):
        ret = self._sorted_indices.new_full(self._sorted_indices.shape, values, dtype=dtype)
        ret.masked_fill_(self._padding_mask, nan_fill)
        return ret


class DummyParallelGroupBy:
    def __init__(self, shape, device, dim=-1):
        self.dim = dim
        self._padding_mask = torch.full(shape, False, device=device).unsqueeze(dim)

    @property
    def padding_mask(self):
        return self._padding_mask

    def split(self, data: torch.Tensor) -> torch.Tensor:
        return data.unsqueeze(self.dim)

    def revert(self, split_data: torch.Tensor, dbg_str="None") -> torch.Tensor:
        return split_data.squeeze()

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
    there are more than 128 values, and 0 / 0 has one in float64, so a rank would count it.
    """
    return torch.sort(data.nan_to_num(np.nan, np.inf, -np.inf), dim=dim, stable=stable)


def rankdata(data: torch.Tensor, dim=1, ascending=True, method="average", normalize=False):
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


class Rolling:
    _split_multi = 1  # 0.5-1 recommended, you can tune this for kernel performance

    @classmethod
    def unfold(cls, x, win, fill=np.nan):
        nan_stack = x.new_full((x.shape[0], win - 1), fill)
        new_x = torch.cat((nan_stack, x), dim=1)
        return new_x.unfold(1, win, 1)

    def __init__(self, x: torch.Tensor, win: int, _adjustment: torch.Tensor = None, fill=np.nan):
        """
        :param fill: value of the window before the first data. Note that nan is True for bool
            tensor.
        """
        # todo win should support negative value
        self.values = self.unfold(x, win, fill)
        self.win = win
        self.device = x.device

        # rolling multiplication will consume lot of memory, split it by size
        memory_usage = self.values.nelement() * win / (1024.0**3)
        memory_usage *= Rolling._split_multi
        step = max(int(self.values.shape[1] / memory_usage), 1)
        boundary = list(range(0, self.values.shape[1], step)) + [self.values.shape[1]]
        self.split = list(itertools.pairwise(boundary))

        if _adjustment is not None:
            rolling_adj = Rolling(_adjustment, win)
            self.adjustments = rolling_adj.values
            self.adjustment_last = rolling_adj.last_nonnan()[:, :, None]
        else:
            self.adjustments = None
            self.adjustment_last = None

    def cpu(self):
        # un unfold, else will still got cuda out of memory
        size = (self.values.shape[0], self.values.shape[1] + self.values.shape[2] - 1)
        new_x = self.values.as_strided(size, (size[1], 1)).cpu()
        self.values = new_x.unfold(1, self.win, 1)
        if self.adjustments is not None:
            size = (
                self.adjustments.shape[0],
                self.adjustments.shape[1] + self.adjustments.shape[2] - 1,
            )
            new_x = self.adjustments.as_strided(size, (size[1], 1)).cpu()
            self.adjustments = new_x.unfold(1, self.win, 1)
            self.adjustment_last = self.adjustment_last.cpu()
        self.device = new_x.device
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

    def loc(self, i):
        if i == -1:
            # last doesn't need to adjust, just return directly
            return self.values[:, :, i]

        def _loc(x):
            return x[:, :, i]

        return self.agg(_loc)

    def last(self):
        return self.loc(-1)

    def last_nonnan(self, offset=0):
        return self.agg(lambda x: nanlast(x, dim=2, offset=offset))

    def first(self):
        return self.loc(0)

    def sum(self, axis=2):
        return self.agg(lambda x: x.sum(dim=axis))

    def nansum(self, axis=2):
        return self.agg(lambda x: nansum(x, dim=axis))

    def nanprod(self, axis=2):
        return self.agg(lambda x: nanprod(x, dim=axis))

    def mean(self, axis=2):
        return self.agg(lambda x: x.sum(dim=axis) / self.win)

    def nanmean(self, axis=2):
        return self.agg(lambda x: nanmean(x, dim=axis))

    def std(self, axis=2):
        # unbiased=False eq ddof=0
        return self.agg(lambda x: x.std(unbiased=False, dim=axis))

    def nanstd(self, axis=2, ddof=0):
        return self.agg(lambda x: nanstd(x, dim=axis, ddof=ddof))

    def var(self, axis=2):
        return self.agg(lambda x: x.var(unbiased=False, dim=axis))

    def nanvar(self, axis=2):
        return self.agg(lambda x: nanvar(x, dim=axis, ddof=0))

    def max(self):
        return self.agg(lambda x: x.max(dim=2)[0])

    def min(self):
        return self.agg(lambda x: x.min(dim=2)[0])

    def nanmax(self):
        return self.agg(lambda x: nanmax(x, dim=2))

    def nanmin(self):
        return self.agg(lambda x: nanmin(x, dim=2))
