"""
The named statistics of `Rolling` work on blocks of bars, and `agg` runs a kernel on the windows
themselves. The results have to be the same, whatever is in the data, so `agg` is the reference.
"""

import numpy as np
import pytest
import torch

from spectre import parallel
from spectre.parallel import Rolling

nan, inf = np.nan, np.inf
ASSETS, BARS = 48, 61
# the last ones are as long as the series, and longer
WINDOWS = [2, 3, 5, 20, 30, 60, 61, 62, 100]
PANELS = ["plain", "gaps", "sparse", "flat", "flat_gaps", "inf", "inf_gaps", "outlier"]
FLAT = slice(8, 36)


def make_panel(kind, dtype, device, seed=0):
    """Series with leading and trailing NaN, the last one has no value, and one `kind` of defect."""
    rng = np.random.default_rng(seed)
    x = 100 + 3 * rng.standard_normal((ASSETS, BARS))
    if "flat" in kind:
        x[:, FLAT] = x[:, FLAT.start : FLAT.start + 1]
    if "gaps" in kind:
        x[rng.random(x.shape) < 0.3] = nan
    if "sparse" in kind:
        x[rng.random(x.shape) < 0.85] = nan
    if "inf" in kind:
        x[rng.random(x.shape) < 0.02] = inf
        x[rng.random(x.shape) < 0.02] = -inf
        x[rng.random(x.shape) < 0.02] = 0
    if "outlier" in kind:
        x[:, 15] = 1e15
    x[:8, :17] = nan
    x[4:16, 43:] = nan
    x[-1] = nan
    return torch.tensor(x, dtype=dtype, device=device)


def make_multipliers(device, seed=0, share=0.04):
    """
    Like the ones of a loader: an event changes all bars before it, and the last bar has 1.
    `share` is how many of the bars have one.
    """
    rng = np.random.default_rng(seed + 100)
    events = np.where(rng.random((ASSETS, BARS)) < share, rng.uniform(0.3, 1, (ASSETS, BARS)), 1)
    multipliers = np.ones((ASSETS, BARS))
    multipliers[:, :-1] = events[:, :0:-1].cumprod(axis=1)[:, ::-1]
    return torch.tensor(multipliers, dtype=torch.float32, device=device)


def make_dates(device, share=0.04):
    """
    The number of the date of each bar. Assets are listed on different ones, and `share` is how many
    of the bars follow a halt.
    """
    rng = np.random.default_rng(200)
    halts = np.where(rng.random((ASSETS, BARS)) < share, rng.integers(1, 45, (ASSETS, BARS)), 0)
    dates = np.arange(BARS) + halts.cumsum(axis=1) + rng.integers(0, 40, (ASSETS, 1))
    return torch.tensor(dates, dtype=torch.int32, device=device)


def rolling_of(kind, win, dtype, device, adjusted=False, seed=0):
    multipliers = make_multipliers(device, seed) if adjusted else None
    return Rolling(make_panel(kind, dtype, device, seed), win, multipliers)


# ------------------------------------ the statistics ------------------------------------
# name: (the statistic, the kernel for `agg`, what the rounding is in proportion to)


def no_rounding(*series):
    """It's one of the values of the window, so a new high is equal to the close it comes from."""
    return torch.zeros(series[0].shape[:2], dtype=torch.float64, device=series[0].device)


def largest(x):
    return x.abs().nan_to_num(0, posinf=0).amax(dim=2).double().clamp(min=1e-30)


def total(x):
    return largest(x) * x.shape[2]


def square(x):
    return largest(x) ** 2


def over_spread(x):
    """For a result that is divided by the spread, which can be small next to the values."""
    ratio = total(x) / parallel.nanstd(x, dim=2).double()
    return ratio.nan_to_num(1, posinf=1).clamp(min=1)


def at_least(min_count, kernel):
    """`kernel` where a window has `min_count` valid values, or pairs."""

    def op(*series):
        valid = ~torch.isnan(torch.stack(series).prod(dim=0))
        return kernel(*series).masked_fill(valid.sum(dim=2) < min_count, nan)

    return op


def zscore(x):
    samples = x - parallel.nanmin(x, dim=2).unsqueeze(-1)
    std = parallel.nanstd(samples, dim=2)
    mean = parallel.nanmean(samples, dim=2)
    return (samples[:, :, -1] - mean) / std.masked_fill(std == 0, nan)


def count(x):
    return (~torch.isnan(x)).float().sum(dim=2)


def mean_of_product(x, y):
    return parallel.nanmean(x * y, dim=2)


ONE_SERIES = {
    "nanmean": (lambda r: r.nanmean(), lambda x: parallel.nanmean(x, 2), largest),
    "nanstd": (lambda r: r.nanstd(), lambda x: parallel.nanstd(x, 2), largest),
    "nanstd ddof=1": (lambda r: r.nanstd(ddof=1), lambda x: parallel.nanstd(x, 2, 1), largest),
    "nanstd ddof=3": (lambda r: r.nanstd(ddof=3), lambda x: parallel.nanstd(x, 2, 3), largest),
    "nanvar": (lambda r: r.nanvar(), lambda x: parallel.nanvar(x, 2), square),
    "nanvar ddof=1": (lambda r: r.nanvar(ddof=1), lambda x: parallel.nanvar(x, 2, 1), square),
    "nansum": (lambda r: r.nansum(), lambda x: parallel.nansum(x, 2), total),
    "nansum min_count=2": (
        lambda r: r.nansum(min_count=2),
        at_least(2, lambda x: parallel.nansum(x, 2)),
        total,
    ),
    "nanmax": (lambda r: r.nanmax(), lambda x: parallel.nanmax(x, 2), no_rounding),
    "nanmin": (lambda r: r.nanmin(), lambda x: parallel.nanmin(x, 2), no_rounding),
    "zscore": (lambda r: r.zscore(), zscore, over_spread),
    "count": (lambda r: r.count(), count, no_rounding),
    "sum": (lambda r: r.sum(), lambda x: x.sum(2), total),
    "mean": (lambda r: r.mean(), lambda x: x.sum(2) / x.shape[2], largest),
    "std": (lambda r: r.std(), lambda x: x.std(2, unbiased=False), largest),
    "var": (lambda r: r.var(), lambda x: x.var(2, unbiased=False), square),
    "max": (lambda r: r.max(), lambda x: x.max(2)[0], no_rounding),
    "min": (lambda r: r.min(), lambda x: x.min(2)[0], no_rounding),
    "first": (lambda r: r.first(), lambda x: x[:, :, 0], no_rounding),
    "loc 1": (lambda r: r.loc(1), lambda x: x[:, :, 1], no_rounding),
    "loc -2": (lambda r: r.loc(-2), lambda x: x[:, :, -2], no_rounding),
    "last_nonnan": (lambda r: r.last_nonnan(), lambda x: parallel.nanlast(x, 2), no_rounding),
    "last_nonnan offset=1": (
        lambda r: r.last_nonnan(offset=1),
        lambda x: parallel.nanlast(x, 2, offset=1),
        no_rounding,
    ),
}
TWO_SERIES = {
    "corr": (
        lambda x, y: x.corr(y),
        lambda x, y: parallel.pearsonr(x, y, dim=2, ddof=1),
        lambda x, y: over_spread(x) + over_spread(y),
    ),
    "corr min_count=5": (
        lambda x, y: x.corr(y, ddof=1, min_count=5),
        at_least(5, lambda x, y: parallel.pearsonr(x, y, dim=2, ddof=1)),
        lambda x, y: over_spread(x) + over_spread(y),
    ),
    "cov": (
        lambda x, y: x.cov(y),
        lambda x, y: parallel.covariance(x, y, dim=2, ddof=1),
        lambda x, y: largest(x) * largest(y),
    ),
    "cov ddof=0": (
        lambda x, y: x.cov(y, ddof=0),
        lambda x, y: parallel.covariance(x, y, dim=2, ddof=0),
        lambda x, y: largest(x) * largest(y),
    ),
    "cov min_count=5": (
        lambda x, y: x.cov(y, ddof=1, min_count=5),
        at_least(5, lambda x, y: parallel.covariance(x, y, dim=2, ddof=1)),
        lambda x, y: largest(x) * largest(y),
    ),
    "nanaverage": (
        lambda x, y: x.nanaverage(y),
        lambda x, y: parallel.nanaverage(x, y, dim=2),
        lambda x, y: largest(x),
    ),
    "nanmean of mul": (
        lambda x, y: x.mul(y).nanmean(),
        mean_of_product,
        lambda x, y: largest(x) * largest(y),
    ),
}


def assert_same(result, expected, scale, rounding):
    """The same missing and infinite values, and the others up to `rounding` times `scale`."""
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    result, expected = result.double(), expected.double()
    assert torch.equal(torch.isnan(result), torch.isnan(expected)), "missing values"
    finite = torch.isfinite(expected)
    assert torch.equal(result[torch.isinf(expected)], expected[torch.isinf(expected)]), "inf"
    excess = ((result - expected).abs() - rounding * scale)[finite]
    assert excess.numel() == 0 or excess.max().item() <= 0


def assert_identical(result, expected):
    """Every bit, and NaN in the same places."""
    assert torch.equal(torch.isnan(result), torch.isnan(expected))
    assert torch.equal(result.nan_to_num(0), expected.nan_to_num(0))


def check(statistics, *rollings):
    first, *others = rollings
    # the kernels add up in the type of the series
    rounding = 64 * max(torch.finfo(r.values.dtype).eps for r in rollings)
    for name, (statistic, kernel, scale) in statistics.items():
        expected = first.agg(kernel, *others)
        try:
            assert_same(statistic(*rollings), expected, first.agg(scale, *others), rounding)
        except AssertionError as e:
            raise AssertionError(f"{name}: {e}") from e


@pytest.fixture(params=[torch.float32, torch.float64], ids=["float32", "float64"])
def dtype(request):
    return request.param


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    """So the assets of a panel take more than one, and the last one is smaller."""
    monkeypatch.setattr(Rolling, "_block_bars", 20 * BARS)


# ------------------------------------ the same as `agg` ------------------------------------


@pytest.mark.parametrize("adjusted", [False, True], ids=["raw", "adjusted"])
@pytest.mark.parametrize("win", WINDOWS)
@pytest.mark.parametrize("kind", PANELS)
def test_statistics_are_the_same_as_agg(device, dtype, kind, win, adjusted):
    check(ONE_SERIES, rolling_of(kind, win, dtype, device, adjusted))


@pytest.mark.parametrize("adjusted", [False, True], ids=["raw", "adjusted"])
@pytest.mark.parametrize("win", WINDOWS)
@pytest.mark.parametrize("kind", PANELS)
def test_statistics_of_two_series_are_the_same_as_agg(device, dtype, kind, win, adjusted):
    """Each series has missing bars, infinities and events of its own."""
    x, y = (rolling_of(kind, win, dtype, device, adjusted, seed) for seed in (0, 1))
    check(TWO_SERIES, x, y)


@pytest.mark.parametrize("with_dates", [False, True])
@pytest.mark.parametrize("bars", [1, 2])
def test_shortest_series(device, bars, with_dates):
    x, y = (make_panel(kind, torch.float64, device)[:, 20 : 20 + bars] for kind in PANELS[:2])
    dates = make_dates(device)[:, 20 : 20 + bars] if with_dates else None
    check(ONE_SERIES, Rolling(x, 3, dates=dates))
    check(TWO_SERIES, Rolling(x, 3, dates=dates), Rolling(y, 3, dates=dates))


def test_window_of_one_bar(device):
    """`std` of it is 0, and `nanstd` is missing."""
    x, y = (rolling_of(kind, 1, torch.float64, device) for kind in PANELS[:2])
    needs_two = ("loc 1", "loc -2", "last_nonnan offset=1")
    check({k: v for k, v in ONE_SERIES.items() if k not in needs_two}, y)
    check(TWO_SERIES, x, y)


@pytest.mark.parametrize("adjusted", [(False, True), (True, False)])
def test_two_types_with_one_adjusted_series(device, adjusted):
    x = rolling_of("gaps", 5, torch.float32, device, adjusted[0])
    y = rolling_of("gaps", 5, torch.float64, device, adjusted[1], seed=1)
    assert x.corr(y).dtype == torch.float64
    check(TWO_SERIES, x, y)
    check(TWO_SERIES, y, x)


@pytest.mark.parametrize("win", [2, 5, 20, 62])
def test_missing_multipliers(device, win):
    """
    Rows added by `engine.align_by_time` have none, and a shift leaves some too. Such a value is
    missing, and a window is in the scale of its last valid multiplier.
    """
    x = make_panel("plain", torch.float64, device)
    multipliers = make_multipliers(device)
    scattered = np.random.default_rng(7).random(x.shape) < 0.2
    multipliers[torch.tensor(scattered, device=device)] = nan
    multipliers[20:30, :9] = nan
    multipliers[25:35, 50:] = nan
    multipliers[40] = nan
    rolling = Rolling(x, win, multipliers)
    check(ONE_SERIES, rolling)
    check(TWO_SERIES, rolling, rolling_of("gaps", win, torch.float64, device, True, seed=1))


@pytest.mark.parametrize("share", [0.2, 0.6])
@pytest.mark.parametrize("win", [2, 7, 30])
def test_many_events(device, win, share):
    """Several in a window, or one on most bars, like an exchange rate. Then it's left to `agg`."""
    multipliers = [make_multipliers(device, seed, share) for seed in (0, 1)]
    x, y = (
        Rolling(make_panel("gaps", torch.float64, device, seed), win, multipliers[seed])
        for seed in (0, 1)
    )
    check(ONE_SERIES, x)
    check(TWO_SERIES, x, y)


@pytest.mark.parametrize("win", [2, 3, 5, 10, 30])
def test_a_plateau_over_an_event_has_no_spread(device, dtype, win):
    """
    The highest price of 10 bars stays the same for some days. On an event it moves to another
    scale, and rounding must not give it a spread there, `agg` finds none.
    """
    multipliers = make_multipliers(device)
    highest = Rolling(make_panel("plain", dtype, device), 10, multipliers).nanmax()
    plateau = Rolling(highest, win, multipliers)
    std, expected = plateau.nanstd(), plateau.agg(lambda x: parallel.nanstd(x, dim=2))
    assert torch.equal(std == 0, expected == 0)
    if win < 10:
        over_event = multipliers != multipliers.roll(win - 1, dims=1)
        assert (over_event & (std == 0))[:, win:].any()
    check(ONE_SERIES, plateau)
    check(TWO_SERIES, plateau, rolling_of("plain", win, dtype, device, True, seed=1))


@pytest.mark.parametrize("fill", [0.0, inf])
def test_another_value_before_the_first_bar(device, fill):
    """It is a value of the window like the others."""
    x, y = (make_panel("gaps", torch.float64, device, seed) for seed in (0, 1))
    check(ONE_SERIES, Rolling(x, 5, fill=fill))
    check(TWO_SERIES, Rolling(x, 5, fill=fill), Rolling(y, 5, fill=fill))


def test_windows_of_a_filter(device):
    x = make_panel("gaps", torch.float32, device) > 100
    rolling = Rolling(x, 3, fill=False)
    assert torch.equal(rolling.last(), x)
    assert torch.equal(rolling.first()[:, 2:], x[:, :-2])
    assert not rolling.first()[:, :2].any()
    assert torch.equal(rolling.count(), torch.full(x.shape, 3.0, device=device))


@pytest.mark.parametrize("win", WINDOWS)
@pytest.mark.parametrize("kind", PANELS)
def test_blocks_of_dates_are_the_same_as_agg(device, kind, win):
    """With listings and halts, the blocks have fewer bars than `win`."""
    dates = make_dates(device)
    x, y = (
        Rolling(
            make_panel(kind, torch.float64, device, seed),
            win,
            make_multipliers(device, seed),
            dates=dates,
        )
        for seed in (0, 1)
    )
    check(ONE_SERIES, x)
    check(TWO_SERIES, x, y)


# ------------------------------------ what `agg` can't show ------------------------------------


@pytest.mark.parametrize("win", [2, 3, 5, 20, 45])
@pytest.mark.parametrize("kind", ["plain", "gaps", "flat_gaps", "outlier"])
def test_windows_of_the_same_dates_tie(device, kind, win):
    """
    A series with one value for a date, like the mean of the market. A rank would spread out what a
    different order of the additions leaves in the last bit.
    """
    dates = make_dates(device, share=0.01).long()
    x, y = (
        make_panel(kind, torch.float64, device, seed)[16:36].view(-1)[: dates.max() + 1][dates]
        for seed in (0, 1)
    )
    windows = Rolling.unfold(dates.double(), win, fill=-1).reshape(-1, win)
    _, window = windows.unique(dim=0, return_inverse=True)
    assert len(window) > 1.5 * window.max()

    def assert_ties(result):
        result = result.view(-1)
        for reduce in ("amin", "amax"):
            same = torch.zeros_like(result).scatter_reduce_(
                0, window, result.nan_to_num(-9e99), reduce, include_self=False
            )
            assert torch.equal(same[window], result.nan_to_num(-9e99))

    x, y = (Rolling(series, win, dates=dates) for series in (x, y))
    for statistic, *_ in ONE_SERIES.values():
        assert_ties(statistic(x))
    for statistic, *_ in TWO_SERIES.values():
        assert_ties(statistic(x, y))


@pytest.mark.parametrize("value", [3, 0.1, 1 / 3, 1e15 / 7, -1e-7])
@pytest.mark.parametrize("win", [2, 3, 7, 20, 28])
@pytest.mark.parametrize("kind", ["plain", "gaps", "inf", "outlier"])
def test_equal_values_have_no_spread(device, dtype, kind, win, value):
    """Whatever was before them. What rounding leaves would get a correlation and a score."""
    x = make_panel(kind, dtype, device)
    x[:, FLAT] = x[:, FLAT].masked_fill(~torch.isnan(x[:, FLAT]), value)
    x, other = Rolling(x, win), rolling_of("plain", win, dtype, device, seed=1)
    in_flat = slice(FLAT.start + win - 1, FLAT.stop)

    valid = x.count()[:, in_flat]
    results = x.nanmean(), x.nanaverage(other), x.nanstd(), x.cov(x)
    mean, weighted, std, cov = (s[:, in_flat] for s in results)
    assert torch.equal(mean[valid > 0], torch.full_like(mean, value)[valid > 0])
    weighted = weighted[~torch.isnan(weighted)]
    assert len(weighted) > 0 and torch.equal(weighted, torch.full_like(weighted, value))
    assert (std[valid > 1] == 0).all()
    assert (cov[valid > 1] == 0).all()
    for undefined in (x.zscore(), x.corr(x), x.corr(other), other.corr(x)):
        assert torch.isnan(undefined[:, in_flat]).all()


@pytest.mark.parametrize("adjusted", [False, True], ids=["raw", "adjusted"])
@pytest.mark.parametrize("win", [2, 5, 20, 60])
@pytest.mark.parametrize("kind", PANELS)
def test_correlation_of_a_series_with_itself_is_one(device, dtype, kind, win, adjusted):
    """Noise around 1 would be a series for the next window, and a rank would spread it out."""
    multipliers = make_multipliers(device) if adjusted else None
    data = make_panel(kind, dtype, device)
    x, opposite = Rolling(data, win, multipliers), Rolling(-data, win, multipliers)
    has_spread = x.nanstd() > 0
    assert has_spread.any()
    for other, expected in ((x, 1), (opposite, -1)):
        corr = x.corr(other)
        assert (corr[has_spread] == expected).all()
        assert torch.isnan(corr[~has_spread]).all()
    # and it doesn't matter which series is the first
    y = rolling_of(kind, win, dtype, device, adjusted, seed=1)
    assert_identical(x.corr(y), y.corr(x))


@pytest.mark.parametrize("win", [3, 10, 49])
def test_windows_of_the_same_whole_numbers_tie(device, dtype, win):
    """
    Like the share of days with a gain, whatever days it were. A rank of the assets would tell them
    apart by the last bit, if it depended on the order or on the bar a block starts on.
    """

    def signs(seed):
        x = make_panel("gaps", dtype, device, seed)
        return ((x > 100).to(dtype) - (x < 100).to(dtype)).masked_fill(torch.isnan(x), nan)

    def assert_ties(result, *same):
        result = result.double().nan_to_num(-9).view(-1)
        same = torch.stack([t.double().nan_to_num(-9) for t in same], dim=-1).view(len(result), -1)
        _, group = same.unique(dim=0, return_inverse=True)
        lowest, highest = (
            torch.zeros_like(result).scatter_reduce_(0, group, result, reduce, include_self=False)
            for reduce in ("amin", "amax")
        )
        assert torch.equal(lowest, highest)

    x, y = signs(0), signs(1)
    r = Rolling(x, win)
    sums = r.count(), r.nansum(), Rolling(x * x, win).nansum()
    assert_identical(r.nanmean(), sums[1] / sums[0].to(dtype))
    for result in (r.nanstd(), r.nanstd(ddof=1), r.nanvar()):
        assert_ties(result, *sums)
    assert_ties(r.zscore(), *sums, x)

    x, y = x.masked_fill(torch.isnan(y), nan), y.masked_fill(torch.isnan(x), nan)
    r, s = Rolling(x, win), Rolling(y, win)
    sums = r.count(), *(Rolling(t, win).nansum() for t in (x, y, x * x, y * y, x * y))
    for result in (r.corr(s), r.cov(s)):
        assert_ties(result, *sums)


@pytest.mark.parametrize("adjusted", [False, True], ids=["raw", "adjusted"])
@pytest.mark.parametrize("kind", PANELS)
def test_missing_results_are_sorted_last(device, dtype, kind, adjusted):
    """
    0 / 0 is a NaN with a sign, and if a row has more than 128 values, CUDA sorts those before all
    numbers. The rank of a statistic would count them.
    """

    def wide(seed):  # 288 assets
        panels = [make_panel(kind, dtype, device, seed + i) for i in range(6)]
        multipliers = [make_multipliers(device, seed + i) for i in range(6)]
        return Rolling(torch.cat(panels), 5, torch.cat(multipliers) if adjusted else None)

    x, y = wide(0), wide(6)
    for statistics, rollings in ((ONE_SERIES, (x,)), (TWO_SERIES, (x, y))):
        for name, (statistic, *_) in statistics.items():
            by_date = statistic(*rollings).T.contiguous()
            assert not torch.signbit(by_date[torch.isnan(by_date)]).any(), name
            assert_identical(parallel.rankdata(by_date).cpu(), parallel.rankdata(by_date.cpu()))


@pytest.mark.parametrize("value", [1e15, inf, -inf])
@pytest.mark.parametrize("win", [2, 5, 20, 45])
@pytest.mark.parametrize("kind", ["plain", "gaps"])
def test_a_value_is_only_in_its_own_windows(device, kind, win, value):
    """In a running sum over all bars, an inf or the rounding of 1e15 stays for good."""
    bar = 23
    without, other = (make_panel(kind, torch.float64, device, seed) for seed in (0, 1))
    without[:, bar] = nan
    x = without.clone()
    x[:, bar] = value
    outside = torch.ones(BARS, dtype=torch.bool, device=device)
    outside[bar : bar + win] = False
    for statistic, *_ in ONE_SERIES.values():
        result, expected = (statistic(Rolling(series, win)) for series in (x, without))
        assert_identical(result[:, outside], expected[:, outside])
    for statistic, *_ in TWO_SERIES.values():
        result, expected = (
            statistic(Rolling(series, win), Rolling(other, win)) for series in (x, without)
        )
        assert_identical(result[:, outside], expected[:, outside])


@pytest.mark.parametrize("bars", [21, 40, 59])
@pytest.mark.parametrize("win", [2, 5, 20])
@pytest.mark.parametrize("kind", ["plain", "gaps", "sparse", "inf_gaps"])
def test_later_bars_change_nothing(device, dtype, kind, win, bars):
    series = [make_panel(kind, dtype, device, seed) for seed in (0, 1)]
    for statistics, n in ((ONE_SERIES, 1), (TWO_SERIES, 2)):
        for statistic, *_ in statistics.values():
            result = statistic(*(Rolling(x, win) for x in series[:n]))
            expected = statistic(*(Rolling(x[:, :bars], win) for x in series[:n]))
            assert_identical(result[:, :bars], expected)


@pytest.mark.parametrize("bars", [21, 40, 59])
@pytest.mark.parametrize("win", [2, 5, 20])
@pytest.mark.parametrize("kind", ["plain", "gaps", "flat"])
def test_later_events_change_nothing(device, dtype, kind, win, bars):
    """
    A new event changes the multipliers of all bars before it, on the last of the first `bars` they
    were 1 until then. They are float32, so the ratio of two of them can round to its neighbour, and
    nothing more may change.
    """
    now, before = [], []
    for seed in (0, 1):
        x, multipliers = make_panel(kind, dtype, device, seed), make_multipliers(device, seed)
        now.append(Rolling(x, win, multipliers))
        as_loaded = (multipliers / multipliers[:, bars - 1 : bars])[:, :bars]
        before.append(Rolling(x[:, :bars], win, as_loaded))
    for statistics, n in ((ONE_SERIES, 1), (TWO_SERIES, 2)):
        for statistic, _, scale in statistics.values():
            first, *others = before[:n]
            scale = first.agg(largest if scale is no_rounding else scale, *others)
            assert_same(statistic(*now[:n])[:, :bars], statistic(*before[:n]), scale, 1e-6)


def test_windows_are_unfolded_on_demand(device, monkeypatch):
    """They take `win` times the memory of the series, once `agg` reads them."""
    x, multipliers = make_panel("gaps", torch.float64, device), make_multipliers(device)
    other = Rolling(make_panel("gaps", torch.float64, device, seed=1), 5, multipliers)
    with monkeypatch.context() as patch:
        patch.setattr(Rolling, "unfold", lambda *_: pytest.fail("unfolded the windows"))
        rolling = Rolling(x, 5, multipliers)
        for statistic, *_ in ONE_SERIES.values():
            statistic(rolling)
        for statistic, *_ in TWO_SERIES.values():
            statistic(rolling, other)

    assert rolling.values.shape == rolling.adjustments.shape == (ASSETS, BARS, 5)
    assert torch.isnan(rolling.values[:, 1, :3]).all()
    for bar in (4, 20, BARS - 1):
        window = slice(bar - 4, bar + 1)
        assert_identical(rolling.values[:, bar], x[:, window])
        assert_identical(rolling.adjustments[:, bar], multipliers[:, window])
        assert_identical(rolling.adjustment_last[:, bar, 0], multipliers[:, bar])


def test_a_write_into_the_windows_reaches_the_statistics(device):
    x = make_panel("gaps", torch.float64, device)
    rolling = Rolling(x, 5)
    rolling.values[:, 30, -1] = 7
    changed = x.clone()
    changed[:, 30] = 7
    for statistic, *_ in ONE_SERIES.values():
        assert_identical(statistic(rolling), statistic(Rolling(changed, 5)))


def test_a_write_into_a_result_leaves_the_series(device):
    """The series can be the cached result of a factor, which others still have to read."""
    x = make_panel("gaps", torch.float64, device)
    expected = x.clone()
    for statistic, *_ in [*ONE_SERIES.values(), (lambda r: r.last(),), (lambda r: r.loc(4),)]:
        statistic(Rolling(x, 5)).fill_(7)
        assert_identical(x, expected)


def test_series_of_any_layout(device):
    """A transposed tensor, and one with the same memory for all assets."""
    x = make_panel("gaps", torch.float64, device)
    for series in (x.T.contiguous().T, x[:1].expand(ASSETS, BARS)):
        for statistic, *_ in ONE_SERIES.values():
            assert_identical(statistic(Rolling(series, 5)), statistic(Rolling(series.clone(), 5)))


def test_bar_outside_of_the_window(device):
    rolling = rolling_of("plain", 5, torch.float64, device)
    for i in (5, -6):
        with pytest.raises(IndexError):
            rolling.loc(i)


def test_series_with_another_window(device):
    x, y = (rolling_of("plain", win, torch.float64, device) for win in (5, 6))
    for statistic, *_ in TWO_SERIES.values():
        with pytest.raises(AssertionError, match="same `win`"):
            statistic(x, y)


@pytest.mark.cuda
def test_rolling_on_cpu_after_cuda():
    """What a factor does if CUDA runs out of memory."""
    x, multipliers = make_panel("gaps", torch.float64, "cuda"), make_multipliers("cuda")
    expected = Rolling(x.cpu(), 5, multipliers.cpu()).nanstd()
    rolling = Rolling(x, 5, multipliers)
    for use in (lambda: None, rolling.nanstd, lambda: rolling.values):
        use()
        assert_identical(rolling.cpu().nanstd(), expected)
        assert rolling.device.type == rolling.values.device.type == "cpu"


@pytest.mark.cuda
def test_memory_does_not_grow_with_the_window(monkeypatch):
    monkeypatch.undo()  # the chunks of the module
    x = torch.rand(512, 4096, device="cuda")

    def peak(win):
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        Rolling(x, win).nanstd()
        return torch.cuda.max_memory_allocated() - before

    assert peak(500) < 1.3 * peak(5)
