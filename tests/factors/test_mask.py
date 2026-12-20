"""
Masks: a cross-section with a sparse one works on the slots it leaves, and the engine keeps the
result of its filter between runs. Neither may show in a result.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal

import spectre
from spectre import factors
from spectre.factors.mask import ComputedMask, ValidSlots, on_valid_slots

pytestmark = pytest.mark.filterwarnings("ignore:Warning!! delay_factor is set to False")

nan = np.nan
OHLCV = ("open", "high", "low", "close", "volume")
DATES = pd.date_range("2020-01-01", periods=40, freq="B", tz="UTC")
ASSETS = 24
START, END = DATES[20], DATES[-1]
close, volume = factors.OHLCV.close, factors.OHLCV.volume
# rounded, so there are ties
value = factors.ColumnDataFactor(inputs=("value",), should_delay=False)
member = factors.ColumnDataFactor(inputs=("member",), should_delay=False)


@pytest.fixture(scope="module")
def panel():
    """
    `member` marks 2 to 7 of the assets on each date, and less on the last dates of the panel. Some
    assets have gaps, some a short life, and `value` is missing or infinite now and then.
    """
    rng = np.random.default_rng(3)
    shape = len(DATES), ASSETS
    members = rng.random(shape).argsort(axis=1) < rng.integers(2, 8, (shape[0], 1))
    members[-4:] = False
    members[-3:, 5] = members[-2:, 9] = True
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.02, shape), axis=0)
    values = np.round(rng.normal(0, 3, shape), 0)
    values[rng.random(shape) < 0.1] = nan
    values[rng.random(shape) < 0.02] = np.inf
    columns = {
        **{column: prices * (1 + rng.normal(0, 0.01, shape)) for column in OHLCV[:4]},
        "volume": rng.integers(1, 1000, shape).astype(float),
        "value": values,
        "member": members.astype(float),
        "sector": np.broadcast_to(np.arange(ASSETS) % 3, shape),
    }
    index = pd.MultiIndex.from_product(
        [DATES, [f"A{i:02d}" for i in range(ASSETS)]], names=["date", "asset"]
    )
    df = pd.DataFrame({k: v.ravel() for k, v in columns.items()}, index=index)
    alive = rng.random(shape) > 0.05
    alive[:25, 2] = alive[30:, 5:8] = False
    alive[-3:, 5] = alive[-2:, 9] = True
    return df[alive.ravel()]


def make_engine(panel, device, filter_=None, **settings):
    engine = factors.FactorEngine(spectre.data.MemoryLoader(panel, ohlcv=OHLCV))
    if device == "cuda":
        engine.to_cuda(**settings)
    engine.set_filter(filter_)
    return engine


def run(engine, factor, start=START, end=END, delay_factor=False):
    engine.remove_all_factors()
    engine.add(factor, "test")
    return engine.run(start, end, delay_factor=delay_factor).test


# ------------------------------------ sparse masks ------------------------------------


def in_date_group(mask):
    mask.groupby = "date"
    return mask


MASKS = {
    "by_asset": lambda: member == 1,
    "by_date": lambda: in_date_group(member == 1),
    # NaN isn't equal to 0, so this one is True on the padding of its group
    "true on padding": lambda: in_date_group(~in_date_group(member == 0)),
    "universe": lambda: "universe",
}
CROSS_SECTIONS = {
    "rank": lambda m: value.rank(mask=m),
    "rank descending": lambda m: value.rank(mask=m, ascending=False, normalize=True),
    "rank dense": lambda m: value.rank(mask=m, method="dense", normalize=True),
    "rank ordinal": lambda m: value.rank(mask=m, method="ordinal"),
    "zscore": lambda m: value.zscore(mask=m),
    "zscore of sectors": lambda m: value.zscore(groupby="sector", mask=m),
    "zscore without mean": lambda m: close.zscore(mask=m, weight=0),
    "zscore weighted": lambda m: close.zscore(mask=m, weight=value.abs()),
    "demean": lambda m: value.demean(mask=m),
    "demean beta": lambda m: close.demean(mask=m, beta=volume / 500),
    "demean dict": lambda m: close.demean({f"A{i:02d}": i % 4 + 1 for i in range(9)}, mask=m),
    "demedian": lambda m: value.demedian(mask=m),
    "mean": lambda m: value.mean(mask=m),
    "mean weighted": lambda m: close.mean(mask=m, weight=volume),
    "mean of sectors": lambda m: value.mean(groupby="sector", mask=m),
    "median": lambda m: value.median(mask=m),
    "max": lambda m: value.max(mask=m),
    "min": lambda m: value.min(mask=m),
    "sum": lambda m: value.xs_sum(mask=m),
    "std": lambda m: close.std(mask=m),
    "quantile": lambda m: close.quantile(3, mask=m),
    "to_weight": lambda m: close.to_weight(mask=m),
    "to_weight without demean": lambda m: close.to_weight(mask=m, demean=False),
    "mad_clamp": lambda m: close.mad_clamp(1, mask=m),
    "mad_clamp fill": lambda m: close.mad_clamp(1, mask=m, fill=0.0),
    "mad_clamp center": lambda m: close.mad_clamp(1, mask=m, fill="center"),
    "mad_clamp mean": lambda m: close.mad_clamp(1, mask=m, mean=True),
    "winsorizing": lambda m: close.winsorizing(0.3, mask=m),
    "iqr": lambda m: factors.IQRNormalityFactor(inputs=(close,), mask=m),
    "ic": lambda m: factors.InformationCoefficient(close, volume, mask=m),
    "ic weighted": lambda m: factors.InformationCoefficient(close, volume, m, weight=value.abs()),
    "ic rank weighted": lambda m: factors.RankWeightedInformationCoefficient(close, volume, 3, m),
    "r2": lambda m: factors.CrossSectionR2(close, close + value, mask=m),
    "max corr": lambda m: factors.XSMaxCorrCoef(inputs=(close, volume, value), mask=m)[1],
    "under a window": lambda m: factors.MA(5, inputs=[value.rank(mask=m)]),
    "of a window": lambda m: factors.MA(5, inputs=[close]).rank(mask=m),
    "nested": lambda m: value.rank(mask=m).zscore(mask=m),
    "delayed": lambda m: close.rank(mask=m),
}


def assert_same_result(result, expected):
    assert_array_equal(result.index, expected.index)
    assert_allclose(result, expected, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("name", CROSS_SECTIONS)
def test_sparse_mask_changes_no_result(panel, device, monkeypatch, name, mask):
    def result():
        universe = MASKS["by_asset"]() if mask == "universe" else None
        factor = CROSS_SECTIONS[name](MASKS[mask]())
        return run(make_engine(panel, device, universe), factor, delay_factor=name == "delayed")

    packed = []
    pack = ValidSlots.pack
    monkeypatch.setattr(ValidSlots, "pack", lambda *args: packed.append(args) or pack(*args))
    on_slots = result()
    assert bool(packed) == (name != "demean dict")

    packed.clear()
    monkeypatch.setattr(ComputedMask, "slots", lambda *_: None)
    on_full_grid = result()
    assert not packed
    assert_same_result(on_slots, on_full_grid)
    assert on_slots.notna().any()


@pytest.mark.cuda
@pytest.mark.parametrize("members", [100, 140, 200])
@pytest.mark.parametrize("name", ["rank", "quantile", "mad_clamp"])
def test_missing_ratios_of_many_assets(name, members):
    """
    0 / 0 is a NaN with a sign, and `torch.sort` puts it first on CUDA if there are more than 128
    values. So the 100 slots of a mask would be in another order than the full grid.
    """
    rng = np.random.default_rng(0)
    shape = 5, 300
    missing = rng.random(shape) < 0.2
    columns = {
        **dict.fromkeys(OHLCV, np.ones(shape)),
        "profit": np.where(missing, 0, rng.normal(0, 1, shape)),
        "assets": np.where(missing, 0, 1.0),
        "member": (rng.random(shape).argsort(axis=1) < members).astype(float),
    }
    index = pd.MultiIndex.from_product(
        [DATES[:5], [f"A{i:03d}" for i in range(300)]], names=["date", "asset"]
    )
    wide = pd.DataFrame({k: v.ravel() for k, v in columns.items()}, index=index)
    profit, assets = (
        factors.ColumnDataFactor(inputs=(column,), should_delay=False)
        for column in ("profit", "assets")
    )

    def result(device):
        ratio, mask = profit / assets, member == 1
        factor = {
            "rank": lambda: ratio.rank(mask=mask),
            "quantile": lambda: ratio.quantile(5, mask=mask),
            "mad_clamp": lambda: ratio.mad_clamp(1, mask=mask),
        }[name]()
        return run(make_engine(wide, device), factor, start=DATES[0], end=DATES[4])

    assert_same_result(result("cuda"), result("cpu"))


class Slots(factors.CrossSectionFactor):
    """Keeps the shape of what `compute` gets."""

    inputs = (value,)
    shape = None

    @on_valid_slots("slots")
    def compute(self, data):
        self.shape = tuple(data.shape)
        return data


class SlotsOfASubclass(Slots):
    def compute(self, data):
        return super().compute(data)


def test_compute_gets_the_valid_slots(panel, device):
    engine = make_engine(panel, device)
    factor = Slots(mask=member == 1)
    run(engine, factor, start=DATES[0])
    assert factor.shape == (len(DATES), panel.member.groupby(level="date").sum().max())

    # two at least, `quantile` has a rule of its own for one
    factor = Slots(mask=(member == 1) & (close < 0))
    assert run(engine, factor, start=DATES[0]).isna().all()
    assert factor.shape == (len(DATES), 2)


@pytest.mark.parametrize(
    "factor",
    [
        Slots(),
        Slots(mask=member == 0),
        SlotsOfASubclass(mask=member == 1),
        # a masked slot of a filter isn't missing, it's a False like the one of a valid slot
        Slots(inputs=(value > 0,), mask=member == 1),
    ],
    ids=["no mask", "a mask of most assets", "a compute without the mark", "a filter as input"],
)
def test_compute_gets_the_full_grid(panel, device, factor):
    engine = make_engine(panel, device)
    run(engine, factor)
    assert factor.shape == tuple(engine.get_group_padding_mask("date").shape)


@pytest.mark.parametrize("marked", [False, True], ids=["grid", "slots"])
def test_compute_can_write_into_its_mask(panel, device, marked):
    """It doesn't reach the mask of the filter, which the next run reads again."""

    class WritesIntoItsMask(factors.CrossSectionFactor):
        def compute(self, data):
            self._get_computed_mask().fill_(False)
            return data

    if marked:
        on_valid_slots("slots")(WritesIntoItsMask.compute)
    engine = make_engine(panel, device, close.top(3))
    # one needs the whole mask, and the other one its slots
    readers = (SlotsOfASubclass(mask="universe"), value.demedian(mask="universe"))
    expected = [run(engine, reader) for reader in readers]
    run(engine, WritesIntoItsMask(inputs=[value], mask="universe"))
    for reader, result in zip(readers, expected):
        assert_same_result(run(engine, reader), result)


def test_mask_of_a_failed_run_is_gone(panel, device, monkeypatch):
    """`MedianFactor` asks for the mask in its `compute`."""
    engine = make_engine(panel, device)
    factor = close.median(mask=member == 1)

    def compute(self, data):
        raise ZeroDivisionError

    with monkeypatch.context() as patch:
        patch.setattr(type(factor), "compute", compute)
        with pytest.raises(ZeroDivisionError):
            run(engine, factor)
    assert_same_result(run(engine, factor.set_mask(None)), run(engine, close.median()))


# ------------------------------------ the kept filter ------------------------------------

computed = []  # gets an item each time `Highest` is computed


@pytest.fixture(autouse=True)
def nothing_computed():
    computed.clear()


class Highest(factors.FilterFactor):
    """The `n` highest of each date, or the lowest with an odd number of -1 in `signs`."""

    groupby = "date"
    _reads_across_group = True
    n = 3

    def __init__(self, source=close):
        super().__init__(inputs=(source.rank(),))
        self.signs = [-1, -1]
        self.weight = torch.ones(1)

    def compute(self, data):
        computed.append(self)
        keys = -data * np.prod(self.signs) * self.weight.to(data.device)
        ranks = keys.nan_to_num(np.inf).argsort(dim=1, stable=True).argsort(dim=1)
        return (ranks < self.n) & ~torch.isnan(data)


def fresh_run(engine, factor, **kwargs):
    """The expected result, from a new engine with the filter and the settings of `engine`."""
    count = len(computed)
    other = factors.FactorEngine(engine.loader_)
    other._device, other.max_backwards = engine.device, engine.max_backwards
    other.align_by_time, other.timezone = engine.align_by_time, engine.timezone
    other.set_filter(engine.get_filter())
    result = run(other, factor, **kwargs)
    del computed[count:]
    return result


@pytest.mark.parametrize("enable_stream", [False, pytest.param(True, marks=pytest.mark.cuda)])
def test_filter_is_computed_once(panel, device, enable_stream):
    """For all runs on the same rows, whatever reads it."""
    if enable_stream and device == "cpu":
        pytest.skip("only cuda has streams")
    filter_ = Highest()
    engine = make_engine(panel, device, filter_, enable_stream=enable_stream)
    for factor in (
        factors.MA(5, inputs=[value.demean(mask="universe")]),  # loads the rows for all of them
        close,
        value.rank(mask="universe"),
        value.zscore(groupby="sector", mask=filter_),
        volume.filter("universe"),
    ):
        result = run(engine, factor)
        assert len(computed) == 1
        assert_same_result(result, fresh_run(engine, factor))


def test_run_raw_gives_the_rows_of_run(panel, device):
    engine = make_engine(panel, device, Highest())
    engine.add([close, value.rank(mask="universe")], ["close", "rank"])
    raw, dates = engine.run_raw(START, END, delay_factor=False, return_index=True)
    frame = engine.run(START, END, delay_factor=False)
    assert_array_equal(dates, frame.index.get_level_values("date"))
    for name in frame:
        assert_allclose(raw[name].cpu(), frame[name])
    assert_array_equal(frame.groupby(level="date").size(), 3)


def test_filter_that_keeps_nothing(panel, device):
    engine = make_engine(panel, device, close < 0)
    for _ in range(2):
        assert len(run(engine, value.rank(mask="universe"))) == 0
        assert len(engine.run_raw(START, END, delay_factor=False)["test"]) == 0


def test_filter_of_one_row(panel, device):
    """One asset has a group of its own kind, and the last bar is all that a live run needs."""
    engine = make_engine(panel, device, factors.StaticAssets({"A00"}))
    engine.add([close, close.rank(mask="universe")], ["close", "rank"])
    last = panel.xs("A00", level="asset", drop_level=False).index[-1][0]
    frame = engine.run(last, last, delay_factor=False)
    raw = engine.run_raw(last, last, delay_factor=False)
    assert_allclose(frame, [[panel.close[last, "A00"], 1]], rtol=1e-6)
    assert_allclose([raw["close"].item(), raw["rank"].item()], frame.iloc[0])


def test_filter_as_a_factor(panel, device):
    """Such a factor is computed like any other, and reads the rows that the filter keeps."""
    filter_ = Highest()
    engine = make_engine(panel, device, filter_)
    for factor in (filter_, ~filter_ | filter_, filter_.float().mean(mask=filter_)):
        for _ in range(2):
            assert run(engine, factor).all()
    positive = close.rank(mask=filter_ & (value > 0))
    assert_same_result(run(engine, positive), fresh_run(engine, positive))


def set_filter_again(engine, filter_):
    """A change inside a tensor isn't seen, this is how to tell the engine."""
    filter_.weight.fill_(-1)
    engine.set_filter(filter_)


CHANGES = {
    "attribute": lambda engine, filter_: setattr(filter_, "n", 4),
    "list attribute": lambda engine, filter_: filter_.signs.append(-1),
    "attribute of an input": lambda engine, filter_: setattr(filter_.inputs[0], "ascending", False),
    "another input": lambda engine, filter_: filter_.inputs.__setitem__(0, volume.rank()),
    "mask": lambda engine, filter_: filter_.set_mask(value > 0),
    "mask of an input": lambda engine, filter_: filter_.inputs[0].set_mask(value > 0),
    "another filter": lambda engine, filter_: engine.set_filter(Highest(volume)),
    "the same filter": set_filter_again,
    "align_by_time": lambda engine, filter_: setattr(engine, "align_by_time", True),
    "timezone": lambda engine, filter_: setattr(engine, "timezone", "Asia/Shanghai"),
    "empty_cache": lambda engine, filter_: engine.empty_cache(),
}


@pytest.mark.parametrize("change", CHANGES)
def test_filter_is_computed_again_after_a_change(panel, device, change):
    filter_ = Highest()
    engine = make_engine(panel, device, filter_)
    factor = factors.MA(5, inputs=[value.rank(mask="universe")])
    before = run(engine, factor)
    computed.clear()

    CHANGES[change](engine, filter_)
    for _ in range(2):
        result = run(engine, factor)
        assert len(computed) == 1
        assert_same_result(result, fresh_run(engine, factor))
    if change not in ("timezone", "empty_cache", "align_by_time"):
        assert not result.equals(before)


@pytest.mark.filterwarnings("ignore:engine.max_backwards")
def test_filter_is_computed_again_if_the_history_is_cut(panel, device):
    """The rows stay in memory, but not the dates that a cross-section takes as complete."""
    engine = make_engine(panel, device, Highest())
    factor = factors.MA(5, inputs=[value.rank(mask="universe")])
    run(engine, factor)
    for max_backwards in (2, np.inf):
        engine.max_backwards = max_backwards
        computed.clear()
        run(engine, factor)
        run(engine, factor)
        assert len(computed) == 1


@pytest.mark.parametrize("name", ["n", "compute"])
def test_filter_is_computed_again_after_its_class_changed(panel, device, monkeypatch, name):
    engine = make_engine(panel, device, Highest())
    factor = value.rank(mask="universe")
    before = run(engine, factor)
    compute = Highest.compute
    changed = {"n": 4, "compute": lambda self, data: compute(self, -data)}
    monkeypatch.setattr(Highest, name, changed[name])
    result = run(engine, factor)
    assert len(computed) == 2
    assert not result.equals(before)
    assert_same_result(result, fresh_run(engine, factor))


def test_filter_is_computed_again_for_other_rows(panel, device):
    """And for another delay, then the filter moves by a bar."""
    engine = make_engine(panel, device, Highest())
    factor = value.rank(mask="universe")
    runs = [
        (dict(), 1),
        (dict(start=DATES[25]), 1),
        (dict(start=DATES[25]), 0),
        (dict(start=DATES[25], end=DATES[30]), 1),
        (dict(start=DATES[25], end=DATES[30], delay_factor=True), 1),
        (dict(start=DATES[25], end=DATES[30], delay_factor=True), 0),
        (dict(start=DATES[25], end=DATES[30]), 1),
        (dict(end=None), 1),
        (dict(end=None), 1),  # up to the last bar, there can be a new one
    ]
    for kwargs, count in runs:
        computed.clear()
        result = run(engine, factor, **kwargs)
        assert len(computed) == count, kwargs
        assert_same_result(result, fresh_run(engine, factor, **kwargs))

    # needs older bars than the ones in memory
    computed.clear()
    long = factors.MA(15, inputs=[factor])
    assert_same_result(run(engine, long, end=DATES[30]), fresh_run(engine, long, end=DATES[30]))


class Failing(factors.CustomFactor):
    inputs = (close.rank(mask="universe"),)

    def compute(self, data):
        raise ZeroDivisionError


@pytest.mark.parametrize("enable_stream", [False, pytest.param(True, marks=pytest.mark.cuda)])
def test_nothing_is_kept_after_an_error(panel, device, enable_stream):
    if enable_stream and device == "cpu":
        pytest.skip("only cuda has streams")
    filter_ = Highest()
    engine = make_engine(panel, device, filter_, enable_stream=enable_stream)
    factor = value.rank(mask="universe")
    for good_run_before in (False, True):
        if good_run_before:
            run(engine, factor)
        with pytest.raises(ZeroDivisionError):
            run(engine, Failing())
        computed.clear()
        assert_same_result(run(engine, factor), fresh_run(engine, factor))
        assert len(computed) == 1


def test_error_in_the_filter(panel, device, monkeypatch):
    engine = make_engine(panel, device, Highest())
    factor = value.rank(mask="universe")
    with monkeypatch.context() as patch:
        patch.setattr(Highest, "compute", Failing.compute)
        for _ in range(2):
            with pytest.raises(ZeroDivisionError):
                run(engine, factor)
    assert_same_result(run(engine, factor), fresh_run(engine, factor))


def test_filter_after_the_checks_of_the_engine(panel, device):
    """They change the data in memory, or the filter, for runs of their own."""
    engine = make_engine(panel, device, Highest())
    factor = close.rank(mask="universe")
    expected = fresh_run(engine, factor)
    for check in (
        lambda: engine.test_lookahead_bias(START, END),
        lambda: engine.get_price_matrix(START, END),
    ):
        assert_same_result(run(engine, factor), expected)
        check()
        assert_same_result(run(engine, factor), expected)


def test_lookahead_bias_of_the_filter(panel, device):
    """The check has to compute it again on the changed data. The delay cancels one of the bars."""
    engine = make_engine(panel, device, close.shift(-3).top(3))
    engine.add(value, "value")
    with pytest.raises(RuntimeError, match="look-ahead bias"):
        engine.test_lookahead_bias(START, END)


def test_circular_filter(panel, device):
    """Also after a run that has kept the result of the filter."""
    filter_ = Highest()
    engine = make_engine(panel, device, filter_)
    run(engine, close)
    filter_.inputs[0].set_mask("universe")
    with pytest.raises(ValueError, match="circular reference"):
        run(engine, close)


def test_two_engines_with_one_filter(panel, device):
    """Each keeps its own result, the factor is shared."""
    filter_, factor = Highest(), value.rank(mask="universe")
    one = make_engine(panel, device, filter_)
    other = make_engine(panel[panel.sector > 0], device, filter_)
    expected = [fresh_run(engine, factor) for engine in (one, other)]
    for _ in range(2):
        for engine, result in zip((one, other), expected):
            assert_same_result(run(engine, factor), result)
    assert len(computed) == 2


@pytest.mark.parametrize("seed", range(6))
def test_any_sequence_of_runs(panel, device, seed):
    """Every run twice, the second one has to compute the filter again."""
    rng = np.random.default_rng(seed)
    filter_ = Highest()
    engine = make_engine(panel, device, filter_)
    changes = ["attribute of an input", "another filter", "the same filter", "mask of an input"]
    makers = [
        lambda: close,
        lambda: value.rank(mask="universe"),
        lambda: factors.MA(int(rng.integers(2, 9)), inputs=[close.zscore(mask="universe")]),
        lambda: factors.OHLCV.open.mean(mask=engine.get_filter()),
    ]
    start, end = START, END
    for _ in range(25):
        if rng.random() < 0.2:
            start, end = DATES[rng.integers(15, 25)], DATES[rng.integers(30, 40)]
        if rng.random() < 0.3:
            CHANGES[rng.choice(changes)](engine, engine.get_filter())
        if rng.random() < 0.2:
            engine.get_filter().n = int(rng.integers(1, 6))
        kwargs = dict(start=start, end=end, delay_factor=bool(rng.random() < 0.4))
        factor = makers[rng.integers(len(makers))]()
        result = run(engine, factor, **kwargs)
        engine.set_filter(engine.get_filter())
        assert_same_result(result, run(engine, factor, **kwargs))
