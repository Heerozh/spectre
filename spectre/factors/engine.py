"""
@author: Heerozh (Zhang Jianhao)
@copyright: Copyright 2019-2020, Heerozh. All rights reserved.
@license: GPL-3.0-only
@email: heeroz@gmail.com
"""

import uuid
import warnings
from collections.abc import Iterable
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from ..config import Global
from ..data import DataLoader
from ..parallel import DummyParallelGroupBy, ParallelGroupBy, pad_2d
from ..plotting import plot_chart, plot_quantile_and_cumulative_returns
from .datafactor import AdjustedColumnDataFactor, ColumnDataFactor
from .factor import BaseFactor, CustomFactor
from .filter import FilterFactor, StaticAssets
from .mask import ComputedMask, KeptFilter


class NoBarError(ValueError):
    """No bar in the range. Live the next one may just not have come yet."""


class OHLCV:
    open = ColumnDataFactor(inputs=("",), should_delay=False)
    high = ColumnDataFactor(inputs=("",))
    low = ColumnDataFactor(inputs=("",))
    close = ColumnDataFactor(inputs=("",))
    volume = ColumnDataFactor(inputs=("",))


class FactorEngine:
    """
    Engine for compute factors, used for back-testing and alpha-research both.
    """

    # friend private:

    @property
    def dataframe_(self):
        return self._dataframe

    @property
    def loader_(self):
        return self._loader

    def get_group_(self, group_name):
        return self._groups[group_name]

    @property
    def cache_hash(self):
        return self._cache_hash

    def _upload_column(self, data_column: str) -> torch.Tensor:
        values = self._dataframe[data_column].to_numpy()
        if not values.flags.writeable:
            # Copy-on-Write of pandas 3 returns read-only array, which torch doesn't support
            values = values.copy()
        return torch.from_numpy(values).to(self._device, non_blocking=True)

    def column_to_tensor_(self, data_column) -> torch.Tensor:
        # cache data with column prevent double copying
        if data_column not in self._column_cache:
            self._column_cache[data_column] = self._upload_column(data_column)
        return self._column_cache[data_column]

    def column_to_group_(self, data_column: str, group: str, dtype=None) -> torch.Tensor:
        """
        The column in the layout of `group`. Every run reads it again, so it's kept in the order of
        the group, which is the fastest to lay out. The grid itself would take twice the memory.
        """
        if isinstance(group, torch.Tensor):
            data = self.column_to_tensor_(data_column)
            return self.group_by_(data if dtype is None else data.to(dtype), group)
        key = ("sorted", data_column, group, dtype)
        if key not in self._column_cache:
            data = self._upload_column(data_column)
            data = data if dtype is None else data.to(dtype)
            self._column_cache[key] = self._groups[group].sort(data)
        return self._groups[group].lay_out(self._column_cache[key])

    def column_to_multipliers_(self, data_column: str, group: str) -> torch.Tensor:
        """One tensor for all factors of a column, so its identity tells that they are one scale."""
        key = ("multipliers", data_column, group)
        if key not in self._column_cache:
            data = self.group_by_(self._upload_column(data_column), group)
            # The rows added by align_by_time have no multiplier. Give them what the loader would
            # have: the one of the bar before them, or of the first bar of the asset.
            self._column_cache[key] = pad_2d(pad_2d(data).flip(1)).flip(1)
        return self._column_cache[key]

    def _column_to_group_codes(self, column: str) -> np.ndarray:
        """Integer codes of a column of any type, in the order of its values."""
        series = self._dataframe[column]
        if self._added_rows is not None and column != self._loader.time_category:
            # A row added by align_by_time has no value here, but it has an asset. Not its own
            # group: a factor can fill the row, and it would be read against unrelated assets.
            by_asset = series.groupby(level=1, observed=True)
            series = series.where(~self._added_rows, by_asset.ffill().fillna(by_asset.bfill()))
        assert not series.isna().any(), column
        if column == self._loader.time_category:
            # already ids, and every run comes here
            codes = series.to_numpy().astype(np.int64)
            return codes - codes.min()
        if series.dtype.name == "category":
            return series.cat.codes.to_numpy().astype(np.int64)
        return pd.factorize(series, sort=True)[0]

    def column_to_parallel_groupby_(self, group_column: str, as_group_name=None):
        # todo refactor: group_column change to ClassifierFactor type
        if isinstance(group_column, torch.Tensor):
            return
        if as_group_name is None:
            as_group_name = group_column
        if as_group_name in self._groups:
            return

        cols = group_column.split(",")

        if len(self._dataframe.index.levels[1]) == 1 and (
            cols[0] == "date" or cols[0] == self._loader.time_category
        ):
            col = self._loader.time_category
            series = self._dataframe[col]
            self._groups[as_group_name] = DummyParallelGroupBy(series.shape, self._device)
            return

        keys = None
        for col in cols:
            if col:
                if col == "date":
                    col = self._loader.time_category
                codes = self._column_to_group_codes(col)
                if keys is None:
                    keys = codes
                else:
                    keys = keys * (codes.max() + 1) + codes
                    # there can't be more groups than rows, so this keeps the keys in int32
                    if keys.max() >= len(keys):
                        keys = pd.factorize(keys, sort=True)[0]
        keys = torch.tensor(keys, device=self._device, dtype=torch.int32)
        self._groups[as_group_name] = ParallelGroupBy(keys)

    def revert_(self, data: torch.Tensor, group: str, factor_name: str) -> torch.Tensor:
        if isinstance(group, torch.Tensor):
            g = ParallelGroupBy(group)
            return g.revert(data, factor_name)
        return self._groups[group].revert(data, factor_name)

    def revert_to_series_(self, data: torch.Tensor, group: str, factor_name: str) -> pd.Series:
        array = self.revert_(data, group, factor_name).cpu()
        return pd.Series(array.numpy(), index=self._dataframe.index)

    def group_by_(self, data: torch.Tensor | pd.Series, group: str) -> torch.Tensor:
        if isinstance(data, torch.Tensor):
            if isinstance(group, torch.Tensor):
                g = ParallelGroupBy(group)
                return g.split(data)
            else:
                return self._groups[group].split(data)
        elif isinstance(data, pd.Series):
            data = torch.tensor(data.values, device=self._device)
            return self._groups[group].split(data)
        elif isinstance(data, np.ndarray):
            data = torch.tensor(data, device=self._device)
            return self._groups[group].split(data)
        else:
            raise ValueError("Invalid data type, should be tensor or series.")

    def regroup_(self, data: torch.Tensor, group: str, to_group: str, name: str) -> torch.Tensor:
        """From the layout of one group to the one of another."""
        return self.group_by_(self.revert_(data, group, name), to_group)

    def finish_stream_(self) -> None:
        """
        Waits for the current stream. The streams of the factors only wait for each other, so this
        has to follow anything else that they read.
        """
        if self._enable_stream and self._device.type == "cuda":
            torch.cuda.current_stream().synchronize()

    def mask_(self, factor: BaseFactor, stream: torch.cuda.Stream | None) -> ComputedMask:
        """The result of a mask. The one of the filter is there before any factor is computed."""
        if factor is not self._filter:
            return ComputedMask(self, factor.compute_(stream), factor.groupby)
        if self._kept_filter is None:
            raise ValueError(
                "The filter needs itself: possible circular reference! "
                'Do not set_mask="universe" in global filter.'
            )
        return self._kept_filter

    def get_group_padding_mask(self, group: str) -> torch.Tensor:
        if isinstance(group, torch.Tensor):
            g = ParallelGroupBy(group)
            return g.padding_mask
        return self._groups[group].padding_mask

    def incomplete_rows_(self, group: str, *factors: BaseFactor | None) -> torch.Tensor | None:
        """
        A date needs all its assets to be read across. An asset with gaps gets older bars of its
        own from the loader, no other asset has rows on those dates. These `factors` also need
        their look-back: on the first complete dates only that asset has a value.
        :return: bool tensor in the shape of `group`, True on those rows. None if there are none.
        """
        if self._first_complete_date == 0 or not isinstance(group, str):
            return None
        columns = group.split(",")
        if "date" not in columns and self._loader.time_category not in columns:
            return None

        look_back = 0
        # cut by max_backwards, the look-back is short for all assets
        if not self._history_cut:
            with self._masks_know_the_filter():
                look_back = max(f.get_total_backwards_() for f in factors if f is not None)
        key = (group, look_back)
        if key not in self._incomplete_rows:
            dates = self._dataframe.index.codes[0]
            rows = torch.zeros(len(dates), dtype=torch.bool, device=self._device)
            rows[: dates.searchsorted(self._first_complete_date + look_back)] = True
            self._incomplete_rows[key] = self._groups[group].split(rows)
            self.finish_stream_()
        return self._incomplete_rows[key]

    # private:

    def _prepare_tensor(self, start, end, backwards, delayed=False):
        # Check cache, just in case, if use some ML techniques, engine may be called repeatedly
        # with same date range.
        self._history_cut = backwards > self.max_backwards
        if self._history_cut:
            warnings.warn(
                f"engine.max_backwards is {self.max_backwards}, but {backwards} bars of historical "
                "data are required, so the first bars of the results will use partial windows.",
                RuntimeWarning,
            )
        backwards = min(backwards, self.max_backwards)
        # An `end` of None is the last bar of the data, that isn't the same range after a new bar.
        if end is not None and start == self._last_loaded[0] and end == self._last_loaded[1]:
            if backwards <= self._last_loaded[2]:
                return False
            else:
                print(
                    "Due to Factor Rolling window increase, extend the length of historical data "
                    "in GPU memory, "
                    f"{self._last_loaded[2]} -> {backwards}"
                )
        # the groups are gone, so if this fails on the way, the cached range has to go with them
        self._groups = dict()
        self._last_loaded = [None, None, None]
        self._kept_filter = None

        # Get data
        df = self._loader.load(start, end, backwards).copy()
        # If possible, pre-screen
        if isinstance(self._filter, StaticAssets):
            # not `.loc[]`, it raises KeyError if any asset is not found since pandas 2.0
            df = df[df.index.get_level_values(1).isin(list(self._filter.assets))]
            if df.shape[0] == 0:
                raise ValueError(
                    f"The assets {self._filter.assets} specified by StaticAssets filter, "
                    "was not found in DataLoader."
                )
        # check history data is insufficient
        dates_of_data = df.index.levels[0]
        df.index = df.index.remove_unused_levels()
        history_win = df.index.levels[0].get_indexer([start], method="bfill")[0]
        # a delayed run drops its first bar, which needs only `backwards - 1` of them
        required = backwards - 1 if delayed else backwards
        if history_win < required:
            warnings.warn(
                "Historical data seems insufficient. "
                f"{required} rows of historical data are required, "
                f"but only {history_win} rows are obtained. "
                "It is also possible that `calender_asset` of the loader is not set, "
                "some out of trading hours data will cause indexing problems.",
                RuntimeWarning,
            )
        # post processing data
        # on the last `backwards` dates all assets have their rows, see `incomplete_rows_`
        self._first_complete_date = max(history_win - backwards, 0)
        static = isinstance(self._filter, StaticAssets)
        if static and len(df.index.levels[1]) < len(self._filter.assets):
            # an asset was gone before those dates, nothing shows it had rows on the older ones
            start_loc = dates_of_data.get_indexer([start], method="bfill")[0]
            first_date = dates_of_data[max(start_loc - backwards, 0)]
            first_complete = df.index.levels[0].searchsorted(first_date)
            self._first_complete_date = max(self._first_complete_date, first_complete)
        self._incomplete_rows = {}
        self._added_rows = None
        if self._align_by_time:
            # every asset gets a row on every date, so a bar is a date, and the older bars the
            # loader gives to an asset with gaps would only add empty rows to all the others
            df = df.loc[df.index.levels[0][self._first_complete_date] :]
            self._first_complete_date = 0
            # since pandas 0.23, MultiIndex reindex is slow, so using a alternative way here,
            # but still very slow.
            # df = df.reindex(pd.MultiIndex.from_product(df.index.levels))
            df = df.unstack(level=1).stack()
            self._added_rows = df[self._loader.time_category].isna().to_numpy()
            df[self._loader.time_category] = (
                df[self._loader.time_category]
                .groupby(level=0)
                .transform(lambda x: x.fillna(x.value_counts().index[0]))
            )
        if self.timezone != "UTC":
            df = df.reset_index("asset").tz_convert(self.timezone).set_index(["asset"], append=True)

        self._dataframe = df
        self._dataframe_index = [df.index.get_level_values(i) for i in range(len(df.index.levels))]

        # asset group
        cat = self._dataframe_index[1].codes
        # cat.copy() for suppress torch readonly numpy array warning
        keys = torch.tensor(cat.copy(), device=self._device, dtype=torch.int32)
        self._groups["asset"] = ParallelGroupBy(keys)

        # time group prepare
        self.column_to_parallel_groupby_(self._loader.time_category, "date")
        # change engine cache id
        # print('_cache length changed', max_backwards, self._last_loaded[2])
        self._cache_hash = uuid.uuid4()

        # if not self.align_by_time and not self.loader_.is_align_by_time:
        #     warnings.warn("Date Misalignment!!! Either the dataloader is marked as align_by_time"
        #                   ", or turned on the engine's align_by_time.",
        #                   RuntimeWarning)

        self._column_cache = {}
        if isinstance(self._filter, StaticAssets):
            # if pre-screened, don't cache data, only cache full data.
            self._last_loaded = [None, None, None]
        else:
            self._last_loaded = [start, end, backwards]
        return True

    def _run_stream(self) -> torch.cuda.Stream | None:
        if self._device.type == "cuda" and self._enable_stream:
            return torch.cuda.current_stream()
        return None

    def _compute_and_revert(self, f: BaseFactor, name) -> torch.Tensor:
        """The values of the rows, only of the ones that the filter keeps."""
        data = f.compute_(self._run_stream())
        cells = None if self._kept_filter is None else self._kept_filter.cells(f.groupby)
        return self._groups[f.groupby].revert(data, name, cells)

    def _compute_filter(self, shifted: BaseFactor, key: tuple) -> KeptFilter:
        """`shifted` is the filter, or its delay. Masks use the filter itself, they are delayed
        with their factor."""
        mask = self._filter.compute_(self._run_stream())
        rows = self._groups[self._filter.groupby].revert(mask, "filter")
        if shifted is not self._filter:
            rows = shifted.compute_(self._run_stream())
            rows = self._groups[shifted.groupby].revert(rows, "filter")
        selected = rows.nonzero()[:, 0]
        return KeptFilter(self, mask, self._filter.groupby, selected, key)

    # public:

    def __init__(self, loader: DataLoader) -> None:
        self._loader = loader
        self._dataframe = None
        self._dataframe_index = None
        self._groups = dict()
        self._last_loaded = [None, None, None]
        self._column_cache = {}
        self._factors = {}
        self._filter = None
        self._device = torch.device("cpu")
        self._enable_stream = False
        self._align_by_time = False
        self._timezone = "UTC"
        self._cache_hash = uuid.uuid4()
        self._first_complete_date = 0
        self._incomplete_rows = {}
        self._added_rows = None
        self._kept_filter = None
        self._history_cut = False
        self.max_backwards = np.inf

    @property
    def device(self):
        return self._device

    @property
    def dataframe_index(self):
        return self._dataframe_index

    def create_tensor(self, group: str, dtype, values, nan_values) -> torch.Tensor:
        return self._groups[group].create(dtype, values, nan_values)

    @property
    def align_by_time(self):
        return self._align_by_time

    @align_by_time.setter
    def align_by_time(self, enable: bool):
        """
        If `enable` is `True`, df index will be the product of 'date' and 'asset'.
        This method is slow, recommended to do it in your DataLoader in advance.
        """
        if enable != self._align_by_time:
            # cached data was prepared with the old setting
            self.empty_cache()
        self._align_by_time = enable

    @property
    def timezone(self):
        return self._timezone

    @timezone.setter
    def timezone(self, tz: str):
        """Timezone of the datetime index, affects DatetimeDataFactor like WEEKDAY"""
        if tz != self._timezone:
            # cached data was prepared with the old timezone
            self.empty_cache()
        self._timezone = tz

    def add(
        self, factor: Iterable[BaseFactor] | BaseFactor, name: Iterable[str] | str, replace=False
    ) -> None:
        """
        Add factor or filter to engine, as a column.
        """
        assert factor is not None
        if isinstance(factor, Iterable):
            for i, fct in enumerate(factor):
                self.add(fct, name[i], replace)
        else:
            if name in self._factors and not replace:
                raise KeyError(
                    f"A factor with the name {name} already exists."
                    "please specify a new name by engine.add(factor, new_name)"
                )
            self._factors[name] = factor

    def set_filter(self, factor: FilterFactor | None) -> None:
        static_assets = isinstance(self._filter, StaticAssets) or isinstance(factor, StaticAssets)
        if static_assets and self._dataframe is not None:
            print("Cache clean due to the StaticAssets filter changed.")
            self.empty_cache()
        self._filter = factor
        self._kept_filter = None

    def get_filter(self):
        return self._filter

    def get_factor(self, name):
        return self._factors[name]

    @property
    def factors(self):
        return self._factors.copy()

    def clear(self):
        self.remove_all_factors()
        self.set_filter(None)

    def empty_cache(self):
        self._last_loaded = [None, None, None]
        self._column_cache = {}
        self._groups = dict()
        self._dataframe = None
        self._dataframe_index = None
        self._cache_hash = uuid.uuid4()
        self._first_complete_date = 0
        self._incomplete_rows = {}
        self._added_rows = None
        self._kept_filter = None

    def remove_all_factors(self) -> None:
        self._factors = {}

    def to_cuda(self, enable_stream=False, gpu_id=0) -> None:
        """
        Set enable_stream to True allows pipeline branches to calculation simultaneously.
        However, this will lead to more VRAM usage and may affect performance.
        """
        self._device = torch.device(f"cuda:{gpu_id}")
        self._enable_stream = enable_stream
        self.empty_cache()

    def to_cpu(self) -> None:
        self._device = torch.device("cpu")
        self.empty_cache()

    @staticmethod
    def _to_utc(time):
        # to_datetime makes None a NaT, and None means the last bar of the data to the loader
        return None if time is None else pd.to_datetime(time, utc=True)

    def test_lookahead_bias(self, start, end):
        """Check all factors, if there are look-ahead bias"""
        if self._loader.ohlcv is None:
            raise ValueError(
                "test_lookahead_bias randomizes the OHLCV columns, but the loader has no ohlcv."
            )
        start, end = self._to_utc(start), self._to_utc(end)
        # get results
        df_expected = self.run(start, end)
        # modify future data
        dt_index = self._dataframe[start:].index.get_level_values(0).unique()
        mid = int(len(dt_index) / 2)
        mid_left = dt_index[mid - 1]
        mid_right = dt_index[mid]
        length = self._dataframe.loc[mid_right:].shape[0]
        try:
            for col in self._loader.ohlcv:
                dtype = self._dataframe[col].dtype
                random = np.random.randn(length)
                if pd.api.types.is_integer_dtype(dtype):
                    # or it casts to 0 and 1
                    random = np.abs(random) * 1000
                self._dataframe.loc[mid_right:, col] = random.astype(dtype)
            self._column_cache = {}
            self._kept_filter = None
            # hack to disable reload _dataframe, `end` can't be None for that
            end = dt_index[-1]
            self._last_loaded = [start, end, np.inf]
            # check if results are consistent
            df = self.run(start, end)
        finally:
            # the data in memory is random now, whatever happened
            self.empty_cache()

        try:
            pd.testing.assert_frame_equal(df_expected[:mid_left], df[:mid_left])
        except AssertionError:
            raise RuntimeError("A look-ahead bias was detected, please check your factors code")
        return "No assertion raised."

    @contextmanager
    def _masks_know_the_filter(self):
        """
        mask='universe' reaches the filter through the engine, which `pre_compute_` binds. Lets
        `should_delay` and `get_total_backwards_` of the factors use it before that. The values
        are read here, a filter can't use itself as a mask, `compute_` refuses that.
        """
        if self._filter is not None:
            CustomFactor._universe_delay = self._filter.should_delay()
            CustomFactor._universe_backwards = self._filter.get_total_backwards_()
        try:
            yield
        finally:
            CustomFactor._universe_delay = False
            CustomFactor._universe_backwards = 0

    def _run(self, start, end, delay_factor):
        """
        :return: the values of each factor, the numbers of their rows if there is a filter, as a
            `KeptFilter`, and if anything is delayed.
        """
        if len(self._factors) == 0:
            raise ValueError("Please add at least one factor to engine, then run again.")

        CustomFactor._run_number += 1
        if delay_factor == "all":
            delays = self._factors
        else:
            with self._masks_know_the_filter():
                delays = {col for col, fct in self._factors.items() if fct.should_delay()}
        if delay_factor is False and len(delays) > 0:
            warnings.warn(
                "Warning!! delay_factor is set to False, "
                f"but {delays!s} factors uses data that is only available "
                "after the market is closed.",
                RuntimeWarning,
            )
            delays = {}

        # make columns to data factors.
        if self._loader.ohlcv is not None:
            OHLCV.open.inputs = (self._loader.ohlcv[0], self._loader.adjustment_multipliers[0])
            OHLCV.high.inputs = (self._loader.ohlcv[1], self._loader.adjustment_multipliers[0])
            OHLCV.low.inputs = (self._loader.ohlcv[2], self._loader.adjustment_multipliers[0])
            OHLCV.close.inputs = (self._loader.ohlcv[3], self._loader.adjustment_multipliers[0])
            OHLCV.volume.inputs = (self._loader.ohlcv[4], self._loader.adjustment_multipliers[1])

        # shift factors if necessary
        filter_ = self._filter
        if filter_ and delay_factor and (filter_.should_delay() or delay_factor == "all"):
            filter_ = filter_.shift(1)
        factors = {col: col in delays and fct.delay_() or fct for col, fct in self._factors.items()}
        delayed = len(delays) > 0 or filter_ is not self._filter

        # calculate how much historical data is needed
        with self._masks_know_the_filter():
            max_backwards = max([f.get_total_backwards_() for f in factors.values()])
            if filter_:
                max_backwards = max(max_backwards, filter_.get_total_backwards_())

        # copy data to tensor, if any data copied, return True
        force_cleanup = self._prepare_tensor(start, end, max_backwards, delayed)

        # The filter only has to be computed if anything it depends on is not as in the last run.
        # Besides the rows and its graph, that is its delay, and what `incomplete_rows_` reads.
        key = (self._cache_hash, self._history_cut, filter_ is not self._filter, Global.float_type)
        kept = self._kept_filter
        if kept is not None and (not filter_ or not kept.is_result_of(self._filter, key)):
            self._kept_filter = None
        to_compute = [filter_] if filter_ and self._kept_filter is None else []

        # clean up before start, and if _prepare_tensor returns new data,
        # then force clean up any caches in sub factors
        # For heavily nested factors, iterate factor tree will very slow, so here we try not to
        # clean up new factors.
        for f in (*to_compute, *factors.values()):
            f.clean_up_(force_cleanup)

        try:
            # some pre-work
            for f in (*to_compute, *factors.values()):
                # print(_)
                f.pre_compute_(self, start, end)
            if to_compute and filter_ is not self._filter:
                # it's read by its delay, and for the masks
                self._filter.pre_compute_(self, start, end)
            self.finish_stream_()

            if to_compute:
                self._kept_filter = self._compute_filter(filter_, key)
            results = {col: self._compute_and_revert(fct, col) for col, fct in factors.items()}
        except BaseException:
            # Reset reference counts and cached data, otherwise the factors (some of them are
            # shared, like OHLCV) will use the stale data next time.
            self._kept_filter = None
            for f in (*to_compute, *factors.values()):
                f.clean_up_(force=True)
            raise

        # do clean up again
        for f in (*to_compute, *factors.values()):
            f.clean_up_()
        if to_compute:
            self._kept_filter.remember(self._filter)

        return results, self._kept_filter, delayed

    @staticmethod
    def _first_bar_of_delayed_run(dates: pd.DatetimeIndex, start: pd.Timestamp) -> pd.Timestamp:
        """A delayed run drops the first bar from `start` on. It needs one more after that."""
        first = dates.get_indexer([start], method="bfill")[0]
        if first == -1 or first + 1 >= len(dates):
            raise NoBarError("There is no data between start and end.")
        return dates[first + 1]

    def run(
        self, start: str | pd.Timestamp, end: str | pd.Timestamp | None, delay_factor=True
    ) -> pd.DataFrame:
        """
        Compute factors and filters, return a df contains all.
        If `end` is None, up to the last bar of the data.
        """
        start, end = self._to_utc(start), self._to_utc(end)

        results, kept, delayed = self._run(start, end, delay_factor)
        # do cpu work and synchronize will automatically done by torch
        index = self._dataframe.index.copy()
        ret = pd.DataFrame(index=index if kept is None else index[kept.selected_on_cpu])
        # pandas will rise DataFrame is highly fragmented on this, no sense.
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
            ret = ret.assign(**{col: t.cpu().numpy() for col, t in results.items()})

        # if any factors delayed, return df also should be delayed
        if delayed:
            start = self._first_bar_of_delayed_run(ret.index.levels[0], start)
        ret = ret.sort_index()
        return ret.loc[start:]

    def run_raw(
        self,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp | None,
        delay_factor=True,
        return_index=False,
    ) -> dict[str, torch.Tensor] | tuple:
        """
        Compute factors and filters, return a dict contains factor_name = torch.Tensor
        If `end` is None, up to the last bar of the data.
        """
        start, end = self._to_utc(start), self._to_utc(end)

        results, kept, delayed = self._run(start, end, delay_factor)

        if delayed:  # if any factors delayed, return df also should be delayed
            start = self._first_bar_of_delayed_run(self._dataframe.index.levels[0], start)

        index = self._dataframe_index[0]
        first = index.searchsorted(start)

        if first >= len(index):
            raise NoBarError("There is no data between start and end.")
        if kept is not None:
            # the results only have the selected rows
            first = kept.selected_on_cpu.searchsorted(first)
        results = {k: v[first:] for k, v in results.items()}

        if return_index:
            index = index if kept is None else index[kept.selected_on_cpu]
            return results, index[first:]
        else:
            return results

    def get_factors_raw_value(self):
        stream = None
        if self._device.type == "cuda":
            stream = torch.cuda.current_stream()
        return {c: f.compute_(stream) for c, f in self._factors.items()}

    def get_price_matrix(
        self,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        prices: ColumnDataFactor = OHLCV.close,
    ) -> pd.DataFrame:
        """
        Get the price data for Factor Return Analysis.
        :param start: same as run
        :param end: should be longer than the `end` time of `run`, for forward returns calculations.
        :param prices: prices data factor. If you traded at the opening, you should set it
                       to OHLCV.open.
        """
        factors_backup, filter_backup = self._factors, self._filter
        self._factors = {"price": AdjustedColumnDataFactor(prices)}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # get tickers first
                if self._filter is not None:
                    assets_ret = self.run(start, end, delay_factor=False)
                    assets = assets_ret.index.get_level_values(1).unique()
                    self._filter = StaticAssets(assets)
                ret = self.run(start, end, delay_factor=False)
        finally:
            self._factors = factors_backup
            self._filter = filter_backup

        ret = ret["price"].unstack(level=[1])
        return ret

    def plot_chart(
        self, start, end, trace_types=None, styles=None, delay_factor=True, inline=True, ohlcv=None
    ):
        """
        Plotting common stock price chart for researching.
        :param start: same as engine.run()
        :param end: same as engine.run()
        :param delay_factor: same as engine.run()
        :param trace_types: dict(factor_name=plotly_trace_type), default is 'Scatter'
        :param styles: dict(factor_name=plotly_trace_styles)
        :param inline: display plot immediately
        :param ohlcv: open high low close volume column names, open high low can be None.

        Usage::

            engine = factors.FactorEngine(loader)
            engine.timezone = 'America/New_York'
            engine.set_filter(factors.StaticAssets({'NVDA', 'MSFT'}))
            engine.add(factors.MA(20), 'MA20')
            engine.add(factors.RSI(), 'RSI')
            engine.to_cuda()
            engine.plot_chart('2017', '2018', styles={
                'MA20': {
                          'line': {'dash': 'dash'}
                       },
                'RSI': {
                          'yaxis': 'y3',
                          'line': {'width': 1}
                       }
            })

        """
        assert ohlcv is not None or self.loader_.ohlcv is not None, (
            "parameter ohlcv cannot be None."
        )
        df = self.run(start, end, delay_factor)
        figs = plot_chart(
            self._dataframe,
            ohlcv or self.loader_.ohlcv,
            df,
            trace_types=trace_types,
            styles=styles,
            inline=inline,
        )
        return figs, df

    def full_run(
        self,
        start,
        end,
        trade_at="close",
        periods=(1, 4, 9),
        quantiles=5,
        filter_zscore=20,
        demean=True,
        preview=True,
        to_weight=True,
        xs_quantile=True,
        demean_weight=True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Return this:
        |    	                    |    	|  Returns  |      factor_name          	|
        |date	                    |asset	|10D	    |factor	    |factor_quantile	|
        |---------------------------|-------|-----------|-----------|-------------------|
        |2014-01-08 00:00:00+00:00	|ARNC	|0.070159	|0.215274	|5                  |
        |                           |BA	    |-0.038556	|-1.638784	|1                  |
        For alphalens analysis, you can use this:
        factor_data = full_run_return[['factor_name', 'Returns']].droplevel(0, axis=1)
        al.tears.create_returns_tear_sheet(factor_data)
        :param str, pd.Timestamp start: Factor analysis start time
        :param str, pd.Timestamp end: Factor analysis end time
        :param trade_at: Which price for forward returns. 'open', or 'close.
                         All columns of a row are about one decision. If the factors and the filter
                         are delayed, a row enters at that price of its own bar. If none of them is,
                         a row has read the open of its bar, so 'close' enters at the close of that
                         bar, and 'open' at the open of the next bar. If only some of them are, all
                         are delayed, the filter too.
                         If is a factor, its values are the prices, and all factors are delayed.
                         A return across a split needs a scale: `(high + low) / 2` has one,
                         a custom factor that returns a price has to set `_own_bar_scale`.
                         If is 'current_close', same as run engine with delay_factor=False,
                         Be sure that no any high,low,close data is used in factor, otherwise will
                         cause lookahead bias.
        :param periods: Forward return periods
        :param quantiles: Number of quantile
        :param xs_quantile: Calculate quantile based on cross-section
        :param filter_zscore: Drop extreme factor return, for stability of the analysis.
        :param demean: demean quantile returns
        :param preview: Display a preview chart of the result
        :param to_weight: Normalize the factor value to a weight on the cross-section
        :param demean_weight: If to_weight is True, will the factor weight be converted into a
                              hedged weight: sum(weight) = 0
        """
        factors = self._factors.copy()
        universe = self.get_filter()

        column_names = {}
        try:
            # add quantile factor of all factors
            for c, f in factors.items():
                column_names[c] = (c, "factor")
                quantile_fct = f.quantile(quantiles, mask=universe)
                if not xs_quantile:
                    quantile_fct.groupby = "asset"
                self.add(quantile_fct, c + "_q_")
                column_names[c + "_q_"] = (c, "factor_quantile")

                if to_weight:
                    self.add(f.to_weight(mask=universe, demean=demean_weight), c + "_w_")
                else:
                    self.add(f, c + "_w_")
                column_names[c + "_w_"] = (c, "factor_weight")

            # add the rolling returns of each period, use AdjustedColumnDataFactor for best
            # performance
            # A `shift` of -1 puts on row t the return of entering on t + 1, or on t if that row is
            # delayed, and 0 the return of entering on t. The delay of the return columns is set
            # here, or a universe would decide it by its mask.
            shift = -1
            delay_factor = True
            delay_returns = True
            # entering a bar later needs a bar more at the end
            extra_tail = 0
            inputs = (AdjustedColumnDataFactor(OHLCV.close),)
            if isinstance(trade_at, BaseFactor):
                inputs = (trade_at,)
                delay_factor = "all"
            elif trade_at == "current_close":
                shift = 0
                delay_factor = False
                delay_returns = None
            else:
                if trade_at == "open":
                    inputs = (AdjustedColumnDataFactor(OHLCV.open),)
                # All columns of a row have to be about one decision, so they all are delayed or
                # none is. That includes the filter, which picks the rows the masks have to match.
                with self._masks_know_the_filter():
                    delays = [f.should_delay() for f in self._factors.values()]
                # A fixed set of assets is the same on every bar, it has nothing to delay.
                if universe is not None and not isinstance(universe, StaticAssets):
                    delays.append(universe.should_delay())
                delay_returns = any(delays)
                if delay_returns and not all(delays):
                    delay_factor = "all"
                elif not delay_returns:
                    # A row knows the open of its bar. The close of that bar is still to come, but
                    # that open has gone, so 'open' has to enter on the next bar.
                    if trade_at == "open":
                        extra_tail = 1
                    else:
                        shift = 0

            from .basic import Returns

            for n in periods:
                # Different: returns here diff by bar, which alphalens diff by time
                ret = Returns(win=n + 1, inputs=inputs).shift(-n + shift)
                mask = universe
                returns = ret
                if filter_zscore is not None:
                    # Different: The zscore here contains all backward data which alphalens not
                    # counted.
                    zscore_factor = ret.zscore(groupby="asset", mask=universe)
                    zscore_filter = zscore_factor.abs() <= filter_zscore
                    if mask is not None:
                        mask = mask & zscore_filter
                    else:
                        mask = zscore_filter
                    returns = ret.filter(mask)
                returns.set_delay(delay_returns)
                self.add(returns, str(n) + "_r_")
                if demean:
                    demeaned = ret.demean(mask=mask)
                    demeaned.set_delay(delay_returns)
                    self.add(demeaned, str(n) + "_d_")

            # run and get df
            factor_data = self.run(start, end, delay_factor)
        finally:
            self._factors = factors
        factor_data.index = factor_data.index.remove_unused_levels()
        # factor_data = factor_data.sort_index()  # 140 ms
        # Count on the loaded dates, a filter can leave out any of them. A value in the column
        # can't tell it either, on their last rows the short assets read padding.
        dates = self._dataframe.index.levels[0]
        tail = max(periods) + extra_tail
        no_data = "No enough data for forward returns, please expand the end date"
        assert len(dates) > tail, no_data
        factor_data = factor_data.loc[: dates[-tail - 1]].copy()
        assert len(factor_data) > 0, no_data

        # infer freq
        delta = min(dates[1:] - dates[:-1])
        unit = delta.resolution_string
        freq = int(delta / pd.Timedelta(1, unit))
        # change columns name
        period_cols = {n: str(n * freq) + unit for n in periods}
        for n, period_col in period_cols.items():
            column_names[str(n) + "_r_"] = ("Returns", period_col)
            if demean:
                column_names[str(n) + "_d_"] = ("Demeaned", period_col)
        new_cols = pd.MultiIndex.from_tuples([column_names[c] for c in factor_data.columns])
        factor_data.columns = new_cols
        factor_data = factor_data.sort_index(axis=1)

        # mean return, return std err
        mean_returns = []
        for fact_name in factors:
            mean_return = pd.DataFrame(columns=pd.MultiIndex.from_arrays([[], []]))
            group = [(fact_name, "factor_quantile"), "date"]
            if demean:
                returns_col = "Demeaned"
            else:
                returns_col = "Returns"
            grouped_mean = factor_data[[returns_col, fact_name]].groupby(group).agg("mean")
            for period_col in period_cols.values():
                demean_col = (returns_col, period_col)
                mean_col = (fact_name, period_col)
                mean_return[mean_col] = grouped_mean[demean_col]
            if mean_return.empty:
                continue
            mean_return.index = mean_return.index.set_names("quantile", level=0)
            mean_return = mean_return.groupby(level=0).agg(["mean", "sem"])
            mean_return = mean_return.sort_index(axis=1)
            mean_returns.append(mean_return)
        mean_returns = pd.concat(mean_returns, axis=1)

        # plot
        if preview:
            fig = plot_quantile_and_cumulative_returns(factor_data, mean_returns, dates)
            fig.show()

        return factor_data, mean_returns
