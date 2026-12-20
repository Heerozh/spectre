# AGENTS.md

spectre is a open-source GPU-accelerated quantitative trading library built on PyTorch: a factor engine plus an
event-driven backtester. `README.md` is the API reference, and covers writing your own `DataLoader`
and factors.

## Tests

- Run `uv run pytest -n 6`, see `tests/README.md`. `uv run` creates and syncs `.venv` on its own.
- Run one test with `uv run pytest tests/factors/test_engine.py::test_run_raw`, or select by name
  with `uv run pytest tests/factors -k "zscore or rank"`.
- The default environment has the CUDA build of torch, from the `cuda` dependency group. CI has no
  GPU, so it uses the CPU build:

  ```bash
  uv run --locked --no-group cuda --group cpu pytest -n auto
  ```

  A CPU run skips every `cuda` test, so passing says nothing about GPU code paths. The next plain
  `uv run` swaps the CUDA build back into `.venv`. `--group cpu` alone is an error, because it
  conflicts with the default group.
- With the CUDA build on Windows, keep the worker count around `-n 6`. Each process commits a lot
  of memory for the CUDA DLLs. `-n auto` on a many-core machine aborts with `WinError 1455` (page
  file too small). A lower count can hang instead, because the `Pool` in
  `test_cpu_parallel_factor` loads the DLLs again in every child process.

## Lint and packaging

- Run `uv run ruff check` and `uv run ruff format` before committing. Lines are limited to 100
  columns, and wide characters such as Chinese count as two. Mark a table of numbers `# fmt: skip`
  if the formatter splits it into one number per line.
- Don't select all of `SIM`. `SIM300` autofixes `2 == f` into `f == 2`, but `test_ops.py` tests
  those reflected operators on purpose, and it still passes after the fix, so nothing flags it.
- Python 3.14 evaluates annotations on demand, so a bad one only fails when something like
  `inspect.signature()` asks for it. `tests/test_signatures.py` checks them. Keep a name quoted if
  it only exists under `TYPE_CHECKING`, with `# noqa: UP037`, because ruff removes the quotes as a
  safe fix. Inside `BaseFactor` write `builtins.float`, because `float` is a method there.
- `pyproject.toml` holds the metadata, dependencies and tool config, and `uv.lock` is committed.
  Change dependencies with `uv add` and `uv remove`. `uv build` needs no package list, it takes all
  of `spectre/`. `.python-version` pins development to 3.14.
- Only the latest versions are supported. The minimum versions in `pyproject.toml` are the versions
  that were tested at the last upgrade, so there is no code for older pandas, torch or Python.
- `tool.uv.sources` chooses the torch build with the `cuda` and `cpu` groups. uv is the only tool
  that reads it, and the groups are not in the built package, so a plain install gets torch from
  PyPI, which is CPU-only on Windows. After changing it, run `rm uv.lock && uv lock`: an existing
  lock can hide a config that fails from scratch. To move to a new CUDA version, change `cu134` in
  `pyproject.toml`.
- Under pandas 3 Copy-on-Write, chained assignment silently does nothing, and `.to_numpy()` can
  return a read-only array that torch rejects.

## CI and releases

- `.github/workflows/ci.yml` runs ruff and the tests on every PR and on `master`, on Linux with the
  CPU build only, so GPU code paths still need a local `uv run pytest -n 6`.
- The workflows pin every action to a commit, with the version in a comment. `setup-uv` has no
  moving major tag, and `release-drafter` runs with write access to the repo.
- `.github/workflows/release-drafter.yml` rewrites the draft release on every push to `master`.
  The notes and the next version come from the titles of the PRs merged since the last published
  release, not from commit messages, so PR titles have to follow Conventional Commits. `type!:`
  bumps the major version, `feat:` the minor version, and anything else the patch version. Only the
  `!` marks a breaking change, a `BREAKING CHANGE:` footer is not read. Any other title is listed
  under "Other changes", and `.github/release-drafter.yml` has the rest of the mapping.
- A PR that changes the drafter config gets a dry run, and its log shows the notes it would write.
- Publishing the draft is the whole release. `hatch-vcs` takes the package version from the git
  tag, so `pyproject.toml` has no version to update, and `uv version` fails with an error. Commits
  after a tag get a version like `1.0.1.dev3+g42e441ef5`.
- A clone with no tags, such as the shallow one in CI, gets `0.1.dev1+g...`. The tests don't care,
  but a package built there would have the wrong version.
- GitHub's source archives have no `.git`, so `.git_archival.txt` and `.gitattributes` put the
  tag in them. Without those two files, installing an archive fails.

## Architecture

- `spectre.parallel`: torch kernels with no knowledge of factors (`ParallelGroupBy`, `Rolling`,
  NaN-aware aggregations).
- `spectre.data`: loaders that return a long DataFrame indexed by `['date', 'asset']`.
- `spectre.factors`: the factor graph and `FactorEngine`. `CustomFactor` is the base for computed
  factors, with `CrossSectionFactor` and `FilterFactor` as its main variants. `ColumnDataFactor` and
  the other data factors sit directly on `BaseFactor`.
- `spectre.trading`: event loop, `CustomAlgorithm`, blotters and portfolio, on top of
  `FactorEngine`. The docstring in `spectre/trading/__init__.py` diagrams backtest and live flows.
- `spectre.plotting`: imported by `factors` and `trading` at module level. It imports them back
  lazily inside functions, so keep those imports local to avoid a cycle.

### How `FactorEngine.run` executes

1. `_run` replaces every factor where `should_delay()` is true with its `delay_()`, and shifts the
   filter too, then takes the largest `get_total_backwards_()` in the graph to decide how much
   history to load before `start`. Every look-back counts, also the shift of the delay, so a delayed
   run loads one more bar.
   `mask='universe'` needs the filter before `pre_compute_` binds the engine, so
   `_masks_know_the_filter` leaves its delay and look-back on `CustomFactor` while `_run` decides.
2. `_prepare_tensor` loads that range and builds the `asset` and `date` `ParallelGroupBy` objects.
   It skips the reload if the same range is already loaded with enough history. `load` counts
   `backwards` in each asset's own bars, so an asset with gaps reaches back further than the dates.
3. `pre_compute_` walks the graph, binding the engine, counting references and moving data columns
   to tensors. The engine keeps a column on the device in the order of the group that reads it.
4. The filter is computed before all factors, because `mask='universe'` and the output need it. The
   engine keeps the result for the next run, see `KeptFilter` in `factors/mask.py`.
5. `CustomFactor.compute_` evaluates the graph recursively, keeping each result until its last
   consumer has read it (`_ref_count`). `_format_input` regroups each input to this factor's
   `groupby`, NaN-fills it by `mask`, and wraps it in `Rolling` if `win > 1`.
6. The results are read in row order, only the rows that the filter keeps, and trimmed to `start`,
   or to the bar after `start` if anything was delayed, the filter included.

### What `compute()` receives

The docstring of `CustomFactor.compute` has the full layouts. In short, `ParallelGroupBy` turns flat
rows into padded 2D tensors, using NaN or `False` for padding:

- `groupby = 'asset'` (the default) gives `[asset, bar]`.
- `groupby = 'date'` (`CrossSectionFactor`) gives `[date, asset]`. `groupby` can also be any
  DataFrame column of any type, or several joined by commas. The helpers add `date` to a column, so
  `zscore(groupby='sector')` is each sector on each date. A column set on `factor.groupby` by hand
  pools all loaded rows, including future ones, and so does `'asset'`. A row without a value in the
  column is in no group, its result is NaN.
- `win > 1` gives a `Rolling`, whose `.values` is `[asset, bar, win]`. Reading `.values` unfolds the
  windows, the named statistics don't need them. Inputs that are not factors are passed through
  unchanged.
- A `compute` marked with `on_valid_slots` gives up the full grid: if a mask leaves at most half of
  the slots of every group, it gets only those, packed to the left. Mark it if the result doesn't
  depend on the other slots, as for a rank or a mean. A subclass with its own `compute` isn't marked.
- All shapes include the history loaded before `start`, not only the requested range.
- A factor can return `[asset, bar, n]` for multiple outputs. Select one with `factor[i]` before
  adding it to the engine or rolling it.
- An input in the same group keeps the values of its padding slots, because `shift(-n)` needs them:
  they hold the returns up to the last close of a delisted asset. So `full_run` trims by counting
  dates, a value in a column can't tell a full return from a partial one. A factor that reads across
  the slots of a group sets `_reads_across_group`, as `CrossSectionFactor` does, to clear them.

### Things that are easy to get wrong

- **Factors overload `==`.** It returns an always-truthy `EqFactor` and leaves factors unhashable.
  `a == b` and `a in factor_list` are always true, and factors cannot go in sets or be dict keys.
  Compare with `is`.
- **Bars are not days.** `bar` is a position in each asset's own series, and `win` and `shift` count
  those positions. Columns of `[asset, bar]` line up across assets only with `align_by_time`, so do
  cross-sectional work through `groupby = 'date'`.
- **The older bars of an asset with gaps are not a cross-section.** Only that asset has rows on
  those dates. `FactorEngine.incomplete_rows_` gives the rows of a date group that aren't complete:
  the dates before the last `backwards`, plus the look-back of the input or mask. `_format_input`
  clears them when `_reads_across_group` is set, so a cross-section is NaN there. A window over a
  column keeps its older bars. A custom factor with `groupby = 'date'` must set `_reads_across_group`
  to get this.
- **Auto delay.** Factors depending on high, low, close or volume are delayed one bar, because that
  data is only known after the close. `OHLCV.open` is not. A mask counts as a dependency, also
  `mask='universe'`. `run` then drops the first bar. Control this with `delay_factor` (`True`,
  `False`, `'all'`) and `factor.set_delay()`. `full_run` calls `set_delay` on its return columns, so
  a universe can't move them. The delay is an `AdjustedShiftFactor`: a price moves to the scale of
  the row it lands on, so an ex-date reads it with its own open. `shift` stays raw.
- **Look-ahead is not prevented.** `compute()` receives every bar at once, including future ones.
  `engine.test_lookahead_bias` randomizes OHLCV in the second half of the range and checks that the
  first half is unchanged, but it cannot prove a factor clean: a one-bar leak on an auto-delayed
  factor cancels out against the delay and passes. The `run_factor` test helper calls it unless
  given `check_bias=False`.
- **Adjustments only happen inside `Rolling` and the delay, for a factor with a scale.** A price is
  in the scale of its own bar, and `adjustments` brings it to another bar. With `win = 1` prices are
  raw, and `Rolling.values` too, so go through `agg()` or the aggregation methods, except that
  `fill_na(ffill=True)` brings a filled price to the scale of its row. `pre_compute_` sets `_scale`
  from the inputs, so nothing walks the graph, it can be hundreds of levels deep. A column has a
  scale, and `shift` shifts it. A factor that sets `_own_bar_scale` takes the one of its first input,
  as a mean of prices does. A sum of prices in one scale is a price, and so is a price times or over
  a number. All the rest has no scale and stays raw, because no scale doesn't mean no unit: `close /
  (MA(20) + 1e-6)` must not inherit the scale of `close`. So a ratio of prices, `close * volume`,
  `close * open / high` and `close - close.shift(1)` have none. A custom factor has none until it
  sets `_own_bar_scale`, and until then a window over it mixes scales across an event without any
  error. `AdjustedColumnDataFactor` has none, it is in the scale of the last bar.
- **Missing data has one rule.** A window that isn't full is computed on its valid bars, and weights
  are renormalized. A group or window with no valid value is NaN, never `inf` or 0: the kernels do
  this, also when `ddof` leaves no degrees of freedom, except `nansum` and `nanprod`, because
  counting code relies on 0 and 1. `ts_sum`, `ts_prod` and `xs_sum` give NaN at the factor level.
  One sample has no variance with any `ddof`, a 0 would read as the lowest risk of the date.
  Paired calculations use the samples valid in both inputs, `nanaverage` for a weighted mean.
- **A statistic of equal values must be measured from one of them.** The mean of equal values rounds
  away from them, which leaves a tiny std and scores of ±1. `nanmean`, `nanaverage`, `nanvar` and
  `pearsonr` take the lowest value, so `close - EMA(20)` of a flat series is 0. The statistics of
  `Rolling` take any value of the window, see `_Deviations`, and it rescales through a ratio for the
  same reason, which is exactly 1 without an event.
- **Some results still depend on `start`.** `fill_na(ffill=True)` has an unbounded look-back, a
  group of `'asset'` pools the loaded rows, so it moves with the history other factors need, and a
  window over a cross-section on an asset with gaps averages as many bars as have complete dates.
  `one_hot()[i]` numbers the classes in the loaded rows, so `i` can depend on a class in the future.
  `full_run(xs_quantile=False)` pools the same way as `groupby='asset'`.
- **The calendar flags are a property of the date.** `IS_MONTH_END` and the others read the dates of
  the frame in `engine.timezone`, not the bars of an asset, and all bars of a date get the flag. The
  first and last date of the frame go by business days, so a holiday there isn't seen.
- **Market factors are one number per date.** `MarketFactor`, the base of `MarketReturn`,
  `MarketDispersion`, `AdvanceDeclineRatio` and `MarketVolatility`, shifts by dates through
  `MarketShift`, so the engine's delay does too, and `win` of `MarketVolatility` counts dates. A
  factor built on one, such as `MarketReturn() * 1`, gets the normal delay by the bars of each asset.
  `mean()`, `std()` and the IC factors are the same case, but they can be grouped by other columns,
  so they delay by asset bars too: an asset back from a halt reads the value of its own last bar,
  and a new listing reads NaN.
- **`SeriesDataFactor` is not a column of the frame**, so it can't be a `groupby`. It keeps what it
  read for the rows of the frame, keyed by `engine.cache_hash`. `fill_na` reads the whole series,
  so it doesn't depend on `start`.
- **`Rolling.agg` splits time into chunks** to limit memory. Its callback gets
  `[asset, chunk, win]`, must return `[asset, chunk]`, and cannot assume it sees every bar.
- **The named statistics of `Rolling` must give the same as `agg`.** `agg` with the kernels is the
  reference, and `tests/parallel/test_rolling.py` compares them on everything that can be in the
  data, so put a new statistic into its tables. They work on blocks of `win` bars, because the
  difference of two running sums isn't the sum of a window: an inf or the rounding of a large value
  stays in it for good. The blocks see raw values, and each event gets a series of its own for the
  windows over it. Don't rescale a statistic instead: one rounding more, and a new high isn't equal
  to the close it comes from, and a flat series has a spread.
- **Rounding must not break ties.** A rank makes a difference in the last bit as large as any other.
  The statistics of whole numbers are exact, so all windows with the same share of gains tie, and
  the correlation of a series with itself is exactly 1. The order of the additions changes the last
  bit in float64, and it depends on where the blocks cut a window. So with `dates` the blocks of all
  assets start on the same dates, also after a halt, and the windows of a series with one value for
  a date tie. The engine gives them, a `Rolling` made by hand has to do it itself.
- **Sort with `sort_nan_last`.** CUDA puts a NaN with a sign before all numbers if there are more
  than 128 values. The NaN of an invalid operation, like 0 / 0, has a sign in float64, and on a CPU
  also in float32, so a column made by numpy or pandas can bring it. A test with a few assets
  doesn't show it.
- **Filters are not masks.** `engine.set_filter` only drops output rows after everything is
  computed, so `close.rank()` still ranks all assets. Pass `mask=` to NaN-fill inputs instead. The
  string mask `'universe'` resolves to the engine's filter. `StaticAssets` is the exception: it
  pre-screens the loaded data.
- **The result of the filter outlives a run.** It is computed again if the rows, the delay, or the
  graph of the filter changed, or after an error. `_graph_state` compares the attributes of all its
  factors and of their classes, but it doesn't look into tensors, arrays and other objects. If a run
  sets a new attribute on factors, add it to `_RUN_STATE`, or no result is ever used twice.
- **A filter is cast to float where it calculates.** The arithmetic operators and the helpers go
  through `_numeric()`, because a bool group is padded with `False`, which a kernel can't tell from
  a real `False`, and bool Rolling heads are `True`. So the kernels refuse bool in `nanmean`,
  `nanvar` and `nanstd`. The exceptions are `shift`, `ts_any`, `ts_all`, `fill_na`, `filter()`, bool
  `masked_fill` and the type casts. Only the helpers cast, a class built directly does not, and
  `f + g` or `f * g` is a number, not a mask: use `|` and `&`.
- **Factors hold per-run state** (`_engine`, `_ref_count`, `_cache`) and instances are shared
  between runs and engines. `OHLCV.*` are class attributes whose `inputs` the engine rewrites from
  the loader on every run, `DatetimeDataFactor` is a per-attribute singleton, and class-level
  `inputs` such as `MarketReturn`'s `Returns()` are shared by all instances. Overrides of
  `pre_compute_` or `clean_up_` must call `super()`.
- **Tensors must be float or bool.** `ParallelGroupBy.split` raises on integers. The engine's
  default float type is `Global.float_type` in `spectre/config.py`.

### Data and backtesting

- `CsvDirLoader` fills a price of 0 from the bar before. A volume of 0 stays, it is a bar without
  trades.
- Loaders implement `_load()` and `last_modified`. `DataLoader._format()` adds what the engine
  needs: `_time_cat_id`, and the `price_multi` and `vol_multi` columns, after moving `ex-dividend`
  and `split_ratio` up one row so they apply to bars before the ex-date. A dividend divides by the
  last valid close, brought to the scale of the ex-date, so multipliers are never NaN inside an
  asset, and `test_load()`, which asserts the contract, refuses NaN multipliers. Rows added later by
  `engine.align_by_time` do have NaN multipliers, `column_to_multipliers_` fills them from the bar
  before, or from the first bar of the asset.
- An event must never move to an earlier bar, that is look-ahead. `_attach_events` puts one on the
  first bar of its asset on or after the ex-date, for event files, and in `_align_to` for rows the
  calendar drops. `CsvDirLoader` attaches events after the calendar step.
- A backtest calls `FactorEngine.run` once, for the whole range. `run_simulation_alg` then replaces
  `alg.run_engine` with a stub returning the rows up to the current bar, and replays those bars by
  firing `EveryBarData`, `MarketOpen` and `MarketClose`. In simulation only the sign of an event's
  offset matters: negative fires before the open or close, otherwise after.
- A simulation has the whole of the current bar, so `alg._bar_closed` says how much of it has
  happened. Until a bar closes, `get_price_matrix` ends prices that are only known after a close at
  the bar before, and delays a filter that reads such data. A stamp is the start of a bar, which
  ends at the next stamp of its source, so a daily source in an intraday backtest closes with the
  day. `MarketClose` sees the close also with a negative offset, because the blotter fills there.
  Slippage at the open uses the volume of the bar before.
- Blotter prices are raw. `SimulationBlotter.market_close` pushes dividends and splits to the
  portfolio, separately from the factor-side adjustments. A long receives the net dividend and a
  short pays the gross one.
- `Position.average_price` is a break-even price: sale proceeds go into it, so it can reach zero or
  go negative. It is only reported as `avg_px`. Ratios, `realized` and `unrealized` use `cost_basis`,
  which sales don't touch, and it loses the cash of a dividend, so the books add up. A stop compares
  with a tracked price, which a dividend moves by proportion, so it reads `return_basis`, which does
  too. What a split leaves over is paid in cash and counts in `realized`, but it's not an order, so
  it's not in the `realized` column of the transactions.
- Yahoo's OHLCV and dividends are already split adjusted, so `YahooDownloader` rebuilds raw prices
  in `_to_raw_prices`. Giving `DataLoader` the real split ratio with adjusted prices adjusts them
  twice, and adjusted prices also break the blotter on old dates: a share count can exceed
  `max_shares`, and per-share commissions are wrong. yfinance needs `auto_adjust=False`, and
  `download` doesn't raise, a failed symbol just has no prices.
- `sp500_constituents` returns the tickers of each date, which can't go to Yahoo unchecked. Yahoo
  has no delisted stocks, and its history follows the company, not the ticker: `BBT` was BB&T, and
  now returns another bank with prices back to 2000, without any error.
