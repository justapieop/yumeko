from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
import torch
from torch import nn

DAYS_PER_WEEK = 7
BASELINE_WEEKS = 4
ANNUAL_LAG = 364


@dataclass
class ForecastData:
    calendar: pl.DataFrame
    test: pl.DataFrame
    series_keys: pl.DataFrame
    series_day: list[str]
    validation_start: date
    last_labeled_date: date
    split_day: int
    test_day: int
    horizon: int
    calendar_names: list[str]
    context_names: list[str]
    store_feature_names: list[str]
    numeric_width: int
    baseline_weeks: int
    days_per_week: int
    annual_lag: int
    history_offsets: torch.Tensor
    target_offsets: torch.Tensor
    log_sales: torch.Tensor
    log_promotions: torch.Tensor
    sales_observed: torch.Tensor
    sales_history: torch.Tensor
    series_store_idx: torch.Tensor
    future_calendar: torch.Tensor
    static_features: torch.Tensor
    raw_context: np.ndarray
    make_raw_context: Callable[[int], np.ndarray]
    summary: pl.DataFrame | None

    @property
    def series_count(self):
        return self.series_keys.height

    def tensor(self, values, dtype=None):
        return torch.as_tensor(np.array(values, copy=True), dtype=dtype, device=self.log_sales.device)

    def fit_context(self, origins, raw_features):
        if not self.numeric_width:
            return self.scale_context(raw_features, {}), {}

        numeric = raw_features[..., :self.numeric_width]
        training_values = numeric[:, origins, :]
        mean = np.nanmean(training_values, axis=(0, 1))
        std = np.nanstd(training_values, axis=(0, 1))
        std = np.where(std > 0, std, 1)
        scaler = {"mean": mean.tolist(), "std": std.tolist()}
        return self.scale_context(raw_features, scaler), scaler

    def scale_context(self, raw_features, scaler):
        if not self.numeric_width:
            return self.tensor(raw_features)

        numeric = raw_features[..., :self.numeric_width]
        mean = np.asarray(scaler["mean"], dtype=numeric.dtype)
        std = np.asarray(scaler["std"], dtype=numeric.dtype)
        if mean.shape != (self.numeric_width,) or std.shape != mean.shape:
            raise ValueError("The checkpoint scaler does not match the numeric context features.")
        scaled = np.nan_to_num((numeric - mean) / std, nan=0.0)
        values = np.concatenate([scaled, raw_features[..., self.numeric_width:]], axis=-1)
        return self.tensor(values)

    def model_inputs(self, origins, series_ids, context, include_last_year):
        rows = series_ids[:, None]
        past = origins[:, None] + self.history_offsets
        future = origins[:, None] + self.target_offsets
        store_ids = self.series_store_idx[series_ids]
        history_context = context[store_ids, origins]
        if include_last_year:
            previous_year = future - self.annual_lag
            lookup_days = previous_year.clamp_min(0)
            observed_last_year = (previous_year >= 0) & self.sales_observed[rows, lookup_days]
            sales_last_year = self.sales_history[rows, lookup_days] * (previous_year >= 0)
            history_context = torch.cat([
                history_context, sales_last_year, observed_last_year.float(),
            ], dim=1)
        return (
            series_ids,
            self.sales_history[rows, past],
            self.sales_observed[rows, past],
            self.log_promotions[rows, future],
            self.future_calendar[store_ids[:, None], future].flatten(1),
            history_context,
            self.static_features[store_ids],
        )

def load_forecast_data(
    raw_dir: Path, *, feature_groups, transaction_window, impute_missing_inputs,
    lookback, device, annual_lag=ANNUAL_LAG, days_per_week=DAYS_PER_WEEK,
    baseline_weeks=BASELINE_WEEKS, store_feature_order=None, summarize=False,
):
    """Build the same forecast inputs for training and checkpoint inference."""
    available_groups = {"transactions", "calendar", "holidays", "oil", "store", "last_year"}
    if unknown_groups := set(feature_groups) - available_groups:
        raise ValueError(f"Unknown feature groups: {', '.join(sorted(unknown_groups))}")
    if "transactions" in feature_groups and (transaction_window is None or transaction_window < 1):
        raise ValueError("transaction_window must be positive when using transactions.")
    if lookback < baseline_weeks * days_per_week:
        raise ValueError("lookback must cover the same-weekday baseline window.")

    train = pl.read_csv(raw_dir / "train.csv", try_parse_dates=True)
    test = pl.read_csv(raw_dir / "test.csv", try_parse_dates=True)
    stores = pl.read_csv(raw_dir / "stores.csv").sort("store_nbr")
    oil = pl.read_csv(raw_dir / "oil.csv", try_parse_dates=True)
    transactions = pl.read_csv(raw_dir / "transactions.csv", try_parse_dates=True)
    events = pl.read_csv(raw_dir / "holidays_events.csv", try_parse_dates=True)

    series_columns = ["store_nbr", "family"]
    series_day = series_columns + ["date"]
    store_day = ["store_nbr", "date"]
    series_keys = train.select(series_columns).unique().sort(series_columns)
    first_date = train["date"].min()
    last_labeled_date = train["date"].max()
    test_start = last_labeled_date + timedelta(days=1)
    test_dates = test["date"].unique().sort()
    horizon = len(test_dates)
    validation_start = test_start - timedelta(days=horizon)
    split_day = (validation_start - first_date).days
    test_day = (test_start - first_date).days

    assert test_dates.to_list() == pl.date_range(test_start, test_dates[-1], eager=True).to_list()
    assert test.height == series_keys.height * horizon
    assert test.select(series_columns).unique().sort(series_columns).equals(series_keys)
    assert set(series_keys["store_nbr"]).issubset(stores["store_nbr"])

    calendar = pl.DataFrame({"date": pl.date_range(first_date, test_dates[-1], eager=True)})
    sales_rows = pl.concat([
        train.with_columns(pl.lit("train").alias("split")),
        test.with_columns(pl.lit(None, dtype=train.schema["sales"]).alias("sales"))
        .select(train.columns)
        .with_columns(pl.lit("test").alias("split")),
    ])
    assert sales_rows["id"].n_unique() == sales_rows.height
    assert sales_rows.select(series_day).n_unique() == sales_rows.height

    holiday_types = ("Holiday", "Transfer", "Additional", "Bridge")
    scheduled = events.filter(
        ~pl.col("transferred") & pl.col("type").is_in((*holiday_types, "Work Day"))
    )
    holiday_rows = [
        scheduled.filter(pl.col("locale") == "National").join(
            stores.select("store_nbr"), how="cross"
        ).select(store_day + ["type"])
    ]
    for scope, location in [("Regional", "state"), ("Local", "city")]:
        holiday_rows.append(
            scheduled.filter(pl.col("locale") == scope)
            .join(stores.select("store_nbr", pl.col(location).alias("locale_name")), on="locale_name")
            .select(store_day + ["type"])
        )
    holiday_flags = pl.concat(holiday_rows).group_by(store_day).agg(
        pl.col("type").is_in(holiday_types).any().alias("holiday"),
        (pl.col("type") == "Work Day").any().alias("work_day"),
    )

    store_calendar = (
        stores.join(calendar, how="cross")
        .join(oil, on="date", how="left", validate="m:1")
        .join(transactions, on=store_day, how="left", validate="1:1")
        .join(holiday_flags, on=store_day, how="left", validate="1:1")
        .with_columns(pl.col("holiday", "work_day").fill_null(False))
        .sort(store_day)
    )
    unified = sales_rows.join(store_calendar, on=store_day, how="left", validate="m:1")
    assert unified.height == sales_rows.height
    assert unified.filter(pl.col("split") == "test")["sales"].null_count() == test.height

    series_count = series_keys.height
    day_count = calendar.height
    store_count = stores.height
    series_store = series_keys.join(
        stores.select("store_nbr").with_row_index("store_idx"),
        on="store_nbr", how="left", validate="m:1", maintain_order="left",
    )["store_idx"]

    panel = (
        series_keys.join(calendar, how="cross")
        .join(unified.select(series_day + ["sales", "onpromotion"]),
              on=series_day, how="left", validate="1:1")
        .sort(series_day)
    )


    def tensor(values, dtype=None):
        return torch.as_tensor(np.array(values, copy=True), dtype=dtype, device=device)


    panel_shape = (series_count, day_count)
    log_sales = tensor(panel["sales"].fill_null(0).log1p().to_numpy().reshape(panel_shape), torch.float32)
    sales_observed = tensor(panel["sales"].is_not_null().to_numpy().reshape(panel_shape))

    # Fill missing sales history using earlier observations
    def earlier_mean(values):
        count = values.is_not_null().cast(pl.UInt32).cum_sum()
        total = values.cast(pl.Float64).fill_null(0).cum_sum()
        return pl.when(count > 0).then(total / count).shift(1)


    def same_weekday_sales_history():
        sales = pl.col("sales")
        weekday_mean = (
            sales.rolling_mean(baseline_weeks, min_samples=1).shift(1)
            .over(series_columns + ["weekday"], order_by="date")
        )
        series_mean = earlier_mean(sales).over(series_columns, order_by="date")
        filled = (
            panel.with_columns(pl.col("date").dt.weekday().alias("weekday"))
            .select(
                pl.when(pl.col("date") < test_start)
                .then(pl.coalesce(sales, weekday_mean, series_mean))
                .otherwise(None)
                .fill_null(0)
                .log1p()
            )
        )
        return tensor(filled.to_numpy().reshape(panel_shape), torch.float32)


    sales_history = same_weekday_sales_history() if impute_missing_inputs else log_sales
    log_promotions = tensor(
        panel["onpromotion"].fill_null(0).log1p().to_numpy().reshape(panel_shape), torch.float32
    )
    series_store_idx = tensor(series_store.to_numpy(), torch.long)

    assert sales_observed[:, split_day:test_day].all()
    assert not sales_observed[:, test_day:].any()

    calendar_names = []
    store_features = store_calendar
    if "calendar" in feature_groups:
        weekdays = range(1, days_per_week + 1)
        calendar_names.extend(f"weekday_{day}" for day in weekdays)
        calendar_names.extend(["midmonth_payday", "month_end_payday"])
        store_features = store_calendar.with_columns(
            *[
                (pl.col("date").dt.weekday() == day).alias(f"weekday_{day}")
                for day in weekdays
            ],
            (pl.col("date").dt.day() == 15).alias("midmonth_payday"),
            (pl.col("date") == pl.col("date").dt.month_end()).alias("month_end_payday"),
        )
    if "holidays" in feature_groups:
        calendar_names.extend(["holiday", "work_day"])


    future_calendar = torch.empty((store_count, day_count, 0), device=device)
    if calendar_names:
        future_calendar = tensor(
            store_features.select(calendar_names).to_numpy().reshape(store_count, day_count, -1),
            torch.float32,
        )

    store_feature_names = []
    static_features = torch.empty((store_count, 0), device=device)
    if "store" in feature_groups:
        store_categories = stores.select("type", "cluster").to_dummies()
        if store_feature_order is not None:
            if set(store_feature_order) != set(store_categories.columns):
                raise ValueError("The store features do not match the checkpoint.")
            store_categories = store_categories.select(store_feature_order)
        store_feature_names = store_categories.columns
        static_features = tensor(store_categories.to_numpy(), torch.float32)

    context_names = []
    oil_names = ["last_oil_price", "oil_change_7d"]
    if "oil" in feature_groups:
        context_names.extend(oil_names)

    transaction_mean_name = "log_transactions_mean"
    transaction_coverage_name = "transaction_record_coverage"
    if "transactions" in feature_groups:
        context_names.append(transaction_mean_name)
    numeric_width = len(context_names)
    if "transactions" in feature_groups:
        context_names.append(transaction_coverage_name)


    def make_daily_oil():
        price = pl.col("dcoilwtico")
        if impute_missing_inputs:
            recent_mean = price.rolling_mean(days_per_week, min_samples=1).shift(1)
            complete_price = pl.coalesce(price, recent_mean, earlier_mean(price))
        else:
            complete_price = price.forward_fill()

        return (
            calendar.join(oil, on="date", how="left", validate="1:1")
            .sort("date")
            .with_columns(complete_price.alias("oil_price"))
            .select(
                pl.col("oil_price").shift(1).alias("last_oil_price"),
                (pl.col("oil_price").shift(1) - pl.col("oil_price").shift(days_per_week + 1))
                .alias("oil_change_7d"),
            )
            .cast(pl.Float32)
            .to_numpy()
        )

    # Build store history from oil and transactions
    def make_raw_context(window):
        components = []
        if "oil" in feature_groups:
            daily_oil = make_daily_oil()
            components.append(np.broadcast_to(daily_oil, (store_count, day_count, len(oil_names))))
        if "transactions" in feature_groups:
            store_transactions = pl.col("transactions")
            recent_mean = (
                store_transactions.rolling_mean(window, min_samples=1).shift(1)
                .over("store_nbr")
            )
            if impute_missing_inputs:
                historical_mean = earlier_mean(store_transactions).over("store_nbr")
                recent_mean = recent_mean.fill_null(historical_mean)
            record_count = (
                store_transactions.is_not_null()
                .cast(pl.Float32)
                .rolling_sum(window, min_samples=1)
                .shift(1)
                .over("store_nbr")
            )
            transactions_by_origin = store_calendar.select(
                recent_mean.log1p().alias(transaction_mean_name),
                (record_count / window).fill_null(0).alias(transaction_coverage_name),
            ).cast(pl.Float32)
            components.append(transactions_by_origin.to_numpy().reshape(store_count, day_count, -1))

        if components:
            return np.concatenate(components, axis=-1)
        return np.empty((store_count, day_count, 0), dtype=np.float32)


    raw_context = make_raw_context(transaction_window)

    summary = None
    if summarize:
        print(f"Unified table: {unified.height:,} rows, {unified.width} columns")
        print(f"Training targets through {validation_start - timedelta(days=1)}")
        print(f"Validation: {validation_start} to {last_labeled_date}")
        print(f"Test: {test_dates[0]} to {test_dates[-1]}")
        print(f"Calendar panel: {series_count:,} series × {day_count:,} days")
        summary = unified.describe()

    return ForecastData(
        calendar=calendar, test=test, series_keys=series_keys, series_day=series_day,
        validation_start=validation_start, last_labeled_date=last_labeled_date,
        split_day=split_day, test_day=test_day, horizon=horizon,
        calendar_names=calendar_names, context_names=context_names,
        store_feature_names=store_feature_names, numeric_width=numeric_width,
        baseline_weeks=baseline_weeks, days_per_week=days_per_week, annual_lag=annual_lag,
        history_offsets=torch.arange(-lookback, 0, device=device),
        target_offsets=torch.arange(horizon, device=device),
        log_sales=log_sales, log_promotions=log_promotions, sales_observed=sales_observed,
        sales_history=sales_history, series_store_idx=series_store_idx,
        future_calendar=future_calendar, static_features=static_features,
        raw_context=raw_context, make_raw_context=make_raw_context, summary=summary,
    )


class SalesForecaster(nn.Module):
    def __init__(self, data, include_last_year, widths, embedding_size):
        super().__init__()
        self.include_last_year = include_last_year
        self.baseline_weeks = data.baseline_weeks
        self.days_per_week = data.days_per_week
        horizon = data.horizon
        self.input_width = (
            2 * data.history_offsets.numel() + embedding_size
            + horizon * (1 + len(data.calendar_names) + 2 * int(include_last_year))
            + len(data.context_names) + len(data.store_feature_names)
        )
        self.series_embedding = nn.Embedding(data.series_count, embedding_size)
        first, second = widths
        self.network = nn.Sequential(
            nn.Linear(self.input_width, first),
            nn.ReLU(),
            nn.Linear(first, second),
            nn.ReLU(),
            nn.Linear(second, horizon),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer("weekday_index", torch.arange(horizon) % self.days_per_week)

    def weekday_baseline(self, past_sales, past_observed):
        baseline_days = self.baseline_weeks * self.days_per_week
        weekly_shape = (-1, self.baseline_weeks, self.days_per_week)
        recent_sales = past_sales[:, -baseline_days:].reshape(weekly_shape)
        recent_observed = past_observed[:, -baseline_days:].reshape(weekly_shape)
        weekday_mean = (
            (recent_sales * recent_observed).sum(dim=1)
            / recent_observed.sum(dim=1).clamp_min(1)
        )
        return weekday_mean[:, self.weekday_index]

    def forward(
        self, series_id, past_sales, past_observed, future_promotions,
        calendar_features, historical_context, store_metadata,
    ):
        baseline = self.weekday_baseline(past_sales, past_observed)
        features = torch.cat([
            past_sales, past_observed.float(), future_promotions,
            self.series_embedding(series_id), calendar_features,
            historical_context, store_metadata,
        ], dim=1)
        return baseline + self.network(features)


def predict_log_sales(model, inputs):
    return model(*inputs).clamp_min(0)


def mean_log_forecast(predictions):
    return torch.stack(tuple(predictions)).mean(dim=0)
