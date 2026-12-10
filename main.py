"""
cQuant Energy Analyst Programming Exercise
Author: Vatsal Makodia

Reads ERCOT day-ahead hourly settlement point prices (2016-2019) and produces:
  Task 1    combined price table
  Task 2-3  monthly average price by settlement point  -> AveragePriceByMonth.csv
  Task 4-5  hourly log-return volatility by hub & year  -> HourlyVolatilityByYear.csv
  Task 6    most volatile hub per year                   -> MaxVolatilityByYear.csv
  Task 7    cQuant model-ready spot files                -> formattedSpotHistory/spot_<SP>.csv
  Bonus     mean plots, volatility plots, hourly shape profiles, open-ended analysis

Run:  python main.py
"""

# ============================== CONFIG ==============================
# Required packages (see requirements.txt): pandas, numpy, matplotlib
#   pip install -r requirements.txt
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # write plots to files, no GUI needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Paths are relative to this script, so it runs on any machine unchanged.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "historicalPriceData"          # input price files
OUTPUT_DIR = BASE_DIR / "output"                      # all outputs go here
FORMATTED_DIR = OUTPUT_DIR / "formattedSpotHistory"   # Task 7 files
PROFILE_DIR = OUTPUT_DIR / "hourlyShapeProfiles"      # bonus shape profiles

# Column names in the raw data
DATE_COL = "Date"
POINT_COL = "SettlementPoint"
PRICE_COL = "Price"

HUB_PREFIX = "HB_"
LOAD_ZONE_PREFIX = "LZ_"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("cquant")


# ============================ TASK 1 ================================
def load_prices(data_dir: Path) -> pd.DataFrame:
    """Read every CSV in data_dir and combine into one table."""
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    missing = {DATE_COL, POINT_COL, PRICE_COL} - set(df.columns)
    if missing:
        raise KeyError(f"Expected columns not found: {missing}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values([POINT_COL, DATE_COL]).reset_index(drop=True)
    df["Year"] = df[DATE_COL].dt.year
    df["Month"] = df[DATE_COL].dt.month

    log.info("Task 1: loaded %d files, %s rows, %d settlement points",
             len(files), f"{len(df):,}", df[POINT_COL].nunique())
    return df


def check_data(df: pd.DataFrame) -> None:
    """Data quality checks, logged so a reviewer can see what was verified."""
    dupes = df.duplicated(subset=[POINT_COL, DATE_COL]).sum()
    if dupes:
        raise ValueError(f"{dupes} duplicate (point, timestamp) rows found")

    log.info("Date range: %s to %s", df[DATE_COL].min(), df[DATE_COL].max())
    log.info("Missing prices: %d", df[PRICE_COL].isna().sum())

    # Hourly data: expect 24 rows per day, 23 on the spring DST change.
    rows_per_day = df.groupby([POINT_COL, df[DATE_COL].dt.date]).size()
    log.info("Rows per point-day: %s",
             rows_per_day.value_counts().sort_index().to_dict())

    nonpos = df[df[PRICE_COL] <= 0].groupby(POINT_COL).size()
    log.info("Non-positive prices by point: %s", nonpos.to_dict())

    starts = df.groupby(POINT_COL)[DATE_COL].min()
    late = starts[starts > df[DATE_COL].min()]
    if not late.empty:
        log.info("Points with shorter history (first date): %s",
                 {k: str(v.date()) for k, v in late.items()})


# =========================== TASKS 2-3 ==============================
def monthly_average_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Average price by settlement point and year-month.
    Prices <= 0 are kept: negative prices are real in ERCOT."""
    out = (
        df.groupby([POINT_COL, "Year", "Month"], as_index=False)[PRICE_COL]
        .mean()
        .rename(columns={PRICE_COL: "AveragePrice"})
    )
    return out[[POINT_COL, "Year", "Month", "AveragePrice"]]


# =========================== TASKS 4-6 ==============================
def hourly_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Std dev of hourly log returns, by hub and year.

    - Hubs only (HB_ prefix); load zones are excluded.
    - Prices <= 0 are removed before taking logs.
    - Log returns are computed within each hub and year, in time order,
      so no return spans two hubs or crosses a year boundary.
    - Sample standard deviation (ddof=1), not annualised.
    """
    hubs = df[df[POINT_COL].str.startswith(HUB_PREFIX) & (df[PRICE_COL] > 0)]
    hubs = hubs.sort_values([POINT_COL, DATE_COL]).copy()
    hubs["LogReturn"] = hubs.groupby([POINT_COL, "Year"])[PRICE_COL].transform(
        lambda p: np.log(p).diff()
    )
    out = (
        hubs.dropna(subset=["LogReturn"])
        .groupby([POINT_COL, "Year"], as_index=False)["LogReturn"]
        .std()
        .rename(columns={"LogReturn": "HourlyVolatility"})
    )
    return out[[POINT_COL, "Year", "HourlyVolatility"]]


def max_volatility_by_year(vol: pd.DataFrame) -> pd.DataFrame:
    """Row of the most volatile hub in each year."""
    idx = vol.groupby("Year")["HourlyVolatility"].idxmax()
    return vol.loc[idx].sort_values("Year").reset_index(drop=True)


# ============================= TASK 7 ===============================
def write_formatted_spot_files(df: pd.DataFrame, out_dir: Path) -> int:
    """Write one cQuant model-ready file per settlement point.

    Format (matches supplementalMaterials): Variable, Date, X1..X24,
    one row per day. Source data is hour-beginning, so hour h (0-23)
    maps to column X(h+1), i.e. hour-ending h+1, on the same date.

    Why X(h+1): the example files leave X3 blank on the spring DST day
    (e.g. Spot_ISONE_Node1.csv, 2014-03-09). The skipped hour that day is
    02:00-03:00, hour-beginning 2, so hour-beginning h must map to X(h+1).
    Our output follows the same pattern: X3 is blank on the spring DST days.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    d = df.copy()
    d["Day"] = d[DATE_COL].dt.strftime("%Y-%m-%d")
    d["HourCol"] = "X" + (d[DATE_COL].dt.hour + 1).astype(str)
    hour_cols = [f"X{i}" for i in range(1, 25)]

    for point, g in d.groupby(POINT_COL):
        wide = (
            g.pivot(index="Day", columns="HourCol", values=PRICE_COL)
            .reindex(columns=hour_cols)
            .reset_index()
            .rename(columns={"Day": "Date"})
        )
        wide.columns.name = None
        wide.insert(0, "Variable", point)
        wide.to_csv(out_dir / f"spot_{point}.csv", index=False)

    n_files = len(list(out_dir.glob("spot_*.csv")))
    log.info("Task 7: wrote %d formatted spot files", n_files)
    return n_files


# ============================== BONUS ===============================
def plot_monthly_means(monthly: pd.DataFrame, prefix: str, title: str,
                       path: Path) -> None:
    """Monthly average price per settlement point, in date order."""
    d = monthly[monthly[POINT_COL].str.startswith(prefix)].copy()
    d["MonthStart"] = pd.to_datetime(
        dict(year=d["Year"], month=d["Month"], day=1))
    fig, ax = plt.subplots(figsize=(12, 6))
    for point, g in d.sort_values("MonthStart").groupby(POINT_COL):
        ax.plot(g["MonthStart"], g["AveragePrice"], marker=".", linewidth=1.2,
                label=point)
    # Tick labels as first day of month (e.g. 2016-01-01), every quarter
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    ax.set_title(title)
    ax.set_xlabel("Month")
    ax.set_ylabel("Average price ($/MWh)")
    ax.grid(alpha=0.3)
    ax.legend(title="Settlement point", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Saved %s", path.name)


def plot_volatility(vol: pd.DataFrame, path: Path) -> None:
    """Grouped bars: hourly volatility by hub, one group per year."""
    pivot = vol.pivot(index="Year", columns=POINT_COL, values="HourlyVolatility")
    ax = pivot.plot(kind="bar", figsize=(12, 6), width=0.85)
    ax.set_title("Hourly price volatility by settlement hub and year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Std dev of hourly log returns")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Hub", fontsize=8)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    log.info("Saved %s", path.name)


def write_hourly_shape_profiles(df: pd.DataFrame, out_dir: Path) -> None:
    """Normalised 24-hour shape per settlement point, month and weekday.

    Average price by (Month, DayOfWeek, Hour), divided by the mean of the
    24 hourly averages in that (Month, DayOfWeek), so each profile averages
    exactly 1. Output: Month, DayOfWeek (1=Monday..7=Sunday), X1..X24
    (hour-ending, same convention as Task 7).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    d = df.copy()
    d["DayOfWeek"] = d[DATE_COL].dt.day_of_week + 1
    d["HourCol"] = "X" + (d[DATE_COL].dt.hour + 1).astype(str)
    hour_cols = [f"X{i}" for i in range(1, 25)]

    for point, g in d.groupby(POINT_COL):
        avg = (
            g.groupby(["Month", "DayOfWeek", "HourCol"])[PRICE_COL].mean()
            .unstack("HourCol")
            .reindex(columns=hour_cols)
        )
        profile = avg.div(avg.mean(axis=1), axis=0).reset_index()
        profile.columns.name = None
        means = profile[hour_cols].mean(axis=1)
        assert np.allclose(means, 1.0), f"{point}: profile means not 1"
        if len(profile) < 84:
            log.warning("%s: %d of 84 profiles (history starts %s)", point,
                        len(profile), g[DATE_COL].min().date())
        profile.to_csv(out_dir / f"profile_{point}.csv", index=False)

    log.info("Bonus: wrote %d hourly shape profile files",
             len(list(out_dir.glob("profile_*.csv"))))


def open_ended_analysis(df: pd.DataFrame, out_dir: Path) -> None:
    """Price spikes drive most of the risk in ERCOT, an energy-only market.

    Question: how much of each hub's value comes from a small number of
    very high-priced hours, and how did that change by year?
    For each hub and year we compute:
      - hours priced above $100/MWh,
      - the highest hourly price,
      - the share of the year's summed hourly prices that came from the
        top 1% of hours (a simple "spike concentration" measure).
    A high share means a hub's economics depend on a few scarcity hours,
    which matters for peaker plants, batteries and anyone hedging load.
    """
    hubs = df[df[POINT_COL].str.startswith(HUB_PREFIX)]

    def top1_share(p: pd.Series) -> float:
        n_top = max(1, int(len(p) * 0.01))
        return p.nlargest(n_top).sum() / p.sum()

    summary = (
        hubs.groupby([POINT_COL, "Year"])[PRICE_COL]
        .agg(HoursAbove100=lambda p: int((p > 100).sum()),
             MaxPrice="max",
             Top1PctShareOfValue=top1_share)
        .reset_index()
    )
    summary.to_csv(out_dir / "SpikeAnalysisByHubYear.csv", index=False)

    pivot = summary.pivot(index="Year", columns=POINT_COL,
                          values="Top1PctShareOfValue")
    ax = (pivot * 100).plot(marker="o", figsize=(10, 5))
    ax.set_title("Share of yearly price value earned in the top 1% of hours")
    ax.set_ylabel("Share (%)")
    ax.set_xticks(pivot.index)
    ax.grid(alpha=0.3)
    ax.legend(title="Hub", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "SpikeConcentrationByYear.png", dpi=150)
    plt.close()

    for year, g in summary.groupby("Year"):
        top = g.loc[g["Top1PctShareOfValue"].idxmax()]
        log.info("Open-ended %d: %s earns %.1f%% of value in its top 1%% hours",
                 year, top[POINT_COL], 100 * top["Top1PctShareOfValue"])


def battery_arbitrage_analysis(df: pd.DataFrame, out_dir: Path,
                               duration_h: int = 4,
                               efficiency: float = 0.85) -> pd.DataFrame:
    """What would a battery have earned from price arbitrage at each hub?

    The spike analysis above shows ERCOT value moving into a few scarcity
    hours. A battery is the asset built to capture that, so this puts a
    dollar value on it.

    Setup: 1 MW / 4 MWh battery, perfect foresight of day-ahead prices,
    one full cycle per day. Each day it charges for one 4-hour block and
    discharges for a later 4-hour block, choosing the pair of blocks with
    the largest margin:
        margin = efficiency * sum(discharge prices) - sum(charge prices)
    Round-trip efficiency of 85% is applied on discharge. If no pair is
    profitable it stays idle that day (margin 0). Charging at negative
    prices earns money, which the formula handles naturally.

    Simplifications (stated so the number is read correctly): perfect
    foresight and contiguous 4-hour blocks, no ancillary services, no
    degradation cost, energy arbitrage only. A real valuation would
    optimise hour by hour on simulated prices. This gives a transparent
    benchmark of how arbitrage value changed by hub and year.
    Days with 23 hours (spring DST) are skipped.
    """
    hubs = df[df[POINT_COL].str.startswith(HUB_PREFIX)].copy()
    hubs["Day"] = hubs[DATE_COL].dt.normalize()
    hubs["Hour"] = hubs[DATE_COL].dt.hour
    wide = hubs.pivot_table(index=[POINT_COL, "Day"], columns="Hour",
                            values=PRICE_COL).dropna()

    prices = wide.to_numpy()                       # days x 24
    # Sum of prices over every 4-hour block starting at hour s (s = 0..20)
    windows = np.lib.stride_tricks.sliding_window_view(prices, duration_h,
                                                       axis=1).sum(axis=2)
    # Cheapest charge block that ends before each discharge block starts
    cheapest_before = np.minimum.accumulate(windows, axis=1)
    n_blocks = windows.shape[1]
    margins = np.full(prices.shape[0], -np.inf)
    for start in range(duration_h, n_blocks):
        margins = np.maximum(
            margins,
            efficiency * windows[:, start] - cheapest_before[:, start - duration_h],
        )
    daily = pd.DataFrame({"DailyRevenue": np.maximum(margins, 0.0)},
                         index=wide.index).reset_index()
    daily["Year"] = daily["Day"].dt.year

    def top10_share(r: pd.Series) -> float:
        return r.nlargest(10).sum() / r.sum() if r.sum() > 0 else np.nan

    summary = (
        daily.groupby([POINT_COL, "Year"])["DailyRevenue"]
        .agg(Days="count",
             AnnualRevenuePerMW="sum",
             AvgDailyRevenue="mean",
             Top10DaysShareOfRevenue=top10_share)
        .reset_index()
    )
    summary["RevenuePerKWYear"] = summary["AnnualRevenuePerMW"] / 1000
    summary.to_csv(out_dir / "BatteryArbitrageByHubYear.csv", index=False)

    pivot = summary.pivot(index="Year", columns=POINT_COL,
                          values="RevenuePerKWYear")
    ax = pivot.plot(kind="bar", figsize=(12, 6), width=0.85)
    ax.set_title("Energy arbitrage revenue of a 1 MW / 4 MWh battery "
                 "(perfect foresight, 85% efficiency)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Revenue ($/kW-year)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Hub", fontsize=8)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_dir / "BatteryArbitrageByHubYear.png", dpi=150)
    plt.close()

    for year, g in summary.groupby("Year"):
        log.info("Battery %d: revenue $%.1f to $%.1f per kW-year across hubs; "
                 "top 10 days = %.0f%% of revenue at %s", year,
                 g["RevenuePerKWYear"].min(), g["RevenuePerKWYear"].max(),
                 100 * g.loc[g["RevenuePerKWYear"].idxmax(),
                             "Top10DaysShareOfRevenue"],
                 g.loc[g["RevenuePerKWYear"].idxmax(), POINT_COL])
    return summary


# ============================== MAIN ================================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1
    prices = load_prices(DATA_DIR)
    check_data(prices)

    # Tasks 2-3
    monthly = monthly_average_prices(prices)
    assert list(monthly.columns) == [POINT_COL, "Year", "Month", "AveragePrice"]
    months_per_point = monthly.groupby(POINT_COL).size()
    log.info("Task 2: year-months per point: %s", months_per_point.to_dict())
    monthly.to_csv(OUTPUT_DIR / "AveragePriceByMonth.csv", index=False)
    log.info("Task 3: wrote AveragePriceByMonth.csv (%d rows)", len(monthly))

    # Tasks 4-5
    vol = hourly_volatility(prices)
    assert list(vol.columns) == [POINT_COL, "Year", "HourlyVolatility"]
    assert vol[POINT_COL].str.startswith(HUB_PREFIX).all()
    vol.to_csv(OUTPUT_DIR / "HourlyVolatilityByYear.csv", index=False)
    log.info("Task 5: wrote HourlyVolatilityByYear.csv (%d rows)", len(vol))

    # Task 6
    max_vol = max_volatility_by_year(vol)
    max_vol.to_csv(OUTPUT_DIR / "MaxVolatilityByYear.csv", index=False)
    log.info("Task 6: most volatile hub by year: %s",
             dict(zip(max_vol["Year"], max_vol[POINT_COL])))

    # Task 7
    n_files = write_formatted_spot_files(prices, FORMATTED_DIR)
    assert n_files == prices[POINT_COL].nunique() == 15

    # Bonus: mean plots
    plot_monthly_means(monthly, HUB_PREFIX,
                       "Monthly average price: settlement hubs",
                       OUTPUT_DIR / "SettlementHubAveragePriceByMonth.png")
    plot_monthly_means(monthly, LOAD_ZONE_PREFIX,
                       "Monthly average price: load zones",
                       OUTPUT_DIR / "LoadZoneAveragePriceByMonth.png")

    # Bonus: volatility plot
    plot_volatility(vol, OUTPUT_DIR / "HourlyVolatilityByHubAndYear.png")

    # Bonus: hourly shape profiles
    write_hourly_shape_profiles(prices, PROFILE_DIR)

    # Bonus: open-ended analysis
    open_ended_analysis(prices, OUTPUT_DIR)
    battery_arbitrage_analysis(prices, OUTPUT_DIR)

    log.info("Done. All outputs are in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
