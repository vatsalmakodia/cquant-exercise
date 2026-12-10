# cQuant Energy Analyst Programming Exercise

Python solution covering all seven tasks and all four bonus items (two open-ended analyses), using ERCOT day-ahead hourly prices for 2016 to 2019 (15 settlement points).

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python main.py
```

Tested with Python 3.12 on Windows. `requirements.txt` pins the exact package versions used.

All settings (folders, column names) are at the top of `main.py`. Paths are relative to the script, so it runs as-is if the repo layout is kept. A full run takes a few seconds and logs every check it makes.

## Outputs (all in `output/`)

| Task | File | Contents |
| --- | --- | --- |
| 2-3 | `AveragePriceByMonth.csv` | SettlementPoint, Year, Month, AveragePrice |
| 4-5 | `HourlyVolatilityByYear.csv` | SettlementPoint, Year, HourlyVolatility (hubs only) |
| 6 | `MaxVolatilityByYear.csv` | Most volatile hub in each year, same columns as Task 5 |
| 7 | `formattedSpotHistory/spot_<SettlementPoint>.csv` | 15 model-ready files: Variable, Date, X1..X24 |
| Bonus | `SettlementHubAveragePriceByMonth.png`, `LoadZoneAveragePriceByMonth.png` | Monthly mean plots |
| Bonus | `HourlyVolatilityByHubAndYear.png` | Volatility by hub and year |
| Bonus | `hourlyShapeProfiles/profile_<SettlementPoint>.csv` | 15 files, 84 profiles each: Month, DayOfWeek, X1..X24 |
| Bonus | `SpikeAnalysisByHubYear.csv`, `SpikeConcentrationByYear.png` | Open-ended: price spike concentration |
| Bonus | `BatteryArbitrageByHubYear.csv`, `BatteryArbitrageByHubYear.png` | Open-ended: battery arbitrage value by hub and year |

## Methods and assumptions

- **Monthly averages:** simple mean of hourly prices. Zero and negative prices are kept, as instructed.
- **Volatility:** standard deviation (sample, ddof=1, not annualised) of hourly log returns, ln(P_t / P_t-1). Hubs only. Prices of zero or below are removed before taking logs. Returns are computed within each hub and year in time order, so no return crosses a hub or a year boundary. Where a non-positive price is removed, the next return spans the gap.
- **Model-ready format:** matches the files in `supplementalMaterials` (same columns, one row per day, dates as YYYY-MM-DD). The source data is hour-beginning, so hour 0 goes to X1 (hour-ending 1) and hour 23 to X24, on the same date. The hour skipped on the spring daylight-saving change is left blank.
- **Why this hour mapping:** the example files do not say how X1 to X24 are labelled, so the mapping was checked against the examples themselves. In `Spot_ISONE_Node1.csv`, the spring daylight-saving day (2014-03-09) has X3 blank. The hour skipped that day is 02:00 to 03:00, which is hour-beginning 2. The only mapping where that hour lands in X3 is hour-beginning h to column X(h+1), so that is the mapping used. Our files show the same pattern: the only blanks are in X3 on the four spring daylight-saving days.
- **Hourly shape profiles:** average price by month, day of week (1 = Monday, 7 = Sunday) and hour, divided by the mean of those 24 hourly averages. The script asserts every profile averages exactly 1.
- **HB_PAN shape profiles:** HB_PAN's history starts on 2019-04-06, so its file has 63 profiles (April to December, 7 weekdays each) instead of 84; January to March cannot be computed. Its profiles also contain extreme values (about -11 to 16), because some month-weekday average prices are close to zero after many negative-price hours, and dividing by a near-zero average stretches the shape. Each profile still averages exactly 1, but HB_PAN's profiles should not be used for modelling without a longer history. The other 14 files have all 84 profiles, with values between about 0.2 and 5.9.

## Data checks (logged on every run)

- 4 files, 497,320 rows, 15 settlement points, no missing prices, no duplicate timestamps.
- 24 rows per day, except 23 on each spring daylight-saving day; no repeated hour in November.
- HB_PAN starts on 2019-04-06, so it has 9 monthly averages instead of 48, and its 2019 volatility is based on a partial year.
- Non-positive prices occur at HB_PAN (858 hours), HB_WEST (158), LZ_WEST (32) and HB_SOUTH (8). They are kept in averages and removed only for log returns.

## Findings

- **Most volatile hub by year:** HB_SOUTH in 2016 (0.209, almost tied with HB_WEST), HB_WEST in 2017 (0.248) and 2018 (0.303), and HB_PAN in 2019 (0.632). Other hubs sit between about 0.15 and 0.34.
- HB_PAN's 2019 figure is far above the rest. It comes from many near-zero and negative hours on a partial year of data, likely from high wind output in the Panhandle with limited transmission out, so it should be read with care.
- **Open-ended (price spikes):** at the main hubs, the share of yearly summed prices coming from the top 1% of hours rose from about 3 to 5% in 2016 and 2017 to about 16% in 2018 and about 33% in 2019. Hours above $100/MWh rose from roughly 3 to 54 per year in 2016 and 2017 to about 220 in 2019. ERCOT prices became much more driven by a small number of scarcity hours, which is why price simulation and asset valuation need to model spikes explicitly.
- **Open-ended (battery value):** a 1 MW / 4 MWh battery doing one daily charge-discharge cycle (perfect foresight, 85% round-trip efficiency, energy arbitrage only) would have earned about $20 to $37 per kW-year at the hubs in 2016 and 2017, about $66 to $67 in 2018 and about $123 to $126 in 2019. In 2018 and 2019 the 10 best days produced roughly half of the year's revenue. Battery value in ERCOT nearly doubled each year from 2017 to 2019 and became concentrated in a few scarcity days, so a valuation that uses average spreads would miss most of it. This is an upper-bound benchmark: it assumes perfect foresight and ignores ancillary services and degradation. HB_PAN covers only 270 days.

## Verification of code

- Volatility for HB_WEST 2017 was recomputed separately from the raw file and matches (0.2476).
- The HB_NORTH January 2016 monthly average was recomputed from the raw file and matches (19.1333).
- Task 7 files were compared with the example files: identical column layout, the first value matches the raw data (HB_NORTH 2016-01-01 hour 0 = 18.43), and the only blanks are the four spring daylight-saving hours.
- Battery arbitrage: the fast vectorised calculation was checked against a brute-force search over every charge and discharge block for HB_NORTH on 2019-08-13; both give $6,904.74.
- Column names, row counts and file counts are checked with assertions in `main.py`.
