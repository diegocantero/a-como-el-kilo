import numpy as np
import pandas as pd

from preciocentral.adapters.noaa_oni import oni_available_weekly, parse_oni_ascii
from preciocentral.adapters.open_meteo import daily_to_weekly

ONI_TXT = """ SEAS  YR   TOTAL   ANOM
  DJF 2024  28.17   1.80
  JFM 2024  27.98   1.50
  FMA 2024  28.20   1.10
  MAM 2024  28.30   0.70
  AMJ 2024  28.27   0.40
"""


def test_parse_oni_maps_season_to_end_month():
    df = parse_oni_ascii(ONI_TXT)
    first = df.iloc[0]
    assert (first["year"], first["end_month"], first["oni"]) == (2024, 2, 1.80)


def test_oni_weekly_uses_only_published_values():
    df = parse_oni_ascii(ONI_TXT)
    weeks = pd.DatetimeIndex(["2024-04-06", "2024-05-04", "2024-06-01"])
    w = oni_available_weekly(df, weeks, publication_lag_months=1)
    # In April 2024 the latest season published is the one ending in Feb (DJF, published in March)...
    # with a 1-month publication lag, a season ending in month M is usable from month M+2.
    assert w.loc["2024-04-06", "oni"] == 1.80
    assert w.loc["2024-05-04", "oni"] == 1.50
    assert w.loc["2024-06-01", "oni"] == 1.10


def test_daily_to_weekly_saturday_weeks():
    days = pd.date_range("2024-01-06", periods=14, freq="D")  # starts Saturday
    daily = pd.DataFrame({"date": days, "precipitation_sum": np.ones(14),
                          "temperature_2m_mean": np.arange(14, dtype=float)})
    w = daily_to_weekly(daily)
    assert list(w.index) == [pd.Timestamp("2024-01-06"), pd.Timestamp("2024-01-13")]
    assert w.loc["2024-01-06", "rain"] == 7
    assert w.loc["2024-01-13", "temp"] == np.mean(np.arange(7, 14))
