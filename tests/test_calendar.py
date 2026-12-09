import pandas as pd

from preciocentral.adapters.calendar_co import ColombianCalendar, week_start_of


def _row(df, d):
    return df.loc[pd.Timestamp(d)]


def test_week_start_is_saturday():
    assert week_start_of(pd.Timestamp("2026-12-03")) == pd.Timestamp("2026-11-28")
    assert week_start_of(pd.Timestamp("2026-11-28")) == pd.Timestamp("2026-11-28")


def test_semana_santa_week_flag():
    # Easter Sunday 2025 = April 20; Holy week Sat Apr 12 - Fri Apr 18 overlaps
    weeks = pd.date_range("2025-03-29", periods=6, freq="7D")
    df = ColombianCalendar().weekly(weeks)
    assert _row(df, "2025-04-12")["semana_santa"] == 1
    assert _row(df, "2025-03-29")["semana_santa"] == 0


def test_december_and_feria_de_las_flores():
    weeks = pd.DatetimeIndex(["2024-12-07", "2024-08-03", "2024-03-02"])
    df = ColombianCalendar().weekly(weeks)
    assert _row(df, "2024-12-07")["december"] == 1
    assert _row(df, "2024-08-03")["feria_flores"] == 1
    assert _row(df, "2024-03-02")[["december", "feria_flores"]].sum() == 0


def test_holidays_and_paydays_count_days_in_week():
    # Week Sat 2024-12-07 .. Fri 2024-12-13 contains Dec 8 (Immaculate Conception, Sunday)
    # Week Sat 2024-06-08 .. Fri 2024-06-14 contains no 15th/30th -> paydays 0
    weeks = pd.DatetimeIndex(["2024-12-07", "2024-06-08", "2024-06-15"])
    df = ColombianCalendar().weekly(weeks)
    assert _row(df, "2024-12-07")["holidays"] >= 1
    assert _row(df, "2024-06-08")["paydays"] == 0
    assert _row(df, "2024-06-15")["paydays"] == 1
    assert 1 <= _row(df, "2024-06-15")["week_of_year"] <= 53
