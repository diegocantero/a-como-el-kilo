from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preciocentral.adapters.sipsa_supply import SipsaSupplyMicrodata
from preciocentral.application.supply import (
    fortnight_totals,
    supply_features_weekly,
    supply_panel,
)

FIX = Path(__file__).parent / "fixtures"


def test_microdata_parser_keeps_only_central_mayorista_and_sums_daily():
    df = SipsaSupplyMicrodata().read(FIX / "supply_2025_microdata.xlsx")
    assert list(df.columns) == ["date", "product", "group", "kg"]
    # 60 real Central Mayorista rows collapse to 34 (date, product) totals; other markets dropped
    assert len(df) == 34
    assert df["kg"].sum() == pytest.approx(190861)
    row = df[(df["date"] == "2025-01-02") & (df["product"] == "Papa capira")].iloc[0]
    assert row["kg"] == 14000 and row["group"] == "TUBERCULOS, RAICES Y PLATANOS"
    assert "Plátano hartón verde" in set(df["product"])  # accents preserved (NFC)


def _daily(start="2022-01-01", end="2024-12-31", kg=1000.0):
    days = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"date": days, "product": "Papa capira", "group": "TUBERCULOS", "kg": kg})


def test_fortnight_totals_split_on_the_15th():
    f = fortnight_totals(_daily("2024-01-01", "2024-02-29"))
    jan = f[f["product"] == "Papa capira"].set_index("period_start")
    assert jan.loc["2024-01-01", "tonnes"] == pytest.approx(15.0)
    assert jan.loc["2024-01-16", "tonnes"] == pytest.approx(16.0)
    assert jan.loc["2024-01-16", "period_end"] == pd.Timestamp("2024-01-31")
    # a group total and a market total are added
    assert {"GROUP:TUBERCULOS", "TOTAL"} <= set(f["product"])


def test_supply_features_respect_publication_lag():
    f = fortnight_totals(_daily())
    weeks = pd.date_range("2024-03-02", periods=8, freq="7D")
    w = supply_features_weekly(f, "Papa capira", weeks, lag_days=28)
    # On 2024-03-02 the latest fortnight usable is the one ending <= 2024-02-03 - 1 day: 16-31 Jan
    assert w.loc["2024-03-02", "sup_period_end"] == pd.Timestamp("2024-01-31")
    assert w.loc["2024-03-02", "sup_tonnes_log"] == pytest.approx(np.log(16.0))
    assert w.loc["2024-03-02", "sup_chg_prev"] == pytest.approx(np.log(16 / 15))
    assert w.loc["2024-03-02", "sup_chg_yoy"] == pytest.approx(0.0)


def test_supply_features_no_leakage():
    """Features at week t must not change when supply after t - lag changes."""
    d1 = _daily()
    weeks = pd.date_range("2023-01-07", periods=80, freq="7D")
    cut = pd.Timestamp("2023-09-30")
    d2 = d1.copy()
    d2.loc[d2["date"] > cut - pd.Timedelta(days=28), "kg"] *= 7.0  # change the unpublished future
    w1 = supply_features_weekly(fortnight_totals(d1), "Papa capira", weeks, lag_days=28)
    w2 = supply_features_weekly(fortnight_totals(d2), "Papa capira", weeks, lag_days=28)
    pd.testing.assert_frame_equal(w1[w1.index <= cut], w2[w2.index <= cut])
    assert not w1[w1.index > cut + pd.Timedelta(weeks=6)].equals(w2[w2.index > cut + pd.Timedelta(weeks=6)])


def test_supply_panel_uses_alias_then_group_fallback():
    d = pd.concat([_daily(), _daily().assign(product="Mora", group="FRUTAS")])
    f = fortnight_totals(d)
    aliases = {"Papa capira": "Papa capira", "Borojó": "GROUP:FRUTAS", "Unknown": "Nope"}
    weeks = pd.date_range("2024-03-02", periods=4, freq="7D")
    panel = supply_panel(f, aliases, weeks, lag_days=28)
    assert set(panel) == {"Papa capira", "Borojó"}
    assert {"sup_tonnes_log", "sup_chg_prev", "sup_chg_yoy", "sup_total_chg_prev",
            "sup_total_chg_yoy"} <= set(panel["Borojó"].columns)
    assert "sup_period_end" not in panel["Borojó"].columns
