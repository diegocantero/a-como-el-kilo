"""Parser tests against real DANE SIPSA weekly annexes (tests/fixtures)."""
from datetime import date
from pathlib import Path

import pytest

from preciocentral.adapters.sipsa_excel import parse_annex, parse_week_label, week_from_filename
from preciocentral.domain.models import TARGET_MARKET

FX = Path(__file__).parent / "fixtures"


def _row(df, product):
    r = df[(df["product"] == product) & (df["market"] == TARGET_MARKET)]
    assert len(r) == 1, f"{product}: {len(r)} rows"
    return r.iloc[0]


@pytest.mark.parametrize(
    "fname, week, product, mn, mx, mean",
    [
        ("sipsa_2012_formatA.xls", date(2012, 11, 10), "Acelga", 867, 1000, 962),
        ("sipsa_2015_formatA.xls", date(2015, 9, 26), "Acelga", 800, 1000, 948),
        ("sipsa_2018_formatB.xlsx", date(2018, 12, 1), "Acelga", 1500, 2000, 1617),
        ("sipsa_2026_formatB.xlsx", date(2026, 11, 28), "Acelga", 2000, 2600, 2283),
        ("sipsa_2026_formatB.xlsx", date(2026, 11, 28), "Ajo", 10000, 12500, 11194),
    ],
)
def test_parse_known_values(fname, week, product, mn, mx, mean):
    df = parse_annex(FX / fname, fallback_week=week)
    assert set(df.columns) >= {"date", "product", "category", "market", "min", "max", "mean"}
    r = _row(df, product)
    assert (r["min"], r["max"], r["mean"]) == (mn, mx, mean)
    assert r["date"].date() == week
    assert r["category"] == "Verduras y hortalizas"


@pytest.mark.parametrize("fname", ["sipsa_2012_formatA.xls", "sipsa_2015_formatA.xls",
                                   "sipsa_2018_formatB.xlsx", "sipsa_2026_formatB.xlsx"])
def test_parse_structure(fname):
    df = parse_annex(FX / fname, fallback_week=date(2000, 1, 1))
    medellin = df[df["market"] == TARGET_MARKET]
    assert len(medellin) > 100  # many products per week at the Central Mayorista
    assert (medellin["min"] <= medellin["mean"]).all()
    assert (medellin["mean"] <= medellin["max"]).all()
    # accents decoded correctly (no replacement characters)
    assert not df["product"].str.contains("�").any()
    assert not df["market"].str.contains("�").any()
    # several categories detected
    assert medellin["category"].nunique() >= 6
    assert not medellin.duplicated(["product", "market"]).any()


def test_in_file_date_wins_over_fallback():
    df = parse_annex(FX / "sipsa_2026_formatB.xlsx", fallback_week=date(2000, 1, 1))
    assert df["date"].dt.date.unique().tolist() == [date(2026, 11, 28)]


@pytest.mark.parametrize(
    "label, year, expected",
    [
        ("22 de diciembre al 28 de diciembre", 2012, date(2012, 12, 22)),
        ("14 al 20 de diciembre de 2013", 2013, date(2013, 12, 14)),
        ("30 de noviembre al 6 de diciembre de 2013", 2013, date(2013, 11, 30)),
        ("Consultar Anexo SIPSA - 08 de diciembre al 14 de diciembre de 2018", 2018, date(2018, 12, 8)),
        ("27 de diciembre al 2 de enero de 2016", 2016, date(2015, 12, 26)),  # snapped to Saturday
        ("Boletín semanal precios mayoristas - 28 de noviembre al 4 de diciembre de 2026", 2026,
         date(2026, 11, 28)),
        ("sin fecha", 2020, None),
    ],
)
def test_parse_week_label(label, year, expected):
    assert parse_week_label(label, year) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Sem_26dic_31dic_2015.xls", date(2015, 12, 26)),
        ("Anexo_Bol_Semanal_oct19_2013.xls", date(2013, 10, 19)),
        ("Anexo_Bol_Semanal_SIPSA_Noviembre_16_2012.xls", date(2012, 11, 10)),
        ("anex-SIPSASemanal-30dic-05ene-2024.xlsx", date(2023, 12, 30)),
        ("Anexo_Bol_Semanal_sept23_2013.xls", date(2013, 9, 21)),
        ("Anexo_Bol_Semanal_100may10_2014.xls", date(2014, 5, 10)),
        ("Sem_27dic_02ne_2015.xls", date(2014, 12, 27)),
        ("Sem_31dic_2016_6ene_2017.xls", date(2016, 12, 31)),
        ("nothing.xls", None),
    ],
)
def test_week_from_filename(name, expected):
    assert week_from_filename(name) == expected


def test_label_with_a_and_dash_separators():
    assert parse_week_label("Anexo 19 de octubre a 25 de octubre de 2013", 2013) == date(2013, 10, 19)
    assert parse_week_label("24 de febrero de 2024 - 01 de marzo de 2024", 2024) == date(2024, 2, 24)
