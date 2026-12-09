import pandas as pd

from preciocentral.application.ingest import canonical_products, resolve_week_collisions


def _df(week, file, src, value):
    return pd.DataFrame({"date": [pd.Timestamp(week)], "product": ["Papa"], "category": ["c"],
                         "market": ["m"], "min": [value], "max": [value], "mean": [value],
                         "source_file": [file], "date_source": [src]})


def test_collision_moves_catalog_dated_file_to_empty_neighbour_week():
    frames = [
        _df("2013-11-23", "a.xls", "catalog", 100),
        _df("2013-11-30", "b.xls", "catalog", 110),
        _df("2013-11-30", "c.xls", "file", 120),  # in-file date wins the slot
    ]
    out, log = resolve_week_collisions(frames)
    weeks = dict(zip(out["source_file"], out["date"].dt.strftime("%Y-%m-%d")))
    assert weeks["c.xls"] == "2013-11-30"
    assert weeks["b.xls"] == "2013-12-07"  # next week was empty
    assert len(log) == 1


def test_identical_duplicate_files_are_dropped():
    frames = [_df("2014-01-04", "a.xls", "catalog", 100), _df("2014-01-04", "b.xls", "catalog", 100)]
    out, _ = resolve_week_collisions(frames)
    assert len(out) == 1


def test_canonical_products_merge_case_and_accents_using_latest_label():
    df = pd.DataFrame({"date": pd.to_datetime(["2013-01-05", "2024-01-06"]),
                       "product": ["Papa Capira", "Papa capira"]})
    out = canonical_products(df, aliases={})
    assert out["product"].unique().tolist() == ["Papa capira"]


def test_choose_fallback_week_prefers_filename_when_catalog_disagrees():
    from datetime import date

    from preciocentral.application.ingest import choose_fallback_week

    assert choose_fallback_week(date(2015, 8, 22), date(2015, 8, 1)) == date(2015, 8, 22)
    assert choose_fallback_week(date(2013, 11, 23), date(2013, 11, 30)) == date(2013, 11, 30)
    assert choose_fallback_week(None, date(2013, 11, 30)) == date(2013, 11, 30)


def test_stale_in_file_title_is_moved_to_its_file_name_week():
    right = _df("2023-12-16", "16dic.xlsx", "file", 100).assign(alt_date=pd.Timestamp("2023-12-16"))
    stale = _df("2023-12-16", "30dic.xlsx", "file", 130).assign(alt_date=pd.Timestamp("2023-12-30"))
    for frames in ([right, stale], [stale, right]):
        out, _ = resolve_week_collisions(frames)
        weeks = dict(zip(out["source_file"], out["date"].dt.strftime("%Y-%m-%d")))
        assert weeks == {"16dic.xlsx": "2023-12-16", "30dic.xlsx": "2023-12-30"}
