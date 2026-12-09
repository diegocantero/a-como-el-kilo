"""Colombian calendar features at the SIPSA weekly grain (weeks start on Saturday).

All of these are deterministic and known in advance, so using them for the
*target* week is not leakage.
"""
from __future__ import annotations

import holidays
import pandas as pd
from dateutil.easter import easter


from preciocentral.domain.models import week_start_of as _wso


def week_start_of(ts) -> pd.Timestamp:
    return pd.Timestamp(_wso(pd.Timestamp(ts)))


class ColombianCalendar:
    def weekly(self, weeks: pd.DatetimeIndex) -> pd.DataFrame:
        weeks = pd.DatetimeIndex(weeks)
        years = range(weeks.min().year - 1, weeks.max().year + 2)
        co = holidays.country_holidays("CO", years=list(years))
        rows = []
        for w in weeks:
            days = pd.date_range(w, periods=7, freq="D")
            e = pd.Timestamp(easter(w.year))
            holy_start = e - pd.Timedelta(days=8)  # Saturday before Palm Sunday
            rows.append({
                "week_of_year": int((w + pd.Timedelta(days=3)).isocalendar().week),
                "month": (w + pd.Timedelta(days=3)).month,
                "holidays": sum(d.date() in co for d in days),
                "long_weekend": int(any(d.date() in co and d.weekday() == 0 for d in days)),
                "paydays": sum(d.day in (15, 30) or (d.month == 2 and d.day == 28) for d in days),
                "semana_santa": int(any(holy_start <= d <= e for d in days)),
                "december": int(any(d.month == 12 for d in days)),
                # Feria de las Flores: roughly the first ~10 days of August
                "feria_flores": int(any(d.month == 8 and d.day <= 12 for d in days)),
                # Andean bimodal rainy seasons: Apr-May and Oct-Nov
                "rainy_season": int((w + pd.Timedelta(days=3)).month in (4, 5, 10, 11)),
            })
        return pd.DataFrame(rows, index=weeks)
