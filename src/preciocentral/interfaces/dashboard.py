"""Local Gradio dashboard (Spanish UI, plain language). Reads only files produced by the CLI:

    data/processed/prices.parquet, forecasts.parquet, drivers.parquet
    reports/backtest_results.csv (held-out window), reports/model_selection.csv,
    reports/supply_ablation.csv

Run:  python -m preciocentral.interfaces.dashboard   (http://127.0.0.1:7860)
"""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from preciocentral.adapters.explainers import drivers_text_es
from preciocentral.application.advice import LABELS, advise
from preciocentral.application.forecast_log import score

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"

MODEL_NAMES = {
    "naive": "Repetir el último precio",
    "seasonal_naive": "Igual que hace un año",
    "sarimax": "Estadístico (SARIMAX)",
    "lightgbm": "Aprendizaje automático (LightGBM)",
    "lightgbm_supply": "Aprendizaje automático + abastecimiento",
    "chronos": "IA de series de tiempo (Chronos)",
}

EDU_NOTE = ("⚠️ Proyecto educativo y personal, sin relación con el DANE ni con la Central Mayorista de Antioquia. Los pronósticos son estimaciones de modelos y pueden equivocarse: no son asesoría financiera ni de compra. Usalos bajo tu propio criterio.")

HOW_TO_READ = """
### Cómo leer este tablero

- **Precios:** son precios **al por mayor** por **kilo**, en pesos, de la Central Mayorista de Antioquia,
  publicados cada semana por el DANE (SIPSA). En una tienda o plaza el precio será más alto:
  **fíjate en el % de cambio**, no en el valor en pesos.
- **Precio esperado:** el valor más probable según el modelo.
- **Mínimo y máximo probable:** el rango donde debería caer el precio **8 de cada 10 veces**.
  Si el rango es muy ancho, el modelo está poco seguro.
- **Error típico:** en pruebas con datos pasados, el modelo se equivocó en promedio **cerca de 6%**
  para la semana siguiente y **cerca de 14%** a 4 semanas. Por eso un cambio menor a 5% se toma como "estable".
- **Las sugerencias** son una guía práctica, no una garantía ni una asesoría financiera.
"""


def load():
    prices = pd.read_parquet(PROC / "prices.parquet")
    fc = pd.read_parquet(PROC / "forecasts.parquet")
    drv = pd.read_parquet(PROC / "drivers.parquet") if (PROC / "drivers.parquet").exists() else pd.DataFrame()
    bt = pd.read_csv(REP / "backtest_results.csv") if (REP / "backtest_results.csv").exists() else pd.DataFrame()
    sel = pd.read_csv(REP / "model_selection.csv") if (REP / "model_selection.csv").exists() else pd.DataFrame()
    return prices, fc, drv, bt, sel


def load_ablation() -> pd.DataFrame:
    f = REP / "supply_ablation.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def cop(v) -> str:
    return "$" + f"{v:,.0f}".replace(",", ".")


def model_name(m: str) -> str:
    return MODEL_NAMES.get(m, m)


def heldout_summary(bt: pd.DataFrame) -> pd.DataFrame:
    """Mean held-out error (%) and how often the range was right, per model and horizon."""
    if bt.empty:
        return pd.DataFrame()
    g = bt.groupby(["model", "horizon"]).agg(mape=("mape", "mean"), cov=("coverage_p10_p90", "mean")).reset_index()
    m = g.pivot(index="model", columns="horizon", values="mape").round(1)
    m.columns = [f"Error promedio a {c} sem. (%)" for c in m.columns]
    c = (g.pivot(index="model", columns="horizon", values="cov") * 100).round(0)
    c.columns = [f"Acierto del rango a {k} sem. (%)" for k in c.columns]
    out = pd.concat([m, c], axis=1).reset_index()
    out["model"] = out["model"].map(model_name)
    return out.rename(columns={"model": "Modelo"})


def advice_rows(fc: pd.DataFrame) -> pd.DataFrame:
    """One row per product with the 4-week suggestion."""
    f = fc[fc["selected"]]
    h4 = f[f["horizon"] == 4].set_index("product")
    rows = []
    for product, r in h4.iterrows():
        a = advise(r["latest_price"], r["p10"], r["p50"], r["p90"])
        rows.append({"product": product, "latest": r["latest_price"], "p50": r["p50"], "advice": a})
    return pd.DataFrame(rows).sort_values("product").reset_index(drop=True)


def overview_table(fc: pd.DataFrame) -> pd.DataFrame:
    f = fc[fc["selected"]]
    h1 = f[f["horizon"] == 1].set_index("product")
    adv = advice_rows(fc).set_index("product")
    out = pd.DataFrame({
        "Producto": h1.index,
        "Precio actual (por kg)": [cop(v) for v in h1["latest_price"]],
        "Semana próxima": [cop(v) for v in h1["p50"]],
        "Cambio semana próxima": ((h1["p50"] / h1["latest_price"] - 1) * 100).round(1).map("{:+.1f}%".format).values,
        "En 4 semanas": [cop(adv.loc[p, "p50"]) for p in h1.index],
        "Cambio en 4 semanas": [f"{adv.loc[p, 'advice'].change_pct:+.1f}%" for p in h1.index],
        "Sugerencia": [adv.loc[p, "advice"].label + (" (poco seguro)" if adv.loc[p, "advice"].uncertain else "")
                       for p in h1.index],
    })
    return out.sort_values("Producto").reset_index(drop=True)


def actions_markdown(fc: pd.DataFrame) -> str:
    adv = advice_rows(fc)
    blocks = {
        "buy": ("🔺 Comprar antes",
                "Se espera que **suban 5% o más**. Si comprás: abastecete o pactá precio ya. Si vendés: no rebajes."),
        "wait": ("🔻 Esperar y comprar poco",
                 "Se espera que **bajen 5% o más**. Si comprás: comprá por semana y en poca cantidad. "
                 "Si vendés: rotá el inventario rápido."),
        "steady": ("➖ Comprar normal",
                   "Cambios **menores a 5%**, dentro del error normal. Seguí tu rutina."),
    }
    out = []
    for key, (title, hint) in blocks.items():
        sub = adv[adv["advice"].map(lambda a: a.action) == key]
        sub = sub.assign(chg=sub["advice"].map(lambda a: a.change_pct)).sort_values("chg", ascending=(key == "wait"))
        out.append(f"### {title} ({len(sub)})\n{hint}\n")
        for r in sub.itertuples():
            flag = " · _poco seguro_" if r.advice.uncertain else ""
            out.append(f"- **{r.product}**: {r.advice.change_pct:+.1f}% "
                       f"({cop(r.latest)} → {cop(r.p50)} por kg){flag}")
        out.append("")
    return "\n".join(out)


def history_view(prices: pd.DataFrame, log_path: Path = ROOT / "data" / "forecast_log.csv"):
    """Past forecasts vs the real price once SIPSA publishes it. Returns (summary markdown, table)."""
    if not log_path.exists():
        return "Todavía no hay predicciones guardadas.", pd.DataFrame()
    s = score(pd.read_csv(log_path, parse_dates=["origin", "target_date"]), prices)
    done = s[s["actual"].notna()]
    pending = len(s) - len(done)
    if len(done):
        err = done["error_pct"].abs().mean()
        hit = done["in_range"].astype(float).mean()
        head = (f"**{len(done)} predicciones ya se pueden comparar** con el precio real. "
                f"Error promedio: **{err:.1f}%**. El precio real cayó dentro del rango probable "
                f"**{hit:.0%}** de las veces (lo ideal es cerca de 80%). ")
    else:
        head = "Todavía no llegó ningún precio real para comparar. "
    head += (f"Quedan **{pending}** predicciones esperando su dato. Se completan solas cada vez que "
             f"se corre el pipeline con datos nuevos del DANE.")
    t = s.sort_values(["target_date", "product", "horizon"], ascending=[False, True, True])
    out = pd.DataFrame({
        "Hecha el": t["origin"].dt.date.astype(str),
        "Para la semana del": t["target_date"].dt.date.astype(str),
        "Producto": t["product"],
        "Semanas adelante": t["horizon"],
        "Precio esperado": [cop(v) for v in t["p50"]],
        "Rango probable": [f"{cop(a)} a {cop(b)}" for a, b in zip(t["p10"], t["p90"])],
        "Precio real": [cop(v) if pd.notna(v) else "pendiente" for v in t["actual"]],
        "Error": [f"{v:+.1f}%" if pd.notna(v) else "" for v in t["error_pct"]],
        "¿Dentro del rango?": ["" if pd.isna(v) else ("sí" if v else "no") for v in t["in_range"]],
    })
    return head, out


def chart(prices, fc, product, years):
    hist = prices[prices["product"] == product].sort_values("date")
    hist = hist[hist["date"] >= hist["date"].max() - pd.Timedelta(weeks=52 * years)]
    f = fc[(fc["product"] == product) & fc["selected"]].sort_values("horizon")
    last = hist.iloc[-1]
    x = [last["date"]] + list(f["target_date"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["max"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["min"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(120,120,120,0.15)", name="Precio más bajo y más alto de cada semana"))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["mean"], name="Precio promedio semanal",
                             line=dict(color="#2a6f97")))
    fig.add_trace(go.Scatter(x=x, y=[last["mean"]] + list(f["p90"]), line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=[last["mean"]] + list(f["p10"]), fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(230,126,34,0.25)", name="Rango probable (8 de cada 10 veces)"))
    fig.add_trace(go.Scatter(x=x, y=[last["mean"]] + list(f["p50"]), name="Precio esperado",
                             line=dict(color="#e67e22", dash="dash"), mode="lines+markers"))
    fig.update_layout(title=f"{product} — Central Mayorista de Antioquia (pesos por kilo)", height=460,
                      margin=dict(l=40, r=20, t=50, b=40), legend=dict(orientation="h", y=-0.15),
                      yaxis_title="Pesos por kilo", separators=",.")
    return fig


def build_app():
    prices, fc, drv, bt, sel = load()
    products = sorted(fc["product"].unique())
    origin = pd.Timestamp(fc["origin"].max()).date()
    adv = advice_rows(fc).set_index("product")

    def product_view(product, years):
        f = fc[(fc["product"] == product) & fc["selected"]].sort_values("horizon")
        table = pd.DataFrame({
            "Semana del": f["target_date"].dt.date.astype(str),
            "Semanas adelante": f["horizon"],
            "Mínimo probable": [cop(v) for v in f["p10"]],
            "Precio esperado": [cop(v) for v in f["p50"]],
            "Máximo probable": [cop(v) for v in f["p90"]],
            "Cambio vs hoy": ((f["p50"] / f["latest_price"] - 1) * 100).round(1).map("{:+.1f}%".format),
        })
        a = adv.loc[product, "advice"]
        conf = ("\n\n⚠️ **Poco seguro:** el rango probable es muy ancho. Tomalo como una pista y "
                "confirmá precios con tu proveedor antes de decisiones grandes.") if a.uncertain else ""
        advice_md = (f"## Sugerencia: {a.label}\n{a.summary}\n\n- {a.buyer}\n- {a.seller}{conf}")

        d = drv[drv["product"] == product] if len(drv) else pd.DataFrame()
        if len(d):
            d = d.reindex(d["shap"].abs().sort_values(ascending=False).index).head(3)
            why = drivers_text_es([(r.feature, r.shap, r.value) for r in d.itertuples()])
            why_md = f"### ¿Por qué?\nLo que más pesa en el pronóstico: {why}."
        else:
            why_md = ""

        note = ""
        s = sel[sel["product"] == product]
        if len(s):
            r = s.iloc[0]
            better = r["improvement_pct"]
            if r["model"] in ("naive", "seasonal_naive"):
                vs = "para este producto ningún modelo más complejo logró superar a este método simple"
            elif better > 0:
                vs = f"es **{better:.0f}% más preciso** que simplemente repetir el precio anterior"
            else:
                vs = "**no logra ser más preciso** que simplemente repetir el precio anterior"
            note = (f"### ¿Qué tan confiable es?\nMétodo usado: **{model_name(r['model'])}**. "
                    f"En pruebas con datos pasados se equivocó en promedio **{r['mape']:.0f}%** "
                    f"(unos {cop(r['mae'])} por kilo), el rango acertó **{r['coverage']:.0%}** de las veces, "
                    f"y {vs}.")
        return chart(prices, fc, product, years), advice_md, table, f"{why_md}\n\n{note}"

    with gr.Blocks(title="PrecioCentral Medellín") as app:
        gr.Markdown(f"# PrecioCentral Medellín\nPronóstico semanal de precios al por mayor en la Central "
                    f"Mayorista de Antioquia (datos del DANE). Último dato: semana del **{origin}**. "
                    f"Son estimaciones, no promesas.\n\n> {EDU_NOTE}")
        with gr.Tab("Qué hacer"):
            gr.Markdown("Sugerencias para las próximas **4 semanas**. Tocá la pestaña *Producto* para ver el detalle.")
            gr.Markdown(actions_markdown(fc))
        with gr.Tab("Producto"):
            with gr.Row():
                dd = gr.Dropdown(products, value=products[0], label="Producto")
                yrs = gr.Slider(1, 14, value=3, step=1, label="Años de historia en el gráfico")
            adv_md = gr.Markdown()
            plot = gr.Plot()
            tbl = gr.Dataframe(label="Pronóstico (pesos por kilo)")
            md = gr.Markdown()
            for comp in (dd, yrs):
                comp.change(product_view, [dd, yrs], [plot, adv_md, tbl, md])
            app.load(product_view, [dd, yrs], [plot, adv_md, tbl, md])
        with gr.Tab("Todos los productos"):
            gr.Dataframe(overview_table(fc), label="Resumen de los 20 productos")
        with gr.Tab("Historial"):
            gr.Markdown("Cada pronóstico se guarda tal como se hizo, y cuando el DANE publica el precio real "
                        "de esa semana se compara acá. Así se ve si el modelo acierta en la vida real.")
            h_md, h_tbl = history_view(prices)
            gr.Markdown(h_md)
            gr.Dataframe(h_tbl, label="Predicción vs precio real")
        with gr.Tab("Qué tan confiable es"):
            gr.Markdown("Resultados de probar los modelos con **datos pasados que no usaron para aprender**. "
                        "\"Error promedio\" = cuánto se equivocó en promedio. "
                        "\"Acierto del rango\" = qué tan seguido el precio real cayó dentro del rango probable "
                        "(lo ideal es cerca de 80%).")
            if len(bt):
                gr.Dataframe(heldout_summary(bt), label="Error y acierto por método")
            if len(sel):
                s2 = sel.copy()
                s2["model"] = s2["model"].map(model_name)
                gr.Dataframe(s2.round(2), label="Método elegido por producto (detalle técnico)")
            abl = load_ablation()
            if len(abl):
                gr.Dataframe(abl.round(2), label="¿Sirve sumar datos de abastecimiento? (detalle técnico)")
        with gr.Tab("Cómo leer esto"):
            gr.Markdown(HOW_TO_READ)
    return app


def main():
    port = int(os.environ.get("PORT", 7860))
    build_app().launch(server_name="127.0.0.1", server_port=port)


if __name__ == "__main__":
    main()
