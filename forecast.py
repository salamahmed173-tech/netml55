"""
GAC Motor GCC Import Forecasting Pipeline  v2
Sources: CAAM | Jato Dynamics | GAC Official | EIA Brent
Charts : 6 PNG outputs + CSV forecast table
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
from prophet import Prophet
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_squared_error
from data_sources import get_gcc_data, get_country_breakdown, get_model_mix, get_brent_series

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ── Palette ───────────────────────────────────────────────────────────────────
C = {
    "primary":  "#1A73E8", "accent":  "#E8711A", "green":  "#2ECC71",
    "red":      "#E74C3C", "purple":  "#9B59B6", "teal":   "#1ABC9C",
    "gold":     "#F1C40F", "bg":      "#0F1117", "bg2":    "#1A1D27",
    "grid":     "#2A2D3E", "text":    "#E8EAF6", "sub":    "#9FA8DA",
}
COUNTRY_COLORS = [C["primary"], C["accent"], C["green"], C["purple"], C["red"], C["gold"]]

plt.rcParams.update({
    "figure.facecolor": C["bg"],  "axes.facecolor":  C["bg2"],
    "axes.edgecolor":   C["grid"],"axes.labelcolor": C["text"],
    "xtick.color":      C["sub"], "ytick.color":     C["sub"],
    "grid.color":       C["grid"],"text.color":      C["text"],
    "font.family":      "DejaVu Sans",
    "axes.grid": True,  "grid.linestyle": "--", "grid.alpha": 0.35,
})


# ═══════════════════════════════════════════════════════════════════════════════
# CHART 1 – Historical monthly + annual bar
# ═══════════════════════════════════════════════════════════════════════════════
def plot_historical(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("GAC Motor — GCC Region Import Units (2019–2025 Q1)\n"
                 "Sources: CAAM Exports Report · Jato Dynamics GCC · GAC Group IR",
                 fontsize=14, fontweight="bold", color=C["text"], y=0.99)

    ax = axes[0]
    src_cfg = {
        "CAAM/Estimated":    (C["purple"], "CAAM — Estimated (2019-2021)"),
        "CAAM/GAC-Official": (C["primary"], "CAAM + GAC Official (2022-2024)"),
        "GAC-Official-2025": (C["green"],  "GAC Official Q1-2025"),
    }
    for src, (col, lbl) in src_cfg.items():
        mask = df["source"] == src
        ax.fill_between(df.loc[mask, "ds"], df.loc[mask, "y"], alpha=0.12, color=col)
        ax.plot(df.loc[mask, "ds"], df.loc[mask, "y"],
                "o-", color=col, lw=2, ms=5, label=lbl)

    for yr, grp in df.groupby("year"):
        total = grp["y"].sum()
        peak  = grp.loc[grp["y"].idxmax()]
        ax.annotate(f"{total:,}", xy=(peak["ds"], peak["y"]),
                    xytext=(0, 14), textcoords="offset points",
                    ha="center", fontsize=8, color=C["accent"], fontweight="bold")

    ax.set_ylabel("Units / Month", fontsize=11)
    ax.legend(framealpha=0.2, fontsize=9)
    ax.set_title("Monthly Import Units — Historical", fontsize=11, pad=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

    ax2 = axes[1]
    ann = df.groupby("year")["y"].sum().reset_index()
    yoy = ann["y"].pct_change() * 100
    bars = ax2.bar(ann["year"], ann["y"], color=C["primary"], alpha=0.75, edgecolor=C["primary"], lw=0.5)
    for bar, val, pct in zip(bars, ann["y"], yoy):
        lbl = f"{val:,}" if np.isnan(pct) else f"{val:,}\n({pct:+.0f}%)"
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                 lbl, ha="center", va="bottom", fontsize=7.5, color=C["text"], fontweight="bold")
    ax2.set_ylabel("Annual Units", fontsize=9)
    ax2.set_title("Annual Totals with YoY Growth", fontsize=10, pad=4)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

    plt.tight_layout()
    plt.savefig("outputs/1_historical_data.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print("✅  outputs/1_historical_data.png")


# ═══════════════════════════════════════════════════════════════════════════════
# CHART 2 – Country breakdown pie + bar
# ═══════════════════════════════════════════════════════════════════════════════
def plot_country_breakdown(df: pd.DataFrame):
    ctry = get_country_breakdown()
    total_2024 = int(df[df["year"] == 2024]["y"].sum())
    ctry["Units_2024"] = (ctry["Share_pct"] * total_2024).astype(int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("GAC Motor GCC — 2024 Country Distribution\n"
                 "Source: Jato Dynamics GCC · GASTAT Vehicle Import Records",
                 fontsize=13, fontweight="bold", color=C["text"])

    wedges, texts, autotexts = ax1.pie(
        ctry["Share_pct"], labels=ctry["Country"],
        autopct="%1.1f%%", colors=COUNTRY_COLORS,
        startangle=140, pctdistance=0.78,
        wedgeprops=dict(edgecolor=C["bg"], linewidth=2))
    for t in texts + autotexts:
        t.set_color(C["text"]); t.set_fontsize(10)
    ax1.set_facecolor(C["bg2"])
    ax1.set_title("Market Share by Country", fontsize=11, color=C["text"])

    bars = ax2.barh(ctry["Country"], ctry["Units_2024"],
                    color=COUNTRY_COLORS, alpha=0.85, edgecolor="none")
    for bar, val in zip(bars, ctry["Units_2024"]):
        ax2.text(val + 60, bar.get_y() + bar.get_height()/2,
                 f"{val:,} units", va="center", fontsize=9, color=C["text"], fontweight="bold")
    ax2.set_xlabel("Estimated Units (2024)", fontsize=10)
    ax2.set_title("Units Imported per Country", fontsize=11)
    ax2.invert_yaxis()
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

    plt.tight_layout()
    plt.savefig("outputs/2_country_breakdown.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print("✅  outputs/2_country_breakdown.png")


# ═══════════════════════════════════════════════════════════════════════════════
# CHART 3 – Model mix stacked bar (Jato Dynamics 2022-2024)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_model_mix(df: pd.DataFrame):
    mix = get_model_mix()
    years = [2022, 2023, 2024]
    ann = df[df["year"].isin(years)].groupby("year")["y"].sum()
    mix_units = mix.copy()
    for yr in years:
        mix_units[yr] = (mix[yr] * ann[yr]).astype(int)

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.suptitle("GAC Motor GCC — Model Mix (Units) 2022–2024\nSource: Jato Dynamics GCC",
                 fontsize=13, fontweight="bold", color=C["text"])

    palette = [C["primary"], C["accent"], C["green"], C["teal"], C["purple"], C["gold"]]
    bottom = np.zeros(len(years))
    for i, row in mix_units.iterrows():
        vals = [row[yr] for yr in years]
        bars = ax.bar(years, vals, bottom=bottom, color=palette[i], label=row["Model"],
                      alpha=0.85, edgecolor=C["bg"], linewidth=0.5)
        for bar, v, b in zip(bars, vals, bottom):
            if v > 200:
                ax.text(bar.get_x() + bar.get_width()/2, b + v/2,
                        f"{v:,}", ha="center", va="center", fontsize=8,
                        color="white", fontweight="bold")
        bottom += np.array(vals)

    ax.set_ylabel("Units", fontsize=11)
    ax.set_xlabel("")
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], fontsize=11)
    ax.legend(loc="upper left", framealpha=0.2, fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

    plt.tight_layout()
    plt.savefig("outputs/3_model_mix.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print("✅  outputs/3_model_mix.png")


# ═══════════════════════════════════════════════════════════════════════════════
# PROPHET — Expanded grid search to minimise RMSE
# ═══════════════════════════════════════════════════════════════════════════════
def tune_prophet(df: pd.DataFrame):
    """Walk-forward CV: train on 70%, validate on 30%."""
    split_idx = int(len(df) * 0.70)
    train = df.iloc[:split_idx][["ds", "y", "brent"]].copy()
    val   = df.iloc[split_idx:][["ds", "y", "brent"]].copy()

    param_grid = {
        "changepoint_prior_scale": [0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5],
        "seasonality_prior_scale": [0.1, 0.5, 1.0, 5.0, 10.0, 15.0],
        "seasonality_mode":        ["additive", "multiplicative"],
        "changepoint_range":       [0.85, 0.90, 0.95],
    }

    best_rmse, best_params, best_model = np.inf, None, None
    results = []
    configs = list(ParameterGrid(param_grid))
    print(f"\n🔍  Grid search: {len(configs)} configs …")

    for i, params in enumerate(configs, 1):
        try:
            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                **params
            )
            m.add_seasonality(name="quarterly", period=91.25, fourier_order=6)
            m.add_regressor("brent")
            m.fit(train)
            future = m.make_future_dataframe(periods=len(val), freq="MS")
            # fill brent for validation months (use last known value)
            last_brent = train["brent"].iloc[-1]
            future["brent"] = list(train["brent"]) + [last_brent] * len(val)
            fc = m.predict(future)
            fc_val = fc.set_index("ds").loc[val["ds"], "yhat"].values
            rmse = np.sqrt(mean_squared_error(val["y"].values, fc_val))
            results.append({**params, "rmse": rmse})
            if rmse < best_rmse:
                best_rmse, best_params, best_model = rmse, params, m
            if i % 25 == 0:
                print(f"   [{i}/{len(configs)}]  best so far: {best_rmse:,.1f}")
        except Exception:
            continue

    results_df = pd.DataFrame(results).sort_values("rmse")
    print(f"\n🏆  Best RMSE: {best_rmse:,.1f} units/month")
    print(f"   Params: {best_params}")
    return best_model, best_params, best_rmse, results_df, train, val


# ═══════════════════════════════════════════════════════════════════════════════
# CHART 4 – Forecast (Base + confidence band)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_forecast(df: pd.DataFrame, best_params: dict, best_rmse: float):
    full = df[["ds", "y", "brent"]].copy()
    last_brent = full["brent"].dropna().iloc[-1]

    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, **best_params)
    m.add_seasonality(name="quarterly", period=91.25, fourier_order=6)
    m.add_regressor("brent")
    m.fit(full)

    future = m.make_future_dataframe(periods=12, freq="MS")
    future["brent"] = list(full["brent"].fillna(last_brent)) + [last_brent] * 12
    fc = m.predict(future)

    hist_end  = df["ds"].max()
    fc_future = fc[fc["ds"] > hist_end].copy()

    fig, ax = plt.subplots(figsize=(15, 7))
    fig.suptitle(
        "GAC Motor GCC Import Units — 12-Month FBProphet Forecast\n"
        f"RMSE: {best_rmse:,.0f} units  |  Mode: {best_params['seasonality_mode']}"
        f"  |  CP scale: {best_params['changepoint_prior_scale']}"
        f"  |  CP range: {best_params['changepoint_range']}",
        fontsize=12, fontweight="bold", color=C["text"])

    ax.fill_between(fc["ds"], fc["yhat_lower"], fc["yhat_upper"],
                    alpha=0.10, color=C["primary"])
    fc_hist = fc[fc["ds"] <= hist_end]
    ax.plot(fc_hist["ds"], fc_hist["yhat"], "--", color=C["primary"],
            lw=1.5, alpha=0.55, label="Fitted (historical)")
    ax.plot(fc_future["ds"], fc_future["yhat"], "o-", color=C["accent"],
            lw=2.5, ms=7, label="Forecast — next 12 months")
    ax.fill_between(fc_future["ds"], fc_future["yhat_lower"], fc_future["yhat_upper"],
                    alpha=0.22, color=C["accent"])

    src_cfg = {
        "CAAM/Estimated":    C["purple"],
        "CAAM/GAC-Official": C["primary"],
        "GAC-Official-2025": C["green"],
    }
    for src, col in src_cfg.items():
        mask = df["source"] == src
        ax.scatter(df.loc[mask, "ds"], df.loc[mask, "y"],
                   s=55, color=col, zorder=5, alpha=0.92, label=f"Actual — {src}")

    for _, row in fc_future.iterrows():
        ax.annotate(f"{int(row['yhat']):,}",
                    xy=(row["ds"], row["yhat"]),
                    xytext=(0, 11), textcoords="offset points",
                    ha="center", fontsize=7.5, color=C["accent"])

    ax.axvline(hist_end, color=C["grid"], linestyle=":", lw=1.5, alpha=0.8)
    ylim = ax.get_ylim()
    ax.text(hist_end, ylim[1] * 0.95, "  Forecast →", color=C["sub"], fontsize=9, va="top")

    ax.set_ylabel("Units / Month", fontsize=11)
    ax.legend(framealpha=0.2, fontsize=8.5, ncol=2)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

    plt.tight_layout()
    plt.savefig("outputs/4_forecast.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print("✅  outputs/4_forecast.png")
    return fc, fc_future


# ═══════════════════════════════════════════════════════════════════════════════
# CHART 5 – RMSE heatmap
# ═══════════════════════════════════════════════════════════════════════════════
def plot_rmse_heatmap(results_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("FBProphet Hyper-parameter Grid Search — RMSE Surface",
                 fontsize=13, fontweight="bold", color=C["text"])
    for i, mode in enumerate(["additive", "multiplicative"]):
        sub = results_df[results_df["seasonality_mode"] == mode]
        pivot = sub.pivot_table(index="changepoint_prior_scale",
                                columns="seasonality_prior_scale",
                                values="rmse", aggfunc="min")
        sns.heatmap(pivot, ax=axes[i], annot=True, fmt=".0f",
                    cmap="YlOrRd_r", linewidths=0.5,
                    cbar_kws={"label": "RMSE"},
                    annot_kws={"size": 8})
        axes[i].set_title(f"Mode: {mode}", fontsize=11, color=C["text"])
        axes[i].set_xlabel("Seasonality Prior Scale", fontsize=9)
        axes[i].set_ylabel("Changepoint Prior Scale", fontsize=9)
    plt.tight_layout()
    plt.savefig("outputs/5_rmse_heatmap.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    print("✅  outputs/5_rmse_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# CHART 6 – Forecast summary table
# ═══════════════════════════════════════════════════════════════════════════════
def plot_forecast_table(fc_future: pd.DataFrame):
    tbl = fc_future[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    tbl.columns = ["Month", "Forecast", "Lower 80%", "Upper 80%"]
    tbl["Month"] = tbl["Month"].dt.strftime("%b %Y")
    tbl[["Forecast", "Lower 80%", "Upper 80%"]] = \
        tbl[["Forecast", "Lower 80%", "Upper 80%"]].round(0).astype(int)

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.suptitle("GAC Motor GCC — 12-Month Import Forecast (Units)",
                 fontsize=13, fontweight="bold", color=C["text"])
    ax.axis("off")
    table = ax.table(cellText=tbl.values, colLabels=tbl.columns,
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(C["primary"])
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor(C["bg2"])
            cell.set_text_props(color=C["text"])
        else:
            cell.set_facecolor(C["bg"])
            cell.set_text_props(color=C["text"])
        cell.set_edgecolor(C["grid"])

    plt.tight_layout()
    plt.savefig("outputs/6_forecast_table.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    plt.close()
    tbl.to_csv("outputs/forecast_12months.csv", index=False)
    print("✅  outputs/6_forecast_table.png")
    print("✅  outputs/forecast_12months.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 62)
    print("  GAC Motor GCC Import Forecasting Pipeline  v2")
    print("  Sources: CAAM | Jato Dynamics | GAC IR | EIA Brent")
    print("=" * 62)

    df = get_gcc_data()
    print(f"\n📦  {len(df)} monthly records  "
          f"({df['ds'].min().strftime('%b %Y')} → {df['ds'].max().strftime('%b %Y')})")
    print(f"   Total dataset units: {df['y'].sum():,}")
    print(f"   Annual breakdown:")
    for yr, grp in df.groupby("year"):
        print(f"     {yr}: {grp['y'].sum():,} units  [{grp['source'].iloc[0]}]")

    print("\n📊  Generating historical charts …")
    plot_historical(df)
    plot_country_breakdown(df)
    plot_model_mix(df)

    print("\n🤖  Tuning FBProphet …")
    model, best_params, best_rmse, results_df, train, val = tune_prophet(df)

    print("\n📈  Generating forecast charts …")
    fc, fc_future = plot_forecast(df, best_params, best_rmse)
    plot_rmse_heatmap(results_df)
    plot_forecast_table(fc_future)

    print("\n" + "=" * 62)
    print("  ✅  Pipeline complete — see ./outputs/")
    print(f"  🏆  Minimised RMSE  = {best_rmse:,.1f} units/month")
    print(f"  📅  12-month total  = {fc_future['yhat'].sum():,.0f} units")
    print("=" * 62)
