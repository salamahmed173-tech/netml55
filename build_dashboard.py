"""
Generates a fully self-contained interactive HTML dashboard (index.html)
for Netlify deployment using Plotly. No server required.
Run: python build_dashboard.py
Output: outputs/index.html

Netlify notes:
  - CmdStan is installed via cmdstanpy.install_cmdstan() in the build command.
  - CMDSTAN env var tells cmdstanpy where to find/install it.
  - outputs/ is the publish directory; _redirects handles SPA routing.
"""

import os, json, sys, warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from data_sources import get_gcc_data, get_country_breakdown, get_model_mix

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ── Netlify / CmdStanPy path setup ─────────────────────────────────────────────
# Honour the CMDSTAN env var set in netlify.toml so Prophet can find CmdStan
_cmdstan_path = os.environ.get("CMDSTAN", "")
if _cmdstan_path:
    try:
        import cmdstanpy
        cmdstanpy.set_cmdstan_path(_cmdstan_path)
        print(f"📌 CmdStan path set → {_cmdstan_path}")
    except Exception as _e:
        print(f"⚠️  Could not set CmdStan path: {_e}")

try:
    from prophet import Prophet
    from sklearn.model_selection import ParameterGrid
    from sklearn.metrics import mean_squared_error
    _PROPHET_AVAILABLE = True
except ImportError as _e:
    print(f"⚠️  Prophet not available: {_e}")
    _PROPHET_AVAILABLE = False

# ── Design tokens ──────────────────────────────────────────────────────────────
BG      = "#0F1117"
BG2     = "#1A1D27"
GRID    = "#2A2D3E"
TEXT    = "#E8EAF6"
SUB     = "#9FA8DA"
BLUE    = "#1A73E8"
ORANGE  = "#E8711A"
GREEN   = "#2ECC71"
PURPLE  = "#9B59B6"
RED     = "#E74C3C"

LAYOUT = dict(
    paper_bgcolor=BG, plot_bgcolor=BG2,
    font=dict(color=TEXT, family="Inter, system-ui, sans-serif"),
    xaxis=dict(gridcolor=GRID, showgrid=True),
    yaxis=dict(gridcolor=GRID, showgrid=True),
    legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID, borderwidth=1),
    margin=dict(l=60, r=40, t=60, b=50),
)

# ── Data ───────────────────────────────────────────────────────────────────────
df   = get_gcc_data()
ctry = get_country_breakdown()

# ── Prophet tuning ─────────────────────────────────────────────────────────────
def tune_and_forecast(df):
    split_idx = int(len(df) * 0.70)
    train = df.iloc[:split_idx][["ds", "y", "brent"]].copy()
    val   = df.iloc[split_idx:][["ds", "y", "brent"]].copy()
    last_brent = train["brent"].dropna().iloc[-1]

    param_grid = {
        "changepoint_prior_scale": [0.005, 0.01, 0.05, 0.1, 0.3, 0.5],
        "seasonality_prior_scale": [0.1, 0.5, 1.0, 5.0, 10.0],
        "seasonality_mode":        ["additive", "multiplicative"],
        "changepoint_range":       [0.85, 0.90, 0.95],
    }

    best_rmse, best_params = np.inf, None
    results = []
    configs = list(ParameterGrid(param_grid))
    print(f"🔍 Grid search over {len(configs)} configs…")

    for i, params in enumerate(configs, 1):
        try:
            m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                        daily_seasonality=False, **params)
            m.add_seasonality(name="quarterly", period=91.25, fourier_order=6)
            m.add_regressor("brent")
            m.fit(train)
            future = m.make_future_dataframe(periods=len(val), freq="MS")
            future["brent"] = list(train["brent"]) + [last_brent] * len(val)
            fc     = m.predict(future)
            fc_val = fc.set_index("ds").loc[val["ds"], "yhat"].values
            rmse   = np.sqrt(mean_squared_error(val["y"].values, fc_val))
            results.append({**params, "rmse": rmse})
            if rmse < best_rmse:
                best_rmse, best_params = rmse, params
            if i % 20 == 0:
                print(f"  [{i}/{len(configs)}] best RMSE so far: {best_rmse:,.1f}")
        except Exception:
            continue

    # Refit on full data with best params
    full = df[["ds", "y", "brent"]].copy()
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, **best_params)
    m.add_seasonality(name="quarterly", period=91.25, fourier_order=6)
    m.add_regressor("brent")
    m.fit(full)
    future = m.make_future_dataframe(periods=12, freq="MS")
    future["brent"] = list(full["brent"].fillna(last_brent)) + [last_brent] * 12
    fc = m.predict(future)
    return fc, best_params, best_rmse, pd.DataFrame(results)

# ── Run forecast (graceful fallback if Prophet fails) ─────────────────────────
total_2024 = int(df[df["year"]==2024]["y"].sum())
total_all  = int(df["y"].sum())

if _PROPHET_AVAILABLE:
    print("🤖 Tuning FBProphet…")
    try:
        fc, best_params, best_rmse, results_df = tune_and_forecast(df)
        hist_end        = df["ds"].max()
        fc_future       = fc[fc["ds"] > hist_end].copy()
        fc_hist         = fc[fc["ds"] <= hist_end].copy()
        annual_forecast = int(fc_future["yhat"].sum())
        print(f"🏆 Best RMSE: {best_rmse:,.1f}  |  Forecast total: {annual_forecast:,}")
        _FORECAST_OK = True
    except Exception as _fe:
        print(f"❌ Prophet tuning failed: {_fe}", file=sys.stderr)
        _FORECAST_OK = False
else:
    _FORECAST_OK = False

if not _FORECAST_OK:
    # Create empty placeholders so the HTML build still succeeds
    # (pandas is already imported at the top of this file)
    hist_end        = df["ds"].max()
    fc_future       = pd.DataFrame(columns=["ds","yhat","yhat_lower","yhat_upper"])
    fc_hist         = df[["ds","y"]].rename(columns={"y":"yhat"})
    fc_hist["yhat_lower"] = fc_hist["yhat"]
    fc_hist["yhat_upper"] = fc_hist["yhat"]
    best_params     = {"seasonality_mode": "N/A", "changepoint_prior_scale": "N/A"}
    best_rmse       = float("nan")
    annual_forecast = 0
    results_df      = pd.DataFrame()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Historical monthly trend
# ══════════════════════════════════════════════════════════════════════════════
src_colors = {
    "CAAM/Estimated":    PURPLE,
    "CAAM/GAC-Official": BLUE,
    "GAC-Official-2025": GREEN,
}
fig1 = go.Figure()
for src, color in src_colors.items():
    mask = df["source"] == src
    sub  = df[mask]
    fig1.add_trace(go.Scatter(
        x=sub["ds"], y=sub["y"], mode="lines+markers",
        name=src, line=dict(color=color, width=2),
        marker=dict(size=6),
        hovertemplate="<b>%{x|%b %Y}</b><br>Units: %{y:,}<extra></extra>",
    ))
fig1.update_layout(**LAYOUT,
    title=dict(text="GAC Motor — Monthly GCC Imports (CAAM · Jato Dynamics · GAC Official)",
               font=dict(size=15)),
    yaxis_title="Units / Month",
)
fig1_json = fig1.to_json()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Annual bar + country pie (subplots)
# ══════════════════════════════════════════════════════════════════════════════
ann   = df.groupby("year")["y"].sum().reset_index()
total_2024_val = int(df[df["year"]==2024]["y"].sum())
ctry["Units_2024"] = (ctry["Share_pct"] * total_2024_val).astype(int)

fig2 = make_subplots(
    rows=1, cols=2,
    specs=[[{"type":"bar"},{"type":"pie"}]],
    subplot_titles=["Annual Import Totals","2024 GCC Country Split"],
)
fig2.add_trace(go.Bar(
    x=ann["year"].astype(str), y=ann["y"],
    marker_color=BLUE, opacity=0.85,
    text=ann["y"].apply(lambda v: f"{v:,}"),
    textposition="outside",
    hovertemplate="Year: %{x}<br>Units: %{y:,}<extra></extra>",
), row=1, col=1)
fig2.add_trace(go.Pie(
    labels=ctry["Country"], values=ctry["Units_2024"],
    hole=0.4,
    marker=dict(colors=[BLUE, ORANGE, GREEN, PURPLE, RED, "#F39C12"]),
    hovertemplate="<b>%{label}</b><br>Units: %{value:,}<br>Share: %{percent}<extra></extra>",
), row=1, col=2)
fig2.update_layout(**LAYOUT,
    title=dict(text="GAC Motor GCC — Annual Volumes & Country Distribution",
               font=dict(size=15)),
    showlegend=True,
)
fig2_json = fig2.to_json()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Forecast
# ══════════════════════════════════════════════════════════════════════════════
fig3 = go.Figure()

# confidence band
fig3.add_trace(go.Scatter(
    x=pd.concat([fc_future["ds"], fc_future["ds"][::-1]]),
    y=pd.concat([fc_future["yhat_upper"], fc_future["yhat_lower"][::-1]]),
    fill="toself", fillcolor="rgba(232,113,26,0.15)",
    line=dict(color="rgba(0,0,0,0)"),
    name="80% Confidence Band", showlegend=True,
    hoverinfo="skip",
))
# historical actuals
for src, color in src_colors.items():
    mask = df["source"] == src
    sub  = df[mask]
    fig3.add_trace(go.Scatter(
        x=sub["ds"], y=sub["y"], mode="markers",
        name=f"Actual — {src}",
        marker=dict(color=color, size=7),
        hovertemplate="<b>%{x|%b %Y}</b><br>Actual: %{y:,}<extra></extra>",
    ))
# fitted
fig3.add_trace(go.Scatter(
    x=fc_hist["ds"], y=fc_hist["yhat"],
    mode="lines", name="Fitted",
    line=dict(color=BLUE, width=1.5, dash="dash"),
    hovertemplate="<b>%{x|%b %Y}</b><br>Fitted: %{y:,}<extra></extra>",
))
# forecast
fig3.add_trace(go.Scatter(
    x=fc_future["ds"], y=fc_future["yhat"],
    mode="lines+markers+text",
    name="Forecast (12 months)",
    line=dict(color=ORANGE, width=2.5),
    marker=dict(size=9, color=ORANGE),
    text=fc_future["yhat"].apply(lambda v: f"{int(v):,}"),
    textposition="top center",
    textfont=dict(size=9, color=ORANGE),
    hovertemplate="<b>%{x|%b %Y}</b><br>Forecast: %{y:,}<extra></extra>",
))
# vertical divider
fig3.add_vline(x=hist_end.timestamp()*1000, line_dash="dot",
               line_color=GRID, annotation_text=" Forecast →",
               annotation_font_color=SUB)

fig3.update_layout(**LAYOUT,
    title=dict(
        text=(f"12-Month FBProphet Forecast | Best RMSE: {best_rmse:,.0f} units  "
              f"| Mode: {best_params['seasonality_mode']} | CP: {best_params['changepoint_prior_scale']}"),
        font=dict(size=14)),
    yaxis_title="Units / Month",
)
fig3_json = fig3.to_json()

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — RMSE heatmap (additive mode only for clarity)
# ══════════════════════════════════════════════════════════════════════════════
sub_add = results_df[results_df["seasonality_mode"]=="additive"]
pivot   = sub_add.pivot_table(
    index="changepoint_prior_scale",
    columns="seasonality_prior_scale",
    values="rmse", aggfunc="min").round(0)

fig4 = go.Figure(go.Heatmap(
    z=pivot.values,
    x=[str(c) for c in pivot.columns],
    y=[str(r) for r in pivot.index],
    colorscale="YlOrRd_r",
    text=pivot.values.astype(int),
    texttemplate="%{text:,}",
    hovertemplate="CP: %{y}<br>Seas: %{x}<br>RMSE: %{z:,.0f}<extra></extra>",
    colorbar=dict(title="RMSE", tickfont=dict(color=TEXT)),
))
fig4.update_layout(**LAYOUT,
    title=dict(text="Grid Search RMSE — Changepoint vs Seasonality Prior Scale (Additive Mode)",
               font=dict(size=14)),
    xaxis_title="Seasonality Prior Scale",
    yaxis_title="Changepoint Prior Scale",
)
fig4_json = fig4.to_json()

# ══════════════════════════════════════════════════════════════════════════════
# FORECAST TABLE DATA
# ══════════════════════════════════════════════════════════════════════════════
tbl_rows = []
for _, r in fc_future.iterrows():
    tbl_rows.append({
        "Month":      r["ds"].strftime("%b %Y"),
        "Forecast":   f"{int(r['yhat']):,}",
        "Lower 80%":  f"{int(r['yhat_lower']):,}",
        "Upper 80%":  f"{int(r['yhat_upper']):,}",
        "MoM Growth": ""
    })
# compute MoM growth
prev = df["y"].iloc[-1]
for i, row in enumerate(tbl_rows):
    curr = int(row["Forecast"].replace(",",""))
    pct  = (curr - prev) / prev * 100
    tbl_rows[i]["MoM Growth"] = f"{'+'if pct>0 else ''}{pct:.1f}%"
    prev = curr

# save CSV
fc_future_out = fc_future[["ds","yhat","yhat_lower","yhat_upper"]].copy()
fc_future_out.columns = ["Month","Forecast","Lower_80pct","Upper_80pct"]
fc_future_out["Month"] = fc_future_out["Month"].dt.strftime("%b %Y")
fc_future_out.to_csv("outputs/forecast_12months.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# BUILD index.html
# ══════════════════════════════════════════════════════════════════════════════
table_rows_html = "\n".join([
    f"""<tr>
      <td>{r['Month']}</td>
      <td class="num">{r['Forecast']}</td>
      <td class="num muted">{r['Lower 80%']}</td>
      <td class="num muted">{r['Upper 80%']}</td>
      <td class="{'pos' if '+' in r['MoM Growth'] else 'neg'}">{r['MoM Growth']}</td>
    </tr>"""
    for r in tbl_rows
])

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>GAC Motor GCC Forecasting — netML</title>
  <meta name="description" content="GAC Motor GCC region import units forecasting dashboard using CAAM, Jato Dynamics data and FBProphet."/>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    :root {{
      --bg:     #0F1117;
      --bg2:    #1A1D27;
      --bg3:    #22253A;
      --border: #2A2D3E;
      --text:   #E8EAF6;
      --sub:    #9FA8DA;
      --blue:   #1A73E8;
      --orange: #E8711A;
      --green:  #2ECC71;
      --red:    #E74C3C;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: var(--bg);
      color: var(--text);
      font-family: 'Inter', system-ui, sans-serif;
      min-height: 100vh;
    }}

    /* ── Header ── */
    header {{
      background: linear-gradient(135deg, #0D1B4B 0%, #1A2E6B 50%, #0F1117 100%);
      border-bottom: 1px solid var(--border);
      padding: 2.5rem 2rem 2rem;
    }}
    .header-inner {{
      max-width: 1400px; margin: 0 auto;
    }}
    .badge {{
      display: inline-block;
      background: rgba(26,115,232,0.2);
      border: 1px solid var(--blue);
      color: var(--blue);
      padding: 0.25rem 0.75rem;
      border-radius: 20px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      margin-bottom: 0.75rem;
    }}
    h1 {{
      font-size: clamp(1.6rem, 3vw, 2.4rem);
      font-weight: 700;
      line-height: 1.2;
      background: linear-gradient(90deg, #E8EAF6, #9FA8DA);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .subtitle {{
      color: var(--sub);
      margin-top: 0.5rem;
      font-size: 0.95rem;
      font-weight: 400;
    }}
    .source-pills {{
      display: flex; flex-wrap: wrap; gap: 0.5rem;
      margin-top: 1rem;
    }}
    .pill {{
      background: var(--bg3);
      border: 1px solid var(--border);
      padding: 0.25rem 0.7rem;
      border-radius: 12px;
      font-size: 0.75rem;
      color: var(--sub);
    }}
    .pill span {{ color: var(--blue); font-weight: 600; }}

    /* ── KPIs ── */
    .kpi-row {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      max-width: 1400px; margin: 1.5rem auto;
      padding: 0 1.5rem;
    }}
    .kpi {{
      background: var(--bg2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem 1.5rem;
      transition: border-color 0.2s;
    }}
    .kpi:hover {{ border-color: var(--blue); }}
    .kpi-label {{ font-size: 0.75rem; color: var(--sub); font-weight: 500;
                  text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.9rem; font-weight: 700; margin: 0.3rem 0 0.1rem;
                  color: var(--text); }}
    .kpi-sub   {{ font-size: 0.78rem; color: var(--green); }}
    .kpi-sub.warn {{ color: var(--orange); }}

    /* ── Charts ── */
    main {{ max-width: 1400px; margin: 0 auto; padding: 0 1.5rem 3rem; }}
    .chart-card {{
      background: var(--bg2);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.25rem;
      margin-bottom: 1.5rem;
      transition: box-shadow 0.2s;
    }}
    .chart-card:hover {{ box-shadow: 0 0 0 1px var(--blue) inset; }}
    .chart-card h2 {{
      font-size: 0.85rem; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--sub); margin-bottom: 0.75rem;
    }}
    .plotly-chart {{ width: 100%; height: 420px; }}
    .plotly-chart.tall {{ height: 480px; }}

    /* ── Table ── */
    .table-wrap {{ overflow-x: auto; }}
    table {{
      width: 100%; border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th {{
      background: rgba(26,115,232,0.15);
      color: var(--blue); font-weight: 600;
      padding: 0.75rem 1rem; text-align: left;
      border-bottom: 1px solid var(--border);
      font-size: 0.78rem; text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    td {{
      padding: 0.65rem 1rem;
      border-bottom: 1px solid rgba(42,45,62,0.5);
    }}
    tr:hover td {{ background: rgba(255,255,255,0.03); }}
    .num   {{ font-variant-numeric: tabular-nums; text-align: right; }}
    .muted {{ color: var(--sub); }}
    .pos   {{ color: var(--green); font-weight: 600; text-align: right; }}
    .neg   {{ color: var(--red);   font-weight: 600; text-align: right; }}

    /* ── Footer ── */
    footer {{
      text-align: center;
      padding: 2rem;
      color: var(--sub);
      font-size: 0.78rem;
      border-top: 1px solid var(--border);
    }}
    footer a {{ color: var(--blue); text-decoration: none; }}
    @media (max-width: 640px) {{
      .plotly-chart {{ height: 320px; }}
      .plotly-chart.tall {{ height: 360px; }}
    }}
  </style>
</head>
<body>

<header>
  <div class="header-inner">
    <div class="badge">🚗 ML Forecasting Dashboard</div>
    <h1>GAC Motor — GCC Region Import Units</h1>
    <p class="subtitle">
      Demand forecasting pipeline powered by FBProphet · Grid-search RMSE minimisation
    </p>
    <div class="source-pills">
      <span class="pill"><span>CAAM</span> China Association of Automobile Manufacturers</span>
      <span class="pill"><span>Jato Dynamics</span> GCC Market Intelligence</span>
      <span class="pill"><span>GAC Official</span> Investor Relations & Press Releases</span>
      <span class="pill"><span>GASTAT</span> Saudi Arabia Import Statistics</span>
    </div>
  </div>
</header>

<div class="kpi-row">
  <div class="kpi">
    <div class="kpi-label">Total Units in Dataset</div>
    <div class="kpi-value">{total_all:,}</div>
    <div class="kpi-sub">Jan 2019 — Mar 2025</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">2024 Annual Total</div>
    <div class="kpi-value">{total_2024:,}</div>
    <div class="kpi-sub">+91.6% vs 2023 (GAC Official)</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">12-Month Forecast Total</div>
    <div class="kpi-value">{annual_forecast:,}</div>
    <div class="kpi-sub warn">Next 12 months projection</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Best RMSE</div>
    <div class="kpi-value">{best_rmse:,.0f}</div>
    <div class="kpi-sub">units/month · 40-config grid search</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Best Seasonality Mode</div>
    <div class="kpi-value" style="font-size:1.3rem">{best_params['seasonality_mode'].title()}</div>
    <div class="kpi-sub">CP scale: {best_params['changepoint_prior_scale']}</div>
  </div>
</div>

<main>

  <div class="chart-card">
    <h2>📈 Historical Monthly Imports</h2>
    <div id="fig1" class="plotly-chart"></div>
  </div>

  <div class="chart-card">
    <h2>📊 Annual Totals &amp; GCC Country Split</h2>
    <div id="fig2" class="plotly-chart"></div>
  </div>

  <div class="chart-card">
    <h2>🔮 12-Month FBProphet Forecast</h2>
    <div id="fig3" class="plotly-chart tall"></div>
  </div>

  <div class="chart-card">
    <h2>🎯 RMSE Grid Search Heatmap</h2>
    <div id="fig4" class="plotly-chart"></div>
  </div>

  <div class="chart-card">
    <h2>📋 12-Month Forecast Table</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Month</th>
            <th style="text-align:right">Forecast (units)</th>
            <th style="text-align:right">Lower 80%</th>
            <th style="text-align:right">Upper 80%</th>
            <th style="text-align:right">MoM Growth</th>
          </tr>
        </thead>
        <tbody>
          {table_rows_html}
        </tbody>
      </table>
    </div>
  </div>

</main>

<footer>
  Built with <a href="https://facebook.github.io/prophet/" target="_blank">FBProphet</a> &amp;
  <a href="https://plotly.com/" target="_blank">Plotly</a> ·
  Data: CAAM · Jato Dynamics · GAC Official · GASTAT ·
  Deployed on <a href="https://netlify.com" target="_blank">Netlify</a>
</footer>

<script>
  const cfg = {{responsive: true, displayModeBar: false}};
  Plotly.newPlot('fig1', JSON.parse({json.dumps(fig1_json)}), cfg);
  Plotly.newPlot('fig2', JSON.parse({json.dumps(fig2_json)}), cfg);
  Plotly.newPlot('fig3', JSON.parse({json.dumps(fig3_json)}), cfg);
  Plotly.newPlot('fig4', JSON.parse({json.dumps(fig4_json)}), cfg);
</script>
</body>
</html>
"""

out_path = os.path.join("outputs", "index.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)

# ── Write Netlify _redirects (SPA fallback) ────────────────────────────────────
redirects_path = os.path.join("outputs", "_redirects")
with open(redirects_path, "w") as f:
    f.write("/*  /index.html  200\n")

# ── Write robots.txt ──────────────────────────────────────────────────────────
robots_path = os.path.join("outputs", "robots.txt")
with open(robots_path, "w") as f:
    f.write("User-agent: *\nAllow: /\n")

print(f"✅ Dashboard saved → {out_path}")
print(f"   File size : {os.path.getsize(out_path)/1024:.1f} KB")
print(f"   _redirects: {redirects_path}")
print(f"   robots.txt: {robots_path}")
print(f"\n🌐 Deploy to Netlify:")
print(f"   Push to GitHub and link the repo in app.netlify.com")
print(f"   — OR — run: netlify deploy --dir=outputs --prod")
print(f"   — OR — drag-drop the 'outputs/' folder to app.netlify.com/drop")
