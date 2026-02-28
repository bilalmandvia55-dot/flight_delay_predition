"""
app.py — FlightSense AI Streamlit Dashboard.

Works on:
  - Streamlit Cloud (trains in-memory, no DB needed)
  - Locally after running run_pipeline.py (loads saved model from disk)
  - Docker (full stack with PostgreSQL + MLflow)

Run: streamlit run app.py
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, auc

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FlightSense AI",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }

.stApp {
    background: #080C17;
    background-image:
        radial-gradient(ellipse at 20% 10%, rgba(0,100,255,0.08) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 80%, rgba(0,212,255,0.05) 0%, transparent 50%);
}
[data-testid="stSidebar"] {
    background: #0D1321 !important;
    border-right: 1px solid rgba(0,212,255,0.15);
}
[data-testid="metric-container"] {
    background: rgba(0,212,255,0.04);
    border: 1px solid rgba(0,212,255,0.15);
    border-radius: 12px; padding: 16px;
}
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace !important;
    color: #00D4FF !important; font-size: 1.8rem !important;
}
[data-testid="stMetricLabel"] {
    color: #94A3B8 !important; font-size: 0.72rem !important;
    text-transform: uppercase; letter-spacing: 0.1em;
}
.stButton > button {
    background: linear-gradient(135deg, #00D4FF 0%, #0066FF 100%);
    color: #080C17; font-family: 'Space Mono', monospace;
    font-weight: 700; font-size: 0.82rem; letter-spacing: 0.08em;
    text-transform: uppercase; border: none; border-radius: 8px;
    padding: 12px 28px; width: 100%;
    box-shadow: 0 0 20px rgba(0,212,255,0.2);
    transition: all 0.2s;
}
.stButton > button:hover {
    box-shadow: 0 0 35px rgba(0,212,255,0.55);
    transform: translateY(-1px);
}
.stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 1px solid rgba(0,212,255,0.15); gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #64748B;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem; letter-spacing: 0.08em;
    text-transform: uppercase; padding: 10px 20px;
}
.stTabs [aria-selected="true"] {
    background: rgba(0,212,255,0.08) !important;
    color: #00D4FF !important;
    border-bottom: 2px solid #00D4FF !important;
}
.hero-title {
    font-family: 'Syne', sans-serif; font-weight: 800; font-size: 3rem;
    background: linear-gradient(135deg, #FFFFFF 0%, #00D4FF 50%, #0066FF 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; line-height: 1.1; margin-bottom: 0.2rem;
}
.hero-sub {
    font-family: 'Space Mono', monospace; font-size: 0.75rem;
    color: #475569; letter-spacing: 0.15em; text-transform: uppercase;
    margin-bottom: 1.5rem;
}
.pred-card {
    border-radius: 16px; padding: 28px; text-align: center;
}
.stat-badge {
    display: inline-block;
    background: rgba(0,212,255,0.08);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 6px; padding: 3px 10px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem; color: #00D4FF; margin: 2px;
}
.info-box {
    background: rgba(0,102,255,0.06);
    border-left: 3px solid #0066FF;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px; font-size: 0.83rem; color: #94A3B8;
}
.mode-badge {
    display: inline-block; padding: 4px 12px;
    border-radius: 20px; font-family: 'Space Mono', monospace;
    font-size: 0.68rem; letter-spacing: 0.1em; font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

AIRLINES = ["AA", "UA", "DL", "WN", "B6", "AS", "NK", "F9", "G4", "SY"]
AIRLINE_NAMES = {
    "AA": "American Airlines", "UA": "United Airlines", "DL": "Delta Air Lines",
    "WN": "Southwest", "B6": "JetBlue", "AS": "Alaska Airlines",
    "NK": "Spirit Airlines", "F9": "Frontier Airlines",
    "G4": "Allegiant Air", "SY": "Sun Country",
}
MODEL_COLORS = {
    "Logistic Regression": "#0066FF",
    "Random Forest": "#00D4FF",
    "XGBoost": "#7C3AED",
}


# ── Smart model loader ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_or_train():
    """
    Priority:
    1. Load saved model from disk (if run_pipeline.py was run locally)
    2. Train fresh in-memory (Streamlit Cloud / first run)
    """
    mode = "disk"

    # Try loading from disk first
    try:
        from models.train import load_saved_model
        pipe, meta = load_saved_model()
        if pipe is not None:
            # Still need df and full results for charts — retrain lightly
            raise Exception("Need full results for charts")
    except Exception:
        pass

    # Train everything from scratch (works on Streamlit Cloud too)
    mode = "trained"
    from etl.pipeline import generate_synthetic_data, clean_data
    from models.train import train_all_models

    raw = generate_synthetic_data(n_rows=80000)
    df  = clean_data(raw)
    model_path, results, best_name = train_all_models(df)
    return results, best_name, df, mode


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 0 8px;'>
        <div style='font-family:Space Mono,monospace;font-size:1.05rem;
                    color:#00D4FF;font-weight:700;letter-spacing:.05em;'>✈ FLIGHTSENSE</div>
        <div style='font-family:Space Mono,monospace;font-size:.62rem;
                    color:#475569;letter-spacing:.15em;text-transform:uppercase;'>
            AI Delay Prediction Platform
        </div>
    </div><hr style='border-color:rgba(0,212,255,.1);'>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Flight Parameters")

    airline = st.selectbox("Airline", AIRLINES, index=0)
    st.caption(f"*{AIRLINE_NAMES.get(airline, '')}*")

    distance    = st.slider("Distance (miles)", 80, 3000, 1000, step=50)
    dep_hour    = st.slider("Departure Hour", 0, 23, 14, format="%d:00")

    c1, c2 = st.columns(2)
    with c1:
        day_of_week = st.selectbox("Day", list(range(1, 8)),
                       format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x-1])
    with c2:
        month = st.selectbox("Month", list(range(1, 13)),
                  format_func=lambda x: ["Jan","Feb","Mar","Apr","May","Jun",
                                         "Jul","Aug","Sep","Oct","Nov","Dec"][x-1], index=5)

    taxi_out      = st.slider("Taxi-out (min)", 3, 60, 15)
    carrier_delay = st.slider("Carrier Delay (min)", 0, 120, 0)
    weather_delay = st.slider("Weather Delay (min)", 0, 120, 0)

    st.markdown("<hr style='border-color:rgba(0,212,255,.1);'>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  PREDICT DELAY", use_container_width=True)

    st.markdown("""
    <div style='margin-top:16px;font-family:Space Mono,monospace;font-size:.62rem;
                color:#334155;text-align:center;line-height:1.8;'>
        Trained on 80K synthetic flights<br>
        BTS On-Time Performance patterns<br>
        <a href='https://transtats.bts.gov/' target='_blank'
           style='color:#475569;'>transtats.bts.gov ↗</a>
    </div>
    """, unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">FlightSense AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">↳ End-to-End ML System · ETL · Training · MLOps · REST API · Dashboard</div>',
            unsafe_allow_html=True)

# ── Load / train ──────────────────────────────────────────────────────────────
if "ready" not in st.session_state:
    with st.spinner("⚡ Initialising ML pipeline — training 3 models on 80,000 flights..."):
        results, best_name, df, mode = load_or_train()
        st.session_state.update({"results": results, "best_name": best_name,
                                  "df": df, "mode": mode, "ready": True})
    st.rerun()

results   = st.session_state["results"]
best_name = st.session_state["best_name"]
df        = st.session_state["df"]
mode      = st.session_state["mode"]
best      = results[best_name]

# ── Mode badge ────────────────────────────────────────────────────────────────
mode_html = (
    '<span class="mode-badge" style="background:rgba(34,197,94,.1);'
    'border:1px solid rgba(34,197,94,.3);color:#22C55E;">● LIVE — model loaded from disk</span>'
    if mode == "disk" else
    '<span class="mode-badge" style="background:rgba(0,212,255,.08);'
    'border:1px solid rgba(0,212,255,.25);color:#00D4FF;">● TRAINED IN-MEMORY (Streamlit Cloud)</span>'
)
st.markdown(mode_html, unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Top metrics ───────────────────────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
with m1: st.metric("Best Model", best_name)
with m2: st.metric("ROC-AUC",  f"{best['roc_auc']:.4f}", delta="vs 0.50 baseline")
with m3: st.metric("F1 Score",  f"{best['f1']:.4f}")
with m4: st.metric("Accuracy",  f"{best['accuracy']:.1%}")
with m5: st.metric("Delay Rate", f"{df['is_delayed'].mean():.1%}", delta="in dataset")

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔮  PREDICT", "📊  MODEL COMPARISON", "🔍  DATA EXPLORER",
    "📡  REST API", "🏗  ARCHITECTURE",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if predict_btn or "last_pred" in st.session_state:
        if predict_btn:
            from features.engineering import input_to_features
            inp = {"airline": airline, "distance": distance, "day_of_week": day_of_week,
                   "month": month, "dep_hour": dep_hour, "taxi_out": taxi_out,
                   "carrier_delay": carrier_delay, "weather_delay": weather_delay}
            X    = input_to_features(inp)
            prob = float(best["pipeline"].predict_proba(X)[0][1])
            st.session_state["last_pred"] = {"prob": prob, "inp": inp}

        pred = st.session_state["last_pred"]
        prob = pred["prob"]
        inp  = pred["inp"]
        is_delayed = prob > 0.5
        color  = "#EF4444" if is_delayed else "#22C55E"
        emoji  = "🔴" if is_delayed else "🟢"
        label  = "DELAYED" if is_delayed else "ON-TIME"
        conf   = "HIGH" if abs(prob-.5)>.3 else "MEDIUM" if abs(prob-.5)>.15 else "LOW"

        left, right = st.columns([1, 1], gap="large")

        with left:
            bg     = "rgba(239,68,68,.1)"  if is_delayed else "rgba(34,197,94,.1)"
            border = "rgba(239,68,68,.4)"  if is_delayed else "rgba(34,197,94,.4)"
            st.markdown(f"""
            <div style='background:{bg};border:1px solid {border};
                        border-radius:16px;padding:28px;text-align:center;'>
                <div style='font-family:Space Mono,monospace;font-size:.68rem;
                            color:#64748B;letter-spacing:.15em;text-transform:uppercase;'>
                    Prediction Result</div>
                <div style='font-size:2.8rem;margin:6px 0;'>{emoji}</div>
                <div style='font-family:Space Mono,monospace;font-size:1.9rem;
                            font-weight:700;color:{color};'>{label}</div>
                <div style='font-family:Space Mono,monospace;font-size:3.2rem;
                            font-weight:700;color:{color};line-height:1;'>{prob:.1%}</div>
                <div style='font-family:Space Mono,monospace;font-size:.64rem;
                            color:#64748B;margin-top:8px;letter-spacing:.1em;'>
                    DELAY PROBABILITY · {conf} CONFIDENCE</div>
            </div>
            """, unsafe_allow_html=True)

            # Gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"family": "Space Mono", "color": color, "size": 28}},
                gauge={
                    "axis": {"range": [0, 100],
                             "tickfont": {"family": "Space Mono", "size": 9, "color": "#475569"}},
                    "bar": {"color": color, "thickness": 0.22},
                    "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                    "steps": [
                        {"range": [0,  30], "color": "rgba(34,197,94,.07)"},
                        {"range": [30, 60], "color": "rgba(251,191,36,.06)"},
                        {"range": [60,100], "color": "rgba(239,68,68,.07)"},
                    ],
                    "threshold": {"line": {"color": "#00D4FF", "width": 2},
                                   "thickness": 0.75, "value": 50},
                },
                title={"text": "Delay Probability",
                       "font": {"family": "Syne", "color": "#94A3B8", "size": 13}},
            ))
            fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  height=210, margin=dict(t=40, b=0, l=20, r=20))
            st.plotly_chart(fig_g, use_container_width=True)

        with right:
            st.markdown("#### Flight Details")
            day_lbl   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            month_lbl = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            rows = [
                ("✈ Airline",       f"{inp['airline']} — {AIRLINE_NAMES.get(inp['airline'],'')}"),
                ("📍 Distance",      f"{inp['distance']:,} miles"),
                ("📅 Day",           day_lbl[inp['day_of_week']-1]),
                ("🗓 Month",          month_lbl[inp['month']-1]),
                ("🕐 Departure",     f"{inp['dep_hour']:02d}:00"),
                ("⏱ Taxi-out",       f"{inp['taxi_out']} min"),
                ("🏢 Carrier Delay", f"{inp['carrier_delay']} min"),
                ("🌧 Weather Delay", f"{inp['weather_delay']} min"),
            ]
            for lbl, val in rows:
                c1, c2 = st.columns([1, 1.5])
                c1.markdown(f"<span style='font-family:Space Mono,monospace;font-size:.73rem;color:#475569;'>{lbl}</span>", unsafe_allow_html=True)
                c2.markdown(f"<span style='font-family:Space Mono,monospace;font-size:.78rem;color:#E2E8F0;'>{val}</span>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### All Models — This Flight")

            from features.engineering import input_to_features
            X_inp = input_to_features(inp)
            model_probs = {n: float(d["pipeline"].predict_proba(X_inp)[0][1])
                           for n, d in results.items()}

            fig_b = go.Figure()
            for mname, mprob in model_probs.items():
                mc = "#EF4444" if mprob > 0.5 else "#22C55E"
                fig_b.add_trace(go.Bar(
                    x=[mname], y=[mprob], marker_color=mc, marker_opacity=0.8,
                    text=[f"{mprob:.1%}"], textposition="outside",
                    textfont={"family": "Space Mono", "size": 10, "color": "#E2E8F0"},
                    showlegend=False,
                ))
            fig_b.add_hline(y=0.5, line_dash="dot", line_color="#00D4FF",
                             annotation_text="threshold",
                             annotation_font={"color": "#00D4FF", "size": 10})
            fig_b.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=220, margin=dict(t=30, b=10, l=10, r=10),
                yaxis=dict(range=[0, 1.15], tickformat=".0%",
                           gridcolor="rgba(255,255,255,0.04)",
                           tickfont={"family": "Space Mono", "size": 9, "color": "#475569"}),
                xaxis=dict(tickfont={"family": "Space Mono", "size": 9, "color": "#94A3B8"}),
                bargap=0.3,
            )
            st.plotly_chart(fig_b, use_container_width=True)

    else:
        st.markdown("""
        <div style='text-align:center;padding:80px 40px;'>
            <div style='font-size:5rem;margin-bottom:16px;'>✈️</div>
            <div style='font-family:Space Mono,monospace;font-size:.9rem;
                        color:#334155;letter-spacing:.1em;'>
                Configure flight parameters in the sidebar<br>
                then click <span style='color:#00D4FF;'>PREDICT DELAY</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Model Performance Comparison")
    c_left, c_right = st.columns([1.3, 1])

    with c_left:
        fig_cmp = go.Figure()
        for mname, mdata in results.items():
            fig_cmp.add_trace(go.Bar(
                name=mname,
                x=["ROC-AUC", "F1 Score", "Accuracy"],
                y=[mdata["roc_auc"], mdata["f1"], mdata["accuracy"]],
                marker_color=MODEL_COLORS.get(mname, "#888"), marker_opacity=0.85,
                text=[f"{v:.4f}" for v in [mdata["roc_auc"], mdata["f1"], mdata["accuracy"]]],
                textposition="outside",
                textfont={"family": "Space Mono", "size": 9, "color": "#E2E8F0"},
            ))
        fig_cmp.update_layout(
            barmode="group", bargap=0.2, bargroupgap=0.05,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=340,
            legend=dict(font={"family":"Space Mono","size":10,"color":"#94A3B8"},
                        bgcolor="rgba(0,0,0,0)"),
            yaxis=dict(range=[0.5, 1.0], gridcolor="rgba(255,255,255,.05)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            xaxis=dict(tickfont={"family":"Space Mono","size":10,"color":"#94A3B8"}),
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        # ROC curves
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                           line=dict(dash="dot", color="#334155", width=1),
                           name="Random Classifier"))
        for mname, mdata in results.items():
            fpr, tpr, _ = roc_curve(mdata["y_test"], mdata["y_proba"])
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"{mname} (AUC={mdata['roc_auc']:.4f})",
                line=dict(color=MODEL_COLORS.get(mname, "#888"), width=2.5),
            ))
        fig_roc.update_layout(
            title=dict(text="ROC Curves", font={"family":"Syne","size":14,"color":"#94A3B8"}),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=340,
            xaxis=dict(title="FPR", gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"},
                       titlefont={"family":"Space Mono","size":11,"color":"#94A3B8"}),
            yaxis=dict(title="TPR", gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"},
                       titlefont={"family":"Space Mono","size":11,"color":"#94A3B8"}),
            legend=dict(font={"family":"Space Mono","size":9,"color":"#94A3B8"},
                        bgcolor="rgba(13,19,33,.8)"),
            margin=dict(t=40, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_right:
        st.markdown("<br>", unsafe_allow_html=True)
        for mname, mdata in results.items():
            is_best = mname == best_name
            border = "rgba(0,212,255,.4)" if is_best else "rgba(255,255,255,.06)"
            bg     = "rgba(0,212,255,.05)" if is_best else "rgba(255,255,255,.02)"
            badge  = " 🏆" if is_best else ""
            st.markdown(f"""
            <div style='background:{bg};border:1px solid {border};
                        border-radius:10px;padding:14px 18px;margin-bottom:10px;'>
                <div style='font-family:Syne,sans-serif;font-weight:600;
                            color:#E2E8F0;font-size:.92rem;'>{mname}{badge}</div>
                <div style='margin-top:8px;'>
                    <span class="stat-badge">AUC {mdata['roc_auc']:.4f}</span>
                    <span class="stat-badge">F1 {mdata['f1']:.4f}</span>
                    <span class="stat-badge">ACC {mdata['accuracy']:.1%}</span>
                    <span class="stat-badge">P {mdata['precision']:.4f}</span>
                    <span class="stat-badge">R {mdata['recall']:.4f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            <strong style='color:#00D4FF;'>MLflow</strong> tracks all runs locally.<br>
            After running <code>run_pipeline.py</code>, open:<br>
            <code>mlflow ui --port 5000</code>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Dataset Explorer")
    st.markdown(f"""
    <div class="info-box">
        <strong style='color:#00D4FF;'>80,000 synthetic flights</strong>
        modelled on BTS On-Time Performance patterns.
        Delayed (>15 min): <strong style='color:#00D4FF;'>{df['is_delayed'].mean():.1%}</strong>
        &nbsp;|&nbsp; Total rows: <strong style='color:#00D4FF;'>{len(df):,}</strong>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        airline_stats = (df.groupby("airline")["is_delayed"]
                           .mean().reset_index()
                           .sort_values("is_delayed", ascending=True))
        fig_a = go.Figure(go.Bar(
            x=airline_stats["is_delayed"], y=airline_stats["airline"], orientation="h",
            marker=dict(color=airline_stats["is_delayed"],
                        colorscale=[[0,"#22C55E"],[.5,"#F59E0B"],[1,"#EF4444"]]),
            text=[f"{v:.1%}" for v in airline_stats["is_delayed"]],
            textposition="outside",
            textfont={"family":"Space Mono","size":9,"color":"#E2E8F0"},
        ))
        fig_a.update_layout(
            title=dict(text="Delay Rate by Airline",
                       font={"family":"Syne","size":13,"color":"#94A3B8"}),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320,
            xaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            yaxis=dict(tickfont={"family":"Space Mono","size":10,"color":"#94A3B8"}),
            margin=dict(t=40, b=20, l=10, r=60),
        )
        st.plotly_chart(fig_a, use_container_width=True)

    with c2:
        hour_stats = df.groupby("dep_hour")["is_delayed"].mean().reset_index()
        fig_h = go.Figure(go.Scatter(
            x=hour_stats["dep_hour"], y=hour_stats["is_delayed"],
            mode="lines+markers",
            line=dict(color="#00D4FF", width=2),
            marker=dict(color=hour_stats["is_delayed"],
                        colorscale=[[0,"#22C55E"],[.5,"#F59E0B"],[1,"#EF4444"]],
                        size=8, line=dict(color="#080C17", width=1.5)),
            fill="tozeroy", fillcolor="rgba(0,212,255,.05)",
        ))
        fig_h.update_layout(
            title=dict(text="Delay Rate by Hour",
                       font={"family":"Syne","size":13,"color":"#94A3B8"}),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320,
            xaxis=dict(title="Departure Hour",
                       tickvals=list(range(0,24,3)),
                       ticktext=[f"{h:02d}:00" for h in range(0,24,3)],
                       gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            margin=dict(t=40, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_h, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        month_stats = df.groupby("month")["is_delayed"].mean().reset_index()
        mlbls = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        month_stats["name"] = month_stats["month"].apply(lambda x: mlbls[x-1])
        fig_m = go.Figure(go.Bar(
            x=month_stats["name"], y=month_stats["is_delayed"],
            marker=dict(color=month_stats["is_delayed"],
                        colorscale=[[0,"#22C55E"],[.5,"#F59E0B"],[1,"#EF4444"]]),
            text=[f"{v:.1%}" for v in month_stats["is_delayed"]],
            textposition="outside",
            textfont={"family":"Space Mono","size":9,"color":"#E2E8F0"},
        ))
        fig_m.update_layout(
            title=dict(text="Delay Rate by Month",
                       font={"family":"Syne","size":13,"color":"#94A3B8"}),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
            yaxis=dict(tickformat=".0%", gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            xaxis=dict(tickfont={"family":"Space Mono","size":9,"color":"#94A3B8"}),
            margin=dict(t=40, b=20, l=50, r=20),
        )
        st.plotly_chart(fig_m, use_container_width=True)

    with c4:
        sample_delays = df["arr_delay"].sample(8000, random_state=42)
        fig_d = go.Figure()
        fig_d.add_trace(go.Histogram(
            x=sample_delays[sample_delays <= 15], nbinsx=40,
            marker_color="rgba(34,197,94,.6)", name="On-Time (≤15 min)"))
        fig_d.add_trace(go.Histogram(
            x=sample_delays[sample_delays > 15].clip(upper=300), nbinsx=40,
            marker_color="rgba(239,68,68,.6)", name="Delayed (>15 min)"))
        fig_d.add_vline(x=15, line_dash="dot", line_color="#00D4FF",
                         annotation_text="15 min threshold",
                         annotation_font={"color":"#00D4FF","size":10})
        fig_d.update_layout(
            title=dict(text="Arrival Delay Distribution",
                       font={"family":"Syne","size":13,"color":"#94A3B8"}),
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
            xaxis=dict(title="Minutes", range=[-60, 250],
                       gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            yaxis=dict(gridcolor="rgba(255,255,255,.04)",
                       tickfont={"family":"Space Mono","size":9,"color":"#475569"}),
            legend=dict(font={"family":"Space Mono","size":9,"color":"#94A3B8"},
                        bgcolor="rgba(0,0,0,0)"),
            margin=dict(t=40, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_d, use_container_width=True)

    st.markdown("### Sample Data (first 12 rows)")
    cols = ["airline","distance","day_of_week","month","dep_hour",
            "taxi_out","carrier_delay","weather_delay","arr_delay","is_delayed"]
    st.dataframe(
        df[cols].head(12).style.format(
            {"distance":"{:.0f}","arr_delay":"{:.1f}",
             "carrier_delay":"{:.1f}","weather_delay":"{:.1f}"}
        ).background_gradient(subset=["arr_delay"], cmap="RdYlGn_r"),
        use_container_width=True, height=320,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — REST API
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### REST API — FastAPI Endpoint")
    st.markdown("""
    <div class="info-box">
        The full project includes a production <strong style='color:#00D4FF;'>FastAPI</strong>
        REST endpoint alongside this Streamlit dashboard.
        Run locally or deploy on EC2/Cloud Run.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Start the API")
        st.code("uvicorn api.main:app --reload --port 8000", language="bash")
        st.markdown("#### Single Prediction")
        st.code("""\
curl -X POST http://localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "airline": "AA",
    "distance": 1200,
    "day_of_week": 3,
    "month": 6,
    "dep_hour": 14,
    "taxi_out": 15,
    "carrier_delay": 0,
    "weather_delay": 0
  }'""", language="bash")

        st.markdown("#### Response")
        st.code("""\
{
  "delay_probability": 0.4823,
  "prediction": "On-Time",
  "confidence": "Medium",
  "model": "XGBoost",
  "timestamp": "2025-03-01T10:00:00"
}""", language="json")

    with c2:
        st.markdown("#### Available Endpoints")
        endpoints = [
            ("GET",  "/",             "API info"),
            ("GET",  "/health",       "Health check + model status"),
            ("GET",  "/model/info",   "Model metadata + metrics"),
            ("POST", "/predict",      "Single flight prediction"),
            ("POST", "/predict/batch","Batch predictions (up to 1000)"),
        ]
        for method, path, desc in endpoints:
            mc = "#22C55E" if method == "GET" else "#00D4FF"
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:12px;
                        padding:10px 14px;margin-bottom:6px;
                        background:rgba(255,255,255,.02);
                        border:1px solid rgba(255,255,255,.06);border-radius:8px;'>
                <span style='font-family:Space Mono,monospace;font-size:.72rem;
                             font-weight:700;color:{mc};
                             background:rgba(34,197,94,.1);
                             padding:2px 8px;border-radius:4px;min-width:36px;
                             text-align:center;'>{method}</span>
                <span style='font-family:Space Mono,monospace;font-size:.78rem;
                             color:#E2E8F0;'>{path}</span>
                <span style='font-family:Syne,sans-serif;font-size:.78rem;
                             color:#64748B;'>{desc}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Docs")
        st.markdown("""
        Once the API is running, auto-generated docs are at:
        - **Swagger UI:** http://localhost:8000/docs
        - **ReDoc:** http://localhost:8000/redoc
        """)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### System Architecture")
    c1, c2 = st.columns([1.1, 1])

    with c1:
        st.markdown("""
        <div style='font-family:Space Mono,monospace;font-size:.78rem;
                    color:#64748B;line-height:2.3;padding:20px;
                    background:rgba(0,212,255,.02);border-radius:12px;
                    border:1px solid rgba(0,212,255,.08);'>

        <span style='color:#00D4FF;font-size:.88rem;'>[ BTS Raw CSV Data ]</span>
        <br>↓ <span style='color:#475569;font-size:.72rem;'>transtats.bts.gov</span>
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>ETL LAYER</span> <span style='color:#334155;font-size:.7rem;'>etl/pipeline.py</span>
        <br>↓ pandas · SQLAlchemy
        <br>↓ PostgreSQL (prod) / SQLite (dev/cloud)
        <br>↓ Null removal · Target label creation
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>FEATURE STORE</span> <span style='color:#334155;font-size:.7rem;'>features/engineering.py</span>
        <br>↓ Distance buckets · Rush hour flag
        <br>↓ Weekend flag · Delay-per-mile ratio
        <br>↓ sklearn ColumnTransformer pipeline
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>ML TRAINING</span> <span style='color:#334155;font-size:.7rem;'>models/train.py</span>
        <br>↓ Logistic Regression (baseline)
        <br>↓ Random Forest (ensemble)
        <br>↓ XGBoost (gradient boosting)
        <br>↓ MLflow experiment tracking
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>MODEL REGISTRY</span>
        <br>↓ joblib serialization → models/
        <br>↓ metadata + metrics stored
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>INFERENCE LAYER</span>
        <br>↓ FastAPI REST endpoint  <span style='color:#334155;font-size:.7rem;'>api/main.py</span>
        <br>↓ Streamlit dashboard   <span style='color:#00D4FF;font-size:.7rem;'>← you are here</span>
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>DEVOPS</span>
        <br>↓ Docker + docker-compose
        <br>↓ GitHub Actions CI/CD
        <br>↓ AWS EC2 / ECR / RDS
        <br>
        <br><span style='color:#E2E8F0;font-weight:700;'>RETRAINING</span>
        <br>↓ Airflow DAG (monthly)
        <br>↓ Quality gate → auto-deploy
        <br>
        <br><span style='color:#00D4FF;font-size:.88rem;'>[ Monitoring · Drift Detection ]</span>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("#### Project Structure")
        st.code("""\
flightsense/
├── app.py               ← Streamlit dashboard
├── run_pipeline.py      ← One-click ETL+Train
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
│
├── etl/
│   └── pipeline.py      ← Ingest, clean, store
├── features/
│   └── engineering.py   ← Feature engineering
├── models/
│   └── train.py         ← Train + MLflow log
├── evaluation/
│   └── report.py        ← Metrics + reports
├── api/
│   ├── main.py          ← FastAPI endpoint
│   └── monitoring.py    ← Drift detection
├── mlflow_tracking/
│   └── tracker.py
├── airflow/dags/
│   └── retrain_dag.py   ← Monthly retraining
├── tests/
│   └── test_pipeline.py
└── .github/workflows/
    └── ci-cd.yml        ← CI/CD pipeline""", language="text")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Deployment Options")
        deployments = [
            ("🖥  Local",         "python run_pipeline.py\nstreamlit run app.py"),
            ("🐳  Docker",        "docker-compose up --build"),
            ("☁️  Streamlit Cloud","Push to GitHub → share.streamlit.io"),
            ("🌐  AWS",           "See DEPLOY_AWS.md"),
        ]
        for title, cmd in deployments:
            st.markdown(f"**{title}**")
            st.code(cmd, language="bash")
