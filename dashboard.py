from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Bayesian xG",
    page_icon="⚽",
    layout="wide"
)

MODEL_LABELS = {
    "p_raw": "Original ASA xG",
    "p_calibrated": "Recalibrated ASA",
    "asa_static_0.10": "Bayesian ASA",
    "p_own_boosted": "Independent xG",
    "own_static_0.10": "Bayesian independent xG"
}

COLORS = {
    "p_raw": "#64748b",
    "p_calibrated": "#3b82f6",
    "asa_static_0.10": "#10b981",
    "p_own_boosted": "#eab308",
    "own_static_0.10": "#a855f7",
    "goal": "#f97316"
}

# --------------------------------------------------
# Load data
# --------------------------------------------------

@st.cache_data
def load_data():

    results = pd.read_csv(
        ROOT / "results" / "final_holdout_results.csv"
    )

    annual = pd.read_csv(
        ROOT / "results" / "final_holdout_annual.csv"
    )

    uncertainty = pd.read_csv(
        ROOT / "results" / "final_holdout_uncertainty.csv"
    )

    predictions = pd.read_parquet(
        ROOT / "results" / "final_holdout_predictions.parquet"
    )

    states = pd.read_parquet(
        ROOT / "results" / "final_player_states.parquet"
    )

    predictions["day"] = pd.to_datetime(
        predictions["day"],
        utc=True
    )

    states["day"] = pd.to_datetime(
        states["day"],
        utc=True
    )

    return (
        results,
        annual,
        uncertainty,
        predictions,
        states
    )


(
    results,
    annual,
    uncertainty,
    predictions,
    states
) = load_data()

# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("Bayesian xG")

st.caption(
    "Estimating persistent football finishing ability "
    "with sequential Bayesian updating | MLS 2013–2025"
)

tab1, tab2, tab3 = st.tabs([
    "Research overview",
    "Player explorer",
    "Calibration analysis"
])

# --------------------------------------------------
# TAB 1: Research overview
# --------------------------------------------------

with tab1:

    a, b, c, d = st.columns(4)

    a.metric("Historical shots", "133,590")
    b.metric("Historical matches", "5,186")
    c.metric("Holdout shots", f"{len(predictions):,}")
    d.metric(
        "Holdout goals",
        f"{int(predictions['goal'].sum()):,}"
    )

    st.subheader("Final holdout: 2024–2025")

    display = results.copy()

    display["model"] = display["model"].map(
        MODEL_LABELS
    )

    st.dataframe(
        display.sort_values("log_loss"),
        hide_index=True,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        chart = annual.copy()

        chart["Model"] = chart["model"].map(
            MODEL_LABELS
        )

        chart["year"] = chart["year"].astype(str)

        fig = px.bar(
            chart,
            x="year",
            y="log_loss",
            color="Model",
            barmode="group",
            title="Annual log loss",
            labels={
                "year": "Season",
                "log_loss": "Log loss"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        chart = results.copy()

        chart["Model"] = chart["model"].map(
            MODEL_LABELS
        )

        fig = px.bar(
            chart.sort_values("rmse"),
            x="rmse",
            y="Model",
            orientation="h",
            title="Sequential player-season goal RMSE",
            labels={"rmse": "RMSE"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Incremental predictive improvement")

    ci = uncertainty.copy()

    comparison_labels = {
        "p_calibrated vs p_raw":
            "Recalibration vs raw ASA",

        "asa_static_0.10 vs p_calibrated":
            "Bayesian ASA vs recalibrated ASA",

        "own_static_0.10 vs p_own_boosted":
            "Bayesian independent vs independent"
    }

    ci["comparison"] = ci["comparison"].replace(
        comparison_labels
    )

    bootstrap_type = st.radio(
        "Bootstrap method",
        ["Player-cluster", "Calendar-month"],
        horizontal=True
    )

    prefix = (
        "player"
        if bootstrap_type == "Player-cluster"
        else "month"
    )

    scale = 1_000_000

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=ci["improvement"] * scale,
        y=ci["comparison"],
        mode="markers",
        marker=dict(
            size=11,
            color="#10b981"
        ),
        error_x=dict(
            type="data",
            symmetric=False,
            array=np.maximum(
                ci[f"{prefix}_ci_upper"]
                - ci["improvement"],
                0
            ) * scale,
            arrayminus=np.maximum(
                ci["improvement"]
                - ci[f"{prefix}_ci_lower"],
                0
            ) * scale
        )
    ))

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="gray"
    )

    fig.update_layout(
        title="95% paired bootstrap intervals",
        xaxis_title="Log loss reduction × 1,000,000",
        height=330
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "Bayesian player adjustments improve both underlying "
        "baselines, but original ASA xG remains the strongest "
        "overall shot-level model in the final holdout."
    )

    st.caption(
        "The bootstrap intervals are marginal, conditional "
        "on fitted predictions, and not adjusted for "
        "multiple comparisons."
    )

# --------------------------------------------------
# TAB 2: Player explorer
# --------------------------------------------------

with tab2:

    st.subheader("Individual finishing ability")

    player_table = (
        predictions.groupby("shooter_player_id")
        .size()
        .rename("shots")
        .reset_index()
    )

    player_names = (
        states.sort_values("day")
        .drop_duplicates(
            "shooter_player_id",
            keep="last"
        )[[
            "shooter_player_id",
            "player_name"
        ]]
    )

    player_table = player_table.merge(
        player_names,
        on="shooter_player_id",
        how="left"
    )

    player_table = player_table.sort_values(
        "shots",
        ascending=False
    )

    player_table["label"] = (
        player_table["player_name"].fillna("Unknown")
        + " — "
        + player_table["shots"].astype(str)
        + " holdout shots"
        + " ["
        + player_table["shooter_player_id"].astype(str)
        + "]"
    )

    selected_label = st.selectbox(
        "Select player",
        player_table["label"].tolist()
    )

    player_id = player_table.loc[
        player_table["label"] == selected_label,
        "shooter_player_id"
    ].iloc[0]

    baseline = st.radio(
        "Underlying xG model",
        ["ASA", "Independent"],
        horizontal=True
    )

    if baseline == "ASA":

        selected_model = "asa_static_0.10"
        original_model = "p_calibrated"

    else:

        selected_model = "own_static_0.10"
        original_model = "p_own_boosted"

    player = predictions[
        predictions["shooter_player_id"] == player_id
    ].copy()

    player_states = states[
        (states["shooter_player_id"] == player_id)
        & (states["model"] == selected_model)
    ].sort_values("day").copy()

    latest = player_states.iloc[-1]

    a, b, c, d = st.columns(4)

    a.metric("Holdout shots", len(player))

    b.metric(
        "Actual goals",
        int(player["goal"].sum())
    )

    c.metric(
        "Baseline xG",
        f"{player[original_model].sum():.2f}"
    )

    d.metric(
        "Bayesian xG",
        f"{player[selected_model].sum():.2f}"
    )

    st.subheader("Posterior finishing ability")

    player_states["lower"] = (
        player_states["finishing_effect"]
        - 1.96 * player_states["posterior_sd"]
    )

    player_states["upper"] = (
        player_states["finishing_effect"]
        + 1.96 * player_states["posterior_sd"]
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=player_states["day"],
        y=player_states["upper"],
        mode="lines",
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=player_states["day"],
        y=player_states["lower"],
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(16,185,129,0.18)",
        line=dict(width=0),
        name="95% approximate credible interval"
    ))

    fig.add_trace(go.Scatter(
        x=player_states["day"],
        y=player_states["finishing_effect"],
        mode="lines",
        line=dict(
            color="#10b981",
            width=2.5
        ),
        name="Posterior mean"
    ))

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    fig.update_layout(
        yaxis_title="Finishing effect (log-odds)",
        xaxis_title="Date",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.write(
        f"Latest estimated finishing odds multiplier: "
        f"**{latest['odds_multiplier']:.3f}×**"
    )

    st.caption(
        "The posterior charts show end-of-day updated "
        "estimates. Credible intervals are Gaussian "
        "approximations conditional on the selected model."
    )

    st.subheader("Cumulative goals: final holdout")

    daily = (
        player.groupby("day")[[
            "goal",
            "p_raw",
            original_model,
            selected_model
        ]]
        .sum()
        .sort_index()
        .cumsum()
    )

    fig = go.Figure()

    for col in daily.columns:

        label = MODEL_LABELS.get(
            col,
            "Actual goals"
        )

        fig.add_trace(go.Scatter(
            x=daily.index,
            y=daily[col],
            mode="lines",
            name=label,
            line=dict(
                color=COLORS.get(col, "gray"),
                width=2.3
            )
        ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Cumulative goals",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Forecasts are conditional on observed shots and "
        "are updated sequentially. They are not pre-match "
        "or preseason total-goal forecasts."
    )

# --------------------------------------------------
# TAB 3: Calibration analysis
# --------------------------------------------------

with tab3:

    st.subheader("Probability calibration")

    season = st.selectbox(
        "Evaluation period",
        ["2024–2025", "2024", "2025"]
    )

    calibration_data = predictions.copy()

    if season != "2024–2025":

        calibration_data = calibration_data[
            calibration_data["season"] == int(season)
        ]

    selected_models = st.multiselect(
        "Models",
        list(MODEL_LABELS.keys()),
        default=[
            "p_raw",
            "p_calibrated",
            "asa_static_0.10"
        ],
        format_func=lambda x: MODEL_LABELS[x]
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Perfect calibration",
        line=dict(
            color="gray",
            dash="dash"
        )
    ))

    for model in selected_models:

        tmp = calibration_data[
            [model, "goal"]
        ].copy()

        tmp["bin"] = pd.cut(
            tmp[model],
            bins=np.linspace(0, 1, 11),
            include_lowest=True
        )

        bins = tmp.groupby(
            "bin",
            observed=True
        ).agg(
            predicted=(model, "mean"),
            actual=("goal", "mean"),
            shots=("goal", "size")
        )

        fig.add_trace(go.Scatter(
            x=bins["predicted"],
            y=bins["actual"],
            mode="lines+markers",
            name=MODEL_LABELS[model],
            marker=dict(
                size=8,
                color=COLORS[model]
            ),
            line=dict(
                color=COLORS[model]
            ),
            customdata=bins["shots"],
            hovertemplate=(
                "Predicted: %{x:.3f}<br>"
                "Observed: %{y:.3f}<br>"
                "Shots: %{customdata}"
                "<extra></extra>"
            )
        ))

    fig.update_layout(
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed scoring frequency",
        height=550
    )

    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Calibration bins with fewer observations "
        "are inherently noisier. Hover over each "
        "point to inspect its sample size."
    )

    st.subheader("Actual vs predicted goals")

    totals = [{
        "Model": "Actual goals",
        "Goals": calibration_data["goal"].sum()
    }]

    for model in selected_models:

        totals.append({
            "Model": MODEL_LABELS[model],
            "Goals": calibration_data[model].sum()
        })

    fig = px.bar(
        pd.DataFrame(totals),
        x="Model",
        y="Goals",
        color="Model"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.divider()

st.caption(
    "Data source: American Soccer Analysis. "
    "MLS regular-season shot data. "
    "Independent baseline models use expanding-window "
    "chronological estimation. ASA's original "
    "historical model training cutoff is unverified."
)