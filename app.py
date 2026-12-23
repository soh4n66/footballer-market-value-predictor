import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="FootValue AI",
    page_icon="⚽",
    layout="wide"
)

# -----------------------------
# PAGE HEADER
# -----------------------------
st.title("⚽ FootValue AI")
st.subheader("Football Player Market Value Estimator")

st.write(
    "Estimate a football player's market value "
    "using their performance statistics and player context."
)

st.divider()

# -----------------------------
# LOAD TRAINED MODELS
# -----------------------------
MODEL_DIR = "out"

@st.cache_resource
def load_models():
    models = {}

    for position in ["attacker", "midfielder", "defender"]:
        path = os.path.join(
            MODEL_DIR,
            f"{position}_model.joblib"
        )

        models[position] = joblib.load(path)

    return models

try:
    models = load_models()
    st.success("All three prediction models loaded successfully!")

except Exception as e:
    st.error(f"Could not load models: {e}")
    st.stop()

st.info("Your FootValue AI models are ready.")

@st.cache_resource
def load_explainers(_models):
    return {pos: shap.TreeExplainer(d["model"]) for pos, d in _models.items()}

explainers = load_explainers(models)

FEATURE_LABELS = {
    "age_": "Age", "min_share": "Share of available minutes", "rank_pct": "Club league position",
    "npg": "Non-penalty goals", "npxg": "Non-penalty xG", "ast": "Assists", "xag": "xAG",
    "sh": "Shots", "sot": "Shots on target", "kp": "Key passes", "succ": "Successful take-ons",
    "attpen": "Touches in penalty area", "crspa": "Crosses into penalty area", "fld": "Fouls drawn",
    "cmp90": "Passes completed", "long": "Accurate long balls", "cmp": "Pass completion %",
    "tklint": "Tackles + interceptions", "recov": "Ball recoveries", "ppa": "Passes into penalty area",
    "tklw": "Tackles won", "int": "Interceptions", "clr": "Clearances", "blk": "Blocks",
    "aer": "Aerial duel win %", "dpast": "Times dribbled past", "onxga90": "xG conceded on pitch",
}
CONTEXT_FEATURES = {"c_pl", "c_ll", "c_sa", "c_bl", "year"}

def build_explanation(explainer, input_df, top_n=10):
    shap_vals = explainer.shap_values(input_df)[0]
    contrib = {}
    for feat, s in zip(input_df.columns, shap_vals):
        if feat in CONTEXT_FEATURES:
            key = "League and season"
        else:
            key = f"{FEATURE_LABELS.get(feat, feat)} ({input_df.iloc[0][feat]:.2f})"
        contrib[key] = contrib.get(key, 0.0) + float(s)
    items = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top, rest = items[:top_n], items[top_n:]
    if rest:
        top.append(("All other factors", sum(v for _, v in rest)))
    return pd.DataFrame({
        "Factor": [k for k, _ in top],
        "Effect on value (%)": [(np.exp(v) - 1) * 100 for _, v in top],
    })

# -----------------------------
# PLAYER INFORMATION
# -----------------------------

st.header("1. Player Information")

TEAMS = {"Premier League": 20, "La Liga": 20, "Serie A": 20, "Bundesliga": 18, "Ligue 1": 18}

col1, col2 = st.columns(2)

with col1:
    league = st.selectbox(
        "League",
        [
            "Premier League",
            "La Liga",
            "Serie A",
            "Bundesliga",
            "Ligue 1"
        ]
    )

    total_teams = TEAMS[league]
    season_year = 2026

    player_name = st.text_input(
        "Player Name",
        placeholder="e.g. Lionel Messi"
    )

    position = st.selectbox(
        "Position",
        ["Attacker", "Midfielder", "Defender"]
    )

with col2:
    age = st.number_input(
        "Player Age",
        min_value=16,
        max_value=45,
        value=25
    )

    club_rank = st.number_input(
        "Club's League Position",
        min_value=1,
        max_value=total_teams,
        value=5
    )

# Calculate club rank percentile
if club_rank <= total_teams:
    rank_pct = (
        total_teams - club_rank
    ) / (total_teams - 1)

    st.caption(
        f"Club Rank Percentile: {rank_pct:.3f}"
    )
else:
    st.error("Club position cannot exceed the number of teams.")


# -----------------------------
# PLAYING TIME
# -----------------------------

st.divider()
st.header("2. Playing Time")

col1, col2 = st.columns(2)

with col1:
    minutes_played = st.number_input(
        "Total Minutes Played",
        min_value=0,
        max_value=6000,
        value=2000,
        step=50
    )

with col2:
    st.metric(
        "Minutes Played",
        f"{minutes_played:,}"
    )

# Calculate percentage of available season minutes
if club_rank <= total_teams:
    available_minutes = 2 * (total_teams - 1) * 90

    min_share = min(
        minutes_played / available_minutes,
        1.0
    )

    st.metric(
        "Percentage of Available Minutes",
        f"{min_share * 100:.1f}%"
    )

if minutes_played < 450:
    st.warning("Under 450 minutes, the model never saw players with so few minutes, so this estimate" \
    "is unreliable")

# -----------------------------
# PERFORMANCE STATISTICS
# -----------------------------

st.divider()
st.header("3. Performance Statistics")

st.write(
    "Enter the player's per-90 statistics. "
    "Percentages should be entered separately."
)

stats_raw = {}

def per90_input(label, key):
    stats_raw[key] = st.number_input(
        f"{label} (per 90)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1,
        key=f"stat_{key}"
    )

def percentage_input(label, key):
    stats_raw[key] = st.number_input(
        label,
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.1,
        key=f"stat_{key}"
    )


# ATTACKER
if position == "Attacker":

    st.subheader("Attacking Statistics")

    col1, col2 = st.columns(2)

    with col1:
        per90_input("Non-Penalty Goals", "npg")
        per90_input("Non-Penalty xG", "npxg")
        per90_input("Assists", "ast")
        per90_input("Expected Assisted Goals (xAG)", "xag")
        per90_input("Shots", "sh")

    with col2:
        per90_input("Shots on Target", "sot")
        per90_input("Key Passes", "kp")
        per90_input("Successful Take-Ons", "succ")
        per90_input("Touches in Attacking Penalty Area", "attpen")
        per90_input("Successful crosses", "crspa")
        per90_input("Fouls drawn", "fld")


# MIDFIELDER
elif position == "Midfielder":

    st.subheader("Midfield Statistics")

    col1, col2 = st.columns(2)

    with col1:
        per90_input("Non-Penalty Goals", "npg")
        per90_input("Assists", "ast")
        per90_input("Expected Assisted Goals (xAG)", "xag")
        per90_input("Key Passes", "kp")
        per90_input("Passes completed", "cmp90")
        per90_input("Accurate long balls", "long")

    with col2:
        per90_input("Touches in penalty area", "attpen")
        percentage_input("Pass Completion Percentage", "cmp")
        per90_input("Tackles + Interceptions", "tklint")
        per90_input("Ball Recoveries", "recov")
        per90_input("Passes into Penalty Area", "ppa")

 
# DEFENDER
elif position == "Defender":

    st.subheader("Defensive Statistics")

    col1, col2 = st.columns(2)

    with col1:
        per90_input("Tackles Won", "tklw")
        per90_input("Interceptions", "int")
        per90_input("Clearances", "clr")
        per90_input("Blocks", "blk")
        percentage_input("Aerial Duel Win Percentage", "aer")

    with col2:
        per90_input("Accurate Long balls", "long")
        percentage_input("Pass Completion Percentage", "cmp")
        per90_input("Succesful crosses", "crspa")
        per90_input("Dribbled Past", "dpast")
        per90_input("Ball Recoveries", "recov")
        per90_input("xG conceded while on pitch", "onxga90")


# -----------------------------
# MARKET VALUE PREDICTION
# -----------------------------

st.divider()
st.header("4. Market Value Prediction")

st.write(
    "Once all the information is entered, "
    "click below to estimate the player's market value."
)

if st.button("Predict Market Value", type="primary"):

    if club_rank > total_teams:
        st.error("Club position cannot exceed the number of teams.")

    elif minutes_played > available_minutes:
        st.error(
            "Minutes played cannot exceed the available minutes "
            "for a full league season."
        )

    else:
        # Select the appropriate trained model
        model_data = models[position.lower()]

        model = model_data["model"]
        features = model_data["features"]

        # Calculate common features
        league_features = {
            "c_pl": int(league == "Premier League"),
            "c_ll": int(league == "La Liga"),
            "c_sa": int(league == "Serie A"),
            "c_bl": int(league == "Bundesliga")
        }

        common_features = {
            "age_": float(age),
            "min_share": float(min_share),
            "year": int(season_year),
            "rank_pct": float(rank_pct),
            **league_features
        }

        # Combine common and position-specific features
        all_inputs = {
            **common_features,
            **stats_raw
        }

        # Arrange inputs in the exact training feature order
        input_df = pd.DataFrame(
            [[all_inputs[f] for f in features]],
            columns=features
        )

        # Generate prediction
        predicted_log_value = model.predict(input_df)[0]

        predicted_value = np.exp(predicted_log_value) * 1_000_000

        # Display result
        st.success("Prediction generated successfully!")

        st.subheader("Estimated Market Value")

        st.markdown(
            f"<h1>€{predicted_value:,.0f}</h1>",
            unsafe_allow_html=True
        )

        st.caption(
            f"Player: {player_name if player_name else 'Unnamed player'}"
            f" | Position: {position}"
        )

                # SHAP explanation
        st.subheader("Why this estimate?")
        explainer = explainers[position.lower()]
        exp_df = build_explanation(explainer, input_df)
        baseline = float(np.exp(np.ravel(explainer.expected_value)[0]) * 1_000_000)

        st.caption(
            f"Starting point: about €{baseline:,.0f}, a typical player in the training data. "
            "Each bar shows how much a factor raised (+) or lowered (−) the estimate. "
            "Effects multiply rather than add, so the bars don't sum exactly to the final value."
        )
        st.bar_chart(exp_df.set_index("Factor"), horizontal=True, sort=False)
