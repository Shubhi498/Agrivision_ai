import io
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.compose import ColumnTransformer


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "yield_df.csv"
ASSET_DIR = APP_DIR / "assets"
RANDOM_STATE = 42

TEXT = {
    "English": {
        "overview": "AI-powered crop yield prediction and agricultural analysis system.",
        "home": "Home",
        "predict": "Crop Yield Prediction",
        "analytics": "Data Analytics",
        "recommend": "AI Recommendation",
        "clusters": "Clustering",
        "models": "Model Comparison",
        "records": "Total Data Records",
        "crops": "Total Crops",
        "avg_yield": "Average Yield",
        "best_state": "Best Performing State",
    },
    "Hindi": {
        "overview": "AI आधारित फसल उत्पादन पूर्वानुमान और कृषि विश्लेषण प्रणाली।",
        "home": "होम",
        "predict": "फसल उत्पादन पूर्वानुमान",
        "analytics": "डेटा विश्लेषण",
        "recommend": "AI सुझाव",
        "clusters": "क्लस्टरिंग",
        "models": "मॉडल तुलना",
        "records": "कुल रिकॉर्ड",
        "crops": "कुल फसलें",
        "avg_yield": "औसत उत्पादन",
        "best_state": "सर्वश्रेष्ठ क्षेत्र",
    },
}


def inject_css(theme: str) -> None:
    dark = theme == "Dark"
    bg = "#09120f" if dark else "#f7fbf4"
    panel = "#11231b" if dark else "#ffffff"
    text = "#edf7ef" if dark else "#102018"
    muted = "#a8b8ad" if dark else "#263a2d"
    accent = "#2e8b57"
    border = "#284237" if dark else "#d9e8dc"
    input_bg = "#172a21" if dark else "#ffffff"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {bg};
            color: {text};
        }}
        .stApp, .stApp p, .stApp li, .stApp label, .stApp span {{
            color: {text};
        }}
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stMarkdownContainer"] strong {{
            color: {text};
        }}
        input, textarea, select,
        [data-baseweb="select"] div,
        [data-baseweb="input"] input {{
            color: {text} !important;
            background: {input_bg} !important;
        }}
        [data-testid="stSidebar"] {{
            background: {"#0d1b15" if dark else "#eef7ed"};
        }}
        [data-testid="stSidebar"] * {{
            color: {text} !important;
        }}
        h1, h2, h3, h4, h5, h6 {{
            color: {text};
            letter-spacing: 0;
        }}
        .hero {{
            padding: 28px 30px;
            border-radius: 8px;
            background: linear-gradient(135deg, rgba(46,139,87,.18), rgba(242,184,65,.14)), {panel};
            border: 1px solid {border};
            margin-bottom: 18px;
        }}
        .hero h1 {{
            margin: 0 0 8px 0;
            font-size: 2.4rem;
            letter-spacing: 0;
        }}
        .subtle {{
            color: {muted};
            font-size: .98rem;
        }}
        .metric-card {{
            padding: 16px;
            background: {panel};
            border: 1px solid {border};
            border-radius: 8px;
            min-height: 112px;
        }}
        .metric-card .label {{
            color: {muted};
            font-size: .83rem;
            text-transform: uppercase;
            letter-spacing: .04em;
        }}
        .metric-card .value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {text};
            margin-top: 7px;
        }}
        .pill {{
            display: inline-block;
            padding: 5px 10px;
            border-radius: 999px;
            background: rgba(46,139,87,.14);
            border: 1px solid rgba(46,139,87,.35);
            color: {accent};
            font-weight: 700;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 8px;
            border: 1px solid {accent};
            color: {text};
        }}
        .media-card {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 14px;
            height: 100%;
        }}
        .media-card img {{
            width: 100%;
            border-radius: 8px;
            border: 1px solid {border};
        }}
        .demo-stage {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 18px;
            overflow: hidden;
        }}
        .demo-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(160px, 1fr));
            gap: 12px;
        }}
        .demo-frame {{
            min-height: 132px;
            border-radius: 8px;
            border: 1px solid {border};
            background: {"#172a21" if dark else "#f6faf4"};
            padding: 14px;
            animation: pulseFocus 5s infinite ease-in-out;
        }}
        .demo-frame:nth-child(2) {{ animation-delay: .7s; }}
        .demo-frame:nth-child(3) {{ animation-delay: 1.4s; }}
        .demo-frame:nth-child(4) {{ animation-delay: 2.1s; }}
        .demo-frame b {{
            display: block;
            color: {accent};
            margin-bottom: 8px;
        }}
        .demo-bar {{
            height: 8px;
            border-radius: 99px;
            background: linear-gradient(90deg, #2e8b57, #f2b841);
            margin-top: 12px;
            transform-origin: left;
            animation: growBar 5s infinite ease-in-out;
        }}
        @keyframes pulseFocus {{
            0%, 100% {{ transform: translateY(0); box-shadow: none; }}
            45% {{ transform: translateY(-4px); box-shadow: 0 10px 24px rgba(46,139,87,.16); }}
        }}
        @keyframes growBar {{
            0% {{ transform: scaleX(.2); }}
            70% {{ transform: scaleX(1); }}
            100% {{ transform: scaleX(.2); }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.drop_duplicates().dropna()
    df = df.rename(
        columns={
            "Area": "state",
            "Item": "crop",
            "Year": "year",
            "hg/ha_yield": "yield_hg_ha",
            "average_rain_fall_mm_per_year": "rainfall_mm",
            "pesticides_tonnes": "pesticides_tonnes",
            "avg_temp": "temperature_c",
        }
    )
    numeric = ["year", "yield_hg_ha", "rainfall_mm", "pesticides_tonnes", "temperature_c"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    df["yield_kg_ha"] = df["yield_hg_ha"] / 10
    q_low, q_high = df["yield_kg_ha"].quantile([0.33, 0.66])
    df["yield_category"] = pd.cut(
        df["yield_kg_ha"],
        bins=[-np.inf, q_low, q_high, np.inf],
        labels=["Low Yield", "Medium Yield", "High Yield"],
    ).astype(str)
    return df


def feature_columns():
    return ["state", "crop", "rainfall_mm", "temperature_c", "pesticides_tonnes"]


def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["state", "crop"]),
            ("num", StandardScaler(), ["rainfall_mm", "temperature_c", "pesticides_tonnes"]),
        ]
    )


@st.cache_resource(show_spinner=True)
def train_models(df: pd.DataFrame):
    X = df[feature_columns()]
    y_reg = df["yield_kg_ha"]
    y_cls = df["yield_category"]
    X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.22, random_state=RANDOM_STATE)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_cls, test_size=0.22, random_state=RANDOM_STATE, stratify=y_cls
    )

    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=80, max_depth=18, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=700),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=90, random_state=RANDOM_STATE, n_jobs=-1),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=7),
    }

    reg_results = {}
    for name, model in regressors.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        reg_results[name] = {
            "model": pipe,
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mse,
            "RMSE": math.sqrt(mse),
            "R2 Score": r2_score(y_test, pred),
            "Training Time": elapsed,
        }

    cls_results = {}
    for name, model in classifiers.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
        start = time.perf_counter()
        pipe.fit(Xc_train, yc_train)
        elapsed = time.perf_counter() - start
        pred = pipe.predict(Xc_test)
        cls_results[name] = {
            "model": pipe,
            "Accuracy": accuracy_score(yc_test, pred),
            "Precision": precision_score(yc_test, pred, average="weighted", zero_division=0),
            "Recall": recall_score(yc_test, pred, average="weighted", zero_division=0),
            "F1 Score": f1_score(yc_test, pred, average="weighted", zero_division=0),
            "Training Time": elapsed,
        }

    best_reg_name = max(reg_results, key=lambda k: reg_results[k]["R2 Score"])
    best_cls_name = max(cls_results, key=lambda k: cls_results[k]["Accuracy"])
    return reg_results, cls_results, best_reg_name, best_cls_name


@st.cache_data(show_spinner=False)
def cluster_data(df: pd.DataFrame):
    grouped = (
        df.groupby("state", as_index=False)
        .agg(
            avg_yield=("yield_kg_ha", "mean"),
            rainfall_mm=("rainfall_mm", "mean"),
            temperature_c=("temperature_c", "mean"),
            pesticides_tonnes=("pesticides_tonnes", "mean"),
        )
        .copy()
    )
    scaler = StandardScaler()
    matrix = scaler.fit_transform(grouped[["avg_yield", "rainfall_mm", "temperature_c", "pesticides_tonnes"]])
    kmeans = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
    grouped["cluster"] = kmeans.fit_predict(matrix)
    rank = grouped.groupby("cluster")["avg_yield"].mean().sort_values().index.tolist()
    names = {rank[0]: "Low Productivity Regions", rank[1]: "Medium Productivity Regions", rank[2]: "High Productivity Regions"}
    grouped["cluster_name"] = grouped["cluster"].map(names)

    agg = AgglomerativeClustering(n_clusters=3).fit_predict(matrix)
    db = DBSCAN(eps=1.15, min_samples=4).fit_predict(matrix)
    metrics = []
    for name, labels in [("K-Means", grouped["cluster"].values), ("Hierarchical", agg), ("DBSCAN", db)]:
        valid = len(set(labels)) > 1 and len(set(labels)) < len(labels)
        metrics.append(
            {
                "Algorithm": name,
                "Silhouette Score": silhouette_score(matrix, labels) if valid else np.nan,
                "Davies-Bouldin Index": davies_bouldin_score(matrix, labels) if valid else np.nan,
                "Clusters": len(set(labels)),
            }
        )
    return grouped, pd.DataFrame(metrics)


def metric_card(label, value):
    st.markdown(
        f"<div class='metric-card'><div class='label'>{label}</div><div class='value'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def hero(title, subtitle):
    st.markdown(f"<div class='hero'><h1>{title}</h1><div class='subtle'>{subtitle}</div></div>", unsafe_allow_html=True)


def weather_lookup(state: str):
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": state, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        ).json()
        result = geo.get("results", [{}])[0]
        if not result:
            return None
        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": result["latitude"],
                "longitude": result["longitude"],
                "current": "temperature_2m,precipitation",
            },
            timeout=6,
        ).json()
        return weather.get("current")
    except Exception:
        return None


def prediction_form(df, reg_results, cls_results, best_reg_name, best_cls_name):
    st.subheader("Predict Yield")
    with st.form("prediction"):
        c1, c2, c3 = st.columns(3)
        state = c1.selectbox("State / Region", sorted(df["state"].unique()))
        crop = c2.selectbox("Crop Type", sorted(df["crop"].unique()))
        year = c3.slider("Reference Year", int(df["year"].min()), int(df["year"].max()), int(df["year"].max()))
        base = df[(df["state"] == state) & (df["crop"] == crop)]
        fallback = df[df["crop"] == crop]
        sample = base if not base.empty else fallback
        rainfall = st.number_input("Rainfall (mm/year)", min_value=0.0, value=float(sample["rainfall_mm"].median()), step=10.0)
        temp = st.number_input("Temperature (C)", min_value=-10.0, max_value=50.0, value=float(sample["temperature_c"].median()), step=0.1)
        pesticide = st.number_input(
            "Pesticide Usage (tonnes)", min_value=0.0, value=float(sample["pesticides_tonnes"].median()), step=5.0
        )
        area_hint = st.number_input("Cultivated Area (hectares, optional for production estimate)", min_value=0.0, value=1.0, step=1.0)
        submitted = st.form_submit_button("Predict Yield")

    if submitted:
        row = pd.DataFrame(
            [{"state": state, "crop": crop, "rainfall_mm": rainfall, "temperature_c": temp, "pesticides_tonnes": pesticide}]
        )
        pred_yield = float(reg_results[best_reg_name]["model"].predict(row)[0])
        pred_cat = str(cls_results[best_cls_name]["model"].predict(row)[0])
        confidence = 0.86
        if hasattr(cls_results[best_cls_name]["model"].named_steps["model"], "predict_proba"):
            confidence = float(np.max(cls_results[best_cls_name]["model"].predict_proba(row)))
        production = pred_yield * area_hint

        a, b, c = st.columns(3)
        with a:
            metric_card("Predicted Yield", f"{pred_yield:,.0f} kg/ha")
        with b:
            metric_card("Yield Category", pred_cat)
        with c:
            metric_card("Confidence Score", f"{confidence * 100:.0f}%")
        st.caption(f"Estimated production for {area_hint:,.0f} hectare(s): {production:,.0f} kg")

        report = build_pdf_report(state, crop, pred_yield, pred_cat, confidence, rainfall, temp, pesticide)
        st.download_button("Download PDF Report", report, "agrivision_prediction_report.pdf", "application/pdf")


def build_pdf_report(state, crop, yield_value, category, confidence, rainfall, temp, pesticide):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle("AgriVision AI Prediction Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(72, 730, "AgriVision AI Prediction Report")
    pdf.setFont("Helvetica", 11)
    lines = [
        f"State / Region: {state}",
        f"Crop: {crop}",
        f"Predicted Yield: {yield_value:,.0f} kg/hectare",
        f"Yield Category: {category}",
        f"Confidence Score: {confidence * 100:.0f}%",
        f"Rainfall: {rainfall:,.1f} mm/year",
        f"Temperature: {temp:,.1f} C",
        f"Pesticide Usage: {pesticide:,.1f} tonnes",
    ]
    y = 690
    for line in lines:
        pdf.drawString(72, y, line)
        y -= 24
    pdf.drawString(72, y - 10, "Recommendation: Use this prediction with local soil, seed, and market guidance.")
    pdf.save()
    buffer.seek(0)
    return buffer


def show_home(df, lang):
    hero("AgriVision AI", TEXT[lang]["overview"])
    st.image(str(ASSET_DIR / "agrivision-field-ai.png"), use_container_width=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card(TEXT[lang]["records"], f"{len(df):,}")
    with c2:
        metric_card(TEXT[lang]["crops"], f"{df['crop'].nunique():,}")
    with c3:
        metric_card(TEXT[lang]["avg_yield"], f"{df['yield_kg_ha'].mean():,.0f} kg/ha")
    with c4:
        best = df.groupby("state")["yield_kg_ha"].mean().idxmax()
        metric_card(TEXT[lang]["best_state"], best)

    st.subheader("AI Insights")
    top_crop = df.groupby("crop")["yield_kg_ha"].mean().sort_values(ascending=False).index[0]
    top_state = df.groupby("state")["yield_kg_ha"].mean().sort_values(ascending=False).index[0]
    rain_corr = df["rainfall_mm"].corr(df["yield_kg_ha"])
    st.write(
        f"Highest average crop productivity appears in **{top_crop}**, while **{top_state}** leads by regional average yield. "
        f"The rainfall-yield correlation in this dataset is **{rain_corr:.2f}**, so rainfall matters but should be read alongside crop type, temperature, and pesticide usage."
    )




def show_analytics(df, reg_results, best_reg_name):
    hero("Data Analytics Dashboard", "Explore crop, rainfall, temperature, and feature relationships with interactive Plotly charts.")
    tab1, tab2, tab3 = st.tabs(["Yield Trends", "Climate Impact", "Model Signals"])
    with tab1:
        state_avg = df.groupby("state", as_index=False)["yield_kg_ha"].mean().sort_values("yield_kg_ha", ascending=False).head(20)
        st.plotly_chart(px.bar(state_avg, x="state", y="yield_kg_ha", title="Top State-wise Yield"), use_container_width=True)
        crop_prod = df.groupby("crop", as_index=False)["yield_kg_ha"].mean().sort_values("yield_kg_ha", ascending=False)
        st.plotly_chart(px.bar(crop_prod, x="crop", y="yield_kg_ha", color="crop", title="Crop-wise Production"), use_container_width=True)
    with tab2:
        sample = df.sample(min(5000, len(df)), random_state=RANDOM_STATE)
        st.plotly_chart(
            px.scatter(sample, x="rainfall_mm", y="yield_kg_ha", color="crop", hover_data=["state"], title="Rainfall vs Yield"),
            use_container_width=True,
        )
        st.plotly_chart(
            px.scatter(sample, x="temperature_c", y="yield_kg_ha", color="crop", hover_data=["state"], title="Temperature vs Yield"),
            use_container_width=True,
        )
        corr = df[["yield_kg_ha", "rainfall_mm", "temperature_c", "pesticides_tonnes", "year"]].corr()
        heatmap = ff.create_annotated_heatmap(
            z=corr.values.round(2), x=list(corr.columns), y=list(corr.index), colorscale="Greens", showscale=True
        )
        heatmap.update_layout(title="Correlation Heatmap")
        st.plotly_chart(heatmap, use_container_width=True)
    with tab3:
        model = reg_results[best_reg_name]["model"]
        estimator = model.named_steps["model"]
        prep = model.named_steps["prep"]
        if hasattr(estimator, "feature_importances_"):
            names = prep.get_feature_names_out()
            imp = pd.DataFrame({"feature": names, "importance": estimator.feature_importances_})
            imp = imp.sort_values("importance", ascending=False).head(18)
            st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="Feature Importance"), use_container_width=True)
        else:
            st.info("Feature importance is available when the best regression model is tree-based.")


def show_recommendations(df, reg_results, cls_results, best_reg_name, best_cls_name):
    hero("AI Recommendation Page", "Generate practical crop, risk, and irrigation guidance from the trained models.")
    state = st.selectbox("State / Region", sorted(df["state"].unique()), key="rec_state")
    crop_options = sorted(df["crop"].unique())
    candidates = []
    state_df = df[df["state"] == state]
    for crop in crop_options:
        source = state_df[state_df["crop"] == crop]
        if source.empty:
            source = df[df["crop"] == crop]
        row = pd.DataFrame(
            [
                {
                    "state": state,
                    "crop": crop,
                    "rainfall_mm": float(source["rainfall_mm"].median()),
                    "temperature_c": float(source["temperature_c"].median()),
                    "pesticides_tonnes": float(source["pesticides_tonnes"].median()),
                }
            ]
        )
        candidates.append((crop, float(reg_results[best_reg_name]["model"].predict(row)[0]), row))
    best_crop, expected, best_row = sorted(candidates, key=lambda x: x[1], reverse=True)[0]
    category = str(cls_results[best_cls_name]["model"].predict(best_row)[0])
    risk = "Low" if category == "High Yield" else "Medium" if category == "Medium Yield" else "High"
    irrigation = "Moderate" if best_row["rainfall_mm"].iloc[0] > 800 else "High"
    a, b, c, d = st.columns(4)
    with a:
        metric_card("Recommended Crop", best_crop)
    with b:
        metric_card("Expected Yield", f"{expected:,.0f} kg/ha")
    with c:
        metric_card("Risk Level", risk)
    with d:
        metric_card("Irrigation Suggestion", irrigation)

    if st.button("Fetch Real-Time Weather"):
        weather = weather_lookup(state)
        if weather:
            st.success(
                f"Current temperature: {weather.get('temperature_2m')} C | Precipitation: {weather.get('precipitation')} mm"
            )
        else:
            st.warning("Live weather was unavailable for this region. The model is using historical dataset values.")


def show_clustering(df):
    hero("Clustering Dashboard", "Identify high, medium, and low productivity regions using unsupervised learning.")
    clustered, metrics = cluster_data(df)
    st.plotly_chart(
        px.scatter(
            clustered,
            x="rainfall_mm",
            y="avg_yield",
            color="cluster_name",
            size="pesticides_tonnes",
            hover_name="state",
            title="Interactive K-Means Cluster Visualization",
        ),
        use_container_width=True,
    )
    st.dataframe(metrics, use_container_width=True)


def show_model_comparison(reg_results, cls_results):
    hero("Model Comparison Dashboard", "Compare regression, classification, and clustering algorithm performance.")
    reg_df = pd.DataFrame(
        [
            {
                "Model": name,
                "R2 Score": vals["R2 Score"],
                "RMSE": vals["RMSE"],
                "MAE": vals["MAE"],
                "Training Time": vals["Training Time"],
            }
            for name, vals in reg_results.items()
        ]
    )
    cls_df = pd.DataFrame(
        [
            {
                "Model": name,
                "Accuracy": vals["Accuracy"],
                "Precision": vals["Precision"],
                "Recall": vals["Recall"],
                "F1 Score": vals["F1 Score"],
                "Training Time": vals["Training Time"],
            }
            for name, vals in cls_results.items()
        ]
    )
    st.subheader("Regression Algorithms")
    st.dataframe(reg_df.sort_values("R2 Score", ascending=False), use_container_width=True)
    st.plotly_chart(px.bar(reg_df, x="Model", y=["R2 Score", "RMSE"], barmode="group"), use_container_width=True)
    st.subheader("Classification Algorithms")
    st.dataframe(cls_df.sort_values("Accuracy", ascending=False), use_container_width=True)
    st.plotly_chart(px.bar(cls_df, x="Model", y=["Accuracy", "F1 Score"], barmode="group"), use_container_width=True)


def main():
    st.set_page_config(page_title="AgriVision AI", page_icon="🌾", layout="wide")
    lang = st.sidebar.selectbox("Language", ["English", "Hindi"])
    theme = st.sidebar.radio("Theme", ["Light", "Dark"], horizontal=True)
    inject_css(theme)
    df = load_data()
    with st.spinner("Training AI/ML models..."):
        reg_results, cls_results, best_reg_name, best_cls_name = train_models(df)

    pages = {
        TEXT[lang]["home"]: lambda: show_home(df, lang),
        TEXT[lang]["predict"]: lambda: prediction_form(df, reg_results, cls_results, best_reg_name, best_cls_name),
        TEXT[lang]["analytics"]: lambda: show_analytics(df, reg_results, best_reg_name),
        TEXT[lang]["recommend"]: lambda: show_recommendations(df, reg_results, cls_results, best_reg_name, best_cls_name),
        TEXT[lang]["clusters"]: lambda: show_clustering(df),
        TEXT[lang]["models"]: lambda: show_model_comparison(reg_results, cls_results),
    }
    st.sidebar.title("AgriVision AI")
    st.sidebar.caption("Smart Crop Yield Prediction and Analysis System")
    selected = st.sidebar.radio("Dashboard", list(pages.keys()))
    pages[selected]()


if __name__ == "__main__":
    main()
