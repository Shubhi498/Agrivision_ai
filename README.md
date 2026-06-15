# AgriVision AI

AgriVision AI is a Streamlit dashboard for crop yield prediction, productivity classification, clustering analysis, model comparison, and AI-style farming recommendations.

## Dataset

The app uses the Crop Yield Prediction Dataset from Kaggle:
https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset

The merged dataset is stored at:

```text
data/yield_df.csv
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Features

- Regression yield prediction with Linear Regression, Decision Tree, Random Forest, and Gradient Boosting
- Productivity classification into High, Medium, and Low yield levels
- K-Means, hierarchical, and DBSCAN clustering metrics
- Plotly analytics dashboard with state, crop, rainfall, temperature, correlation, and feature importance views
- Farmer recommendation page with risk, irrigation, and crop suggestions
- PDF report download
- Dark and light mode
- English and Hindi interface labels
- Optional live weather lookup through Open-Meteo
