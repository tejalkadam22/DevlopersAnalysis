# DevScope — Data Warehouse, Dimensional Modeling & Data Mining Suite

An interactive Streamlit dashboard based on the Stack Overflow Developer Survey 2022, featuring a single-file architecture (`app.py`) ready for Streamlit Community Cloud deployment.

## Project Structure

```text
DevScope_Streamlit_Ready_v2/
├── app.py
├── eda.ipynb
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── survey_cleaned.csv.gz
```

## Implemented Modules

- **Traditional Data Warehouse & Star Schema**: Full ETL pipeline loading into a relational SQLite Star Schema (`Fact_Developer_Survey` + `Dim_Geography`, `Dim_Education`, `Dim_Employment`, `Dim_Organization`), interactive Star Schema ER diagram, and SQL OLAP Star-Join aggregations.
- **Apriori Association Rule Mining**: Level-wise Apriori algorithm (join + prune) computing frequent itemsets, support, confidence, lift, and leverage.
- **Decision Tree Model**: CART Decision Tree Classifier and Regressor with Gini/Entropy/MSE criteria, visual tree diagram, feature importances, and text IF-THEN rules.
- **Analytics & Regression**: Overview KPIs, Technology Trends, Global Developer Map, Salary & Experience, Education & Employment, Regression Analysis, and Insights & Data export.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Extract this ZIP archive.
2. Push the contents (`app.py`, `requirements.txt`, `data/survey_cleaned.csv.gz`) to a GitHub repository.
3. On Streamlit Community Cloud, select your repository and set the main file path to `app.py`.
4. Click **Deploy**.
