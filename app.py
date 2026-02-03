import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, inspect, text


st.set_page_config(page_title="Auto Insights", layout="wide")


@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_data(show_spinner=False)
def load_table(connection_url: str, table_name: str, limit: int) -> pd.DataFrame:
    engine = create_engine(connection_url)
    query = text(f"SELECT * FROM {table_name} LIMIT :limit")
    with engine.connect() as conn:
        return pd.read_sql(query, conn, params={"limit": limit})


@st.cache_data(show_spinner=False)
def load_query(connection_url: str, sql_query: str) -> pd.DataFrame:
    engine = create_engine(connection_url)
    with engine.connect() as conn:
        return pd.read_sql(text(sql_query), conn)


def summarize_dataframe(df: pd.DataFrame) -> None:
    st.subheader("Dataset overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", f"{df.shape[1]:,}")
    col3.metric("Missing cells", f"{df.isna().sum().sum():,}")

    st.subheader("Column details")
    details = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_%": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(),
        }
    ).sort_values(by="missing_%", ascending=False)
    st.dataframe(details, use_container_width=True)

    st.subheader("Preview")
    st.dataframe(df.head(25), use_container_width=True)


def numeric_insights(df: pd.DataFrame) -> None:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        st.info("No numeric columns found for statistical insights.")
        return

    st.subheader("Numeric summary")
    st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

    selected_col = st.selectbox("Choose a numeric column", numeric_cols)
    hist_fig = px.histogram(df, x=selected_col, nbins=30, title=f"Distribution of {selected_col}")
    st.plotly_chart(hist_fig, use_container_width=True)

    if len(numeric_cols) > 1:
        st.subheader("Correlation heatmap")
        corr = df[numeric_cols].corr(numeric_only=True)
        heatmap_fig = px.imshow(corr, text_auto=True, aspect="auto")
        st.plotly_chart(heatmap_fig, use_container_width=True)


def categorical_insights(df: pd.DataFrame) -> None:
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
    if not categorical_cols:
        st.info("No categorical columns found for categorical insights.")
        return

    st.subheader("Categorical summaries")
    selected_cat = st.selectbox("Choose a categorical column", categorical_cols)
    counts = df[selected_cat].astype(str).value_counts().head(20).reset_index()
    counts.columns = [selected_cat, "count"]
    bar_fig = px.bar(counts, x=selected_cat, y="count", title=f"Top values in {selected_cat}")
    st.plotly_chart(bar_fig, use_container_width=True)


def show_insights(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("The dataset is empty. Please select another source.")
        return

    summarize_dataframe(df)
    numeric_insights(df)
    categorical_insights(df)


st.title("Auto Insights")

with st.sidebar:
    st.header("Data source")
    source = st.radio("Choose a data source", ["CSV upload", "Database connection"])

    df = None

    if source == "CSV upload":
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
        if uploaded is not None:
            df = load_csv(uploaded)

    if source == "Database connection":
        connection_url = st.text_input(
            "SQLAlchemy connection URL",
            placeholder="postgresql+psycopg2://user:password@host:5432/dbname",
        )
        if connection_url:
            try:
                engine = create_engine(connection_url)
                inspector = inspect(engine)
                tables = inspector.get_table_names()
            except Exception as exc:
                st.error(f"Unable to connect: {exc}")
                tables = []

            mode = st.radio("Load mode", ["Table", "Custom SQL"])
            if mode == "Table" and tables:
                table_name = st.selectbox("Select table", tables)
                limit = st.number_input("Row limit", min_value=100, max_value=50000, value=5000, step=100)
                if st.button("Load table"):
                    df = load_table(connection_url, table_name, limit)
            elif mode == "Custom SQL":
                sql_query = st.text_area("SQL query", height=150)
                if st.button("Run query"):
                    if sql_query.strip():
                        df = load_query(connection_url, sql_query)
                    else:
                        st.warning("Please provide a SQL query.")
            elif mode == "Table":
                st.info("No tables found. Check your connection or permissions.")

if df is None:
    st.info("Select a data source to generate insights.")
else:
    show_insights(df)
