import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------------- DATABASE ----------------
def get_connection():
    return sqlite3.connect("finance.db")

def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT,
        description TEXT,
        amount REAL,
        category TEXT
    )
    """)

    conn.commit()
    conn.close()

# ---------------- ML MODEL ----------------
texts = [
    "starbucks coffee", "pizza hut",
    "uber ride", "ola cab",
    "amazon shopping", "flipkart order",
    "electric bill", "water bill"
]

labels = [
    "Food", "Food",
    "Transport", "Transport",
    "Shopping", "Shopping",
    "Bills", "Bills"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

def predict_category(text):
    X_test = vectorizer.transform([text])
    return model.predict(X_test)[0]

# ---------------- IMPORT CSV ----------------
def import_csv(file):
    df = pd.read_csv(file)

    conn = get_connection()
    cursor = conn.cursor()

    for _, row in df.iterrows():
        category = predict_category(str(row['Description']))

        cursor.execute("""
        INSERT INTO transactions (date, description, amount, category)
        VALUES (?, ?, ?, ?)
        """, (row['Date'], row['Description'], row['Amount'], category))

    conn.commit()
    conn.close()

# ---------------- STREAMLIT UI ----------------
st.title("💰 Personal Finance Tracker")

create_table()

menu = st.sidebar.selectbox("Menu", ["Upload CSV", "Dashboard"])

# -------- Upload Section --------
if menu == "Upload CSV":
    st.header("Upload Bank CSV")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file is not None:
        if st.button("Process File"):
            import_csv(file)
            st.success("✅ Data uploaded and saved successfully!")

# -------- Dashboard Section --------
elif menu == "Dashboard":
    st.header("📊 Dashboard")

    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM transactions", conn)
    conn.close()

    if df.empty:
        st.warning("⚠️ No data available. Please upload CSV first.")
    else:
        # Convert date column
        df['date'] = pd.to_datetime(df['date'])

        # Convert amount to positive for charts
        df['amount'] = df['amount'].abs()

        # Extract Year and Month Name
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['month_name'] = df['date'].dt.strftime('%B')

        st.subheader("📋 All Transactions")
        st.dataframe(df)

        # ---------------- FILTERS ----------------
        st.sidebar.subheader("Filters")

        # Year filter
        selected_year = st.sidebar.selectbox(
            "Select Year",
            sorted(df['year'].unique())
        )

        # Filter by year first
        df_year = df[df['year'] == selected_year]

        # Month filter (names instead of numbers)
        selected_month = st.sidebar.selectbox(
            "Select Month",
            df_year['month_name'].unique()
        )

        # Final filter
        filtered_df = df_year[df_year['month_name'] == selected_month]

        st.subheader("📌 Filtered Data")
        st.dataframe(filtered_df)

        # ---------------- CHARTS ----------------
        if not filtered_df.empty:

            summary = filtered_df.groupby("category")["amount"].sum().reset_index()

            st.subheader("📊 Expense Distribution")

            # Pie Chart
            fig = px.pie(
                summary,
                names='category',
                values='amount',
                title=f"Expenses for {selected_month} {selected_year}"
            )
            st.plotly_chart(fig)

            # Bar Chart
            fig2 = px.bar(
                summary,
                x="category",
                y="amount",
                title="Spending by Category"
            )
            st.plotly_chart(fig2)

        else:
            st.warning("⚠️ No data available for selected filters")
