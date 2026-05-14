import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Finance Cluster App",
    layout="wide"
)

# =========================
# TITLE
# =========================

st.title("💰 Personal Finance Spending Clusters")

st.write("Machine Learning Based Spending Analysis")

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

else:

    st.warning("Please upload a CSV file")

    st.stop()

# =========================
# SHOW DATASET
# =========================

st.subheader("📄 Dataset")

st.dataframe(data)

# =========================
# PREPROCESSING
# =========================

x = data.drop("UserID", axis=1)

scaler = StandardScaler()

x_scaled = scaler.fit_transform(x)

# =========================
# ELBOW METHOD
# =========================

st.subheader("📉 Elbow Method")

wcss = []

for i in range(1, 11):

    km = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    km.fit(x_scaled)

    wcss.append(km.inertia_)

fig1, ax1 = plt.subplots(figsize=(6,4))

ax1.plot(
    range(1,11),
    wcss,
    marker='o'
)

ax1.set_title("Elbow Method")

ax1.set_xlabel("Number of Clusters")

ax1.set_ylabel("WCSS")

ax1.grid(True)

st.pyplot(fig1)

# =========================
# APPLY KMEANS
# =========================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

data["Cluster"] = kmeans.fit_predict(x_scaled)

# =========================
# SHOW CLUSTERED DATA
# =========================

st.subheader("🧠 Clustered Data")

st.dataframe(data)

# =========================
# CLUSTER VISUALIZATION
# =========================

st.subheader("📊 Cluster Visualization")

fig2, ax2 = plt.subplots(figsize=(8,6))

scatter = ax2.scatter(
    data["Food"],
    data["Shopping"],
    c=data["Cluster"],
    cmap="viridis",
    s=120
)

ax2.set_xlabel("Food Spending")

ax2.set_ylabel("Shopping Spending")

ax2.set_title("Finance Spending Clusters")

plt.colorbar(scatter)

st.pyplot(fig2)

# =========================
# CLUSTER COUNT
# =========================

cluster_count = data["Cluster"].value_counts()

st.subheader("📌 Cluster Count")

st.bar_chart(cluster_count)

# =========================
# PIE CHART
# =========================

st.subheader("🥧 Cluster Distribution")

fig3, ax3 = plt.subplots()

ax3.pie(
    cluster_count,
    labels=cluster_count.index,
    autopct='%1.1f%%'
)

st.pyplot(fig3)

# =========================
# AI INSIGHTS
# =========================

st.subheader("🤖 AI Financial Insights")

for i in range(len(data)):

    if data["Shopping"][i] > 15000:

        st.warning(
            f"User {data['UserID'][i]} spends heavily on shopping."
        )

    elif data["Food"][i] > 7000:

        st.info(
            f"User {data['UserID'][i]} spends more on food."
        )

    else:

        st.success(
            f"User {data['UserID'][i]} has balanced spending."
        )

# =========================
# SUCCESS MESSAGE
# =========================

st.success("Project Executed Successfully 😎")