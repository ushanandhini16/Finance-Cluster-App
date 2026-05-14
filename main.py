import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==============================
# LOAD DATASET
# ==============================

data = pd.read_csv("finance_data.csv")

print("========== ORIGINAL DATA ==========\n")
print(data)

# ==============================
# REMOVE USER ID
# ==============================

x = data.drop("UserID", axis=1)

# ==============================
# NORMALIZE DATA
# ==============================

scaler = StandardScaler()

x_scaled = scaler.fit_transform(x)

# ==============================
# ELBOW METHOD
# ==============================

wcss = []

for i in range(1, 11):

    km = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    km.fit(x_scaled)

    wcss.append(km.inertia_)

# Elbow Graph

plt.figure(figsize=(8,5))

plt.plot(
    range(1,11),
    wcss,
    marker='o'
)

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.grid(True)

plt.show()

# ==============================
# APPLY KMEANS
# ==============================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Predict Clusters

data["Cluster"] = kmeans.fit_predict(x_scaled)

# ==============================
# SHOW RESULT
# ==============================

print("\n========== CLUSTERED DATA ==========\n")

print(data)

# ==============================
# VISUALIZATION
# ==============================

plt.figure(figsize=(10,7))

scatter = plt.scatter(
    data["Food"],
    data["Shopping"],
    c=data["Cluster"],
    cmap="viridis",
    s=150,
    edgecolors='black'
)

# Titles

plt.title(
    "Personal Finance Spending Clusters",
    fontsize=16
)

plt.xlabel(
    "Food Spending",
    fontsize=12
)

plt.ylabel(
    "Shopping Spending",
    fontsize=12
)

# User Labels

for i in range(len(data)):

    plt.annotate(
        data["UserID"][i],
        (
            data["Food"][i],
            data["Shopping"][i]
        ),
        textcoords="offset points",
        xytext=(5,5),
        fontsize=9
    )

# Color Bar

plt.colorbar(
    scatter,
    label="Cluster"
)

# Grid

plt.grid(True)

# Show Graph

plt.show()