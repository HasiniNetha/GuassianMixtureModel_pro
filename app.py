import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

import plotly.express as px
import matplotlib.pyplot as plt

# ===================================
# PAGE CONFIG
# ===================================

st.set_page_config(
    page_title="Gaussian Mixture Model",
    page_icon="📊",
    layout="wide"
)

st.title("Gaussian Mixture Model (GMM)")
st.subheader("Customer Segmentation - Online Retail Dataset")

# ===================================
# LOAD DATA
# ===================================

@st.cache_data
def load_data():

    df = pd.read_excel(
        "data/Online Retail.xlsx"
    )

    return df

df = load_data()

# ===================================
# DATASET OVERVIEW
# ===================================

st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric(
    "Missing Values",
    int(df.isnull().sum().sum())
)

st.dataframe(df.head())

# ===================================
# DATA CLEANING
# ===================================

st.header("Data Cleaning")

data = df.copy()

data = data.dropna(
    subset=["CustomerID"]
)

data = data[
    data["Quantity"] > 0
]

data = data[
    data["UnitPrice"] > 0
]

st.success(
    f"Rows after cleaning: {data.shape[0]}"
)

# ===================================
# FEATURE ENGINEERING
# ===================================

st.header("Customer Feature Engineering")

data["TotalAmount"] = (
    data["Quantity"] *
    data["UnitPrice"]
)

customer_df = data.groupby(
    "CustomerID"
).agg({

    "Quantity":"sum",

    "TotalAmount":"sum",

    "UnitPrice":"mean",

    "InvoiceNo":"nunique"

}).reset_index()

customer_df.columns = [

    "CustomerID",

    "TotalQuantity",

    "TotalSpending",

    "AvgPrice",

    "Transactions"
]

st.dataframe(
    customer_df.head()
)

# ===================================
# FEATURES
# ===================================

X = customer_df.drop(
    "CustomerID",
    axis=1
)

# ===================================
# SCALING
# ===================================

st.header("Feature Scaling")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ===================================
# GMM PARAMETERS
# ===================================

st.header("GMM Configuration")

n_clusters = st.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=4
)

covariance_type = st.selectbox(
    "Covariance Type",
    [
        "full",
        "tied",
        "diag",
        "spherical"
    ]
)

# ===================================
# GMM MODEL
# ===================================

gmm = GaussianMixture(
    n_components=n_clusters,
    covariance_type=covariance_type,
    random_state=42
)

gmm.fit(X_scaled)

clusters = gmm.predict(
    X_scaled
)

probabilities = gmm.predict_proba(
    X_scaled
)

customer_df["Cluster"] = clusters

customer_df["Confidence"] = (
    probabilities.max(axis=1)
)

# ===================================
# METRICS
# ===================================

st.header("Clustering Results")

col1, col2 = st.columns(2)

col1.metric(
    "Clusters",
    n_clusters
)

col2.metric(
    "Customers",
    len(customer_df)
)

# ===================================
# CLUSTER DISTRIBUTION
# ===================================

st.subheader(
    "Cluster Distribution"
)

cluster_counts = (
    customer_df["Cluster"]
    .value_counts()
    .sort_index()
)

st.bar_chart(
    cluster_counts
)

# ===================================
# PCA VISUALIZATION
# ===================================

st.header(
    "PCA Visualization"
)

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(
    X_scaled
)

plot_df = pd.DataFrame({

    "PC1": X_pca[:,0],

    "PC2": X_pca[:,1],

    "Cluster":
        clusters.astype(str),

    "Confidence":
        customer_df["Confidence"]
})

fig = px.scatter(

    plot_df,

    x="PC1",

    y="PC2",

    color="Cluster",

    size="Confidence",

    title="Gaussian Mixture Clusters"

)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ===================================
# CLUSTER SUMMARY
# ===================================

st.header(
    "Cluster Statistics"
)

summary = customer_df.groupby(
    "Cluster"
).mean(
    numeric_only=True
)

st.dataframe(
    summary
)

# ===================================
# CONFIDENCE DISTRIBUTION
# ===================================

st.header(
    "Cluster Confidence"
)

fig, ax = plt.subplots()

ax.hist(
    customer_df["Confidence"],
    bins=20
)

ax.set_title(
    "Prediction Confidence"
)

ax.set_xlabel(
    "Confidence"
)

ax.set_ylabel(
    "Frequency"
)

st.pyplot(fig)

# ===================================
# CUSTOMER DATA
# ===================================

st.header(
    "Clustered Customers"
)

st.dataframe(
    customer_df.head(100)
)

# ===================================
# DOWNLOAD
# ===================================

csv = customer_df.to_csv(
    index=False
)

st.download_button(

    "Download Results",

    csv,

    "gmm_clusters.csv",

    "text/csv"

)

# ===================================
# MODEL INFORMATION
# ===================================

st.header(
    "Model Information"
)

st.write(
    f"BIC Score: {gmm.bic(X_scaled):.2f}"
)

st.write(
    f"AIC Score: {gmm.aic(X_scaled):.2f}"
)

# ===================================
# INTERPRETATION
# ===================================

st.header(
    "Interpretation"
)

st.markdown(
"""
### Gaussian Mixture Model

- Soft clustering algorithm.
- Assigns probabilities instead of hard labels.
- Models customer groups as Gaussian distributions.
- Suitable for customer segmentation.

### Business Insights

- High spending customers.
- Low spending customers.
- Frequent buyers.
- Premium customers.

### Advantages

- Probabilistic clustering.
- More flexible than K-Means.
- Handles overlapping clusters.
"""
)