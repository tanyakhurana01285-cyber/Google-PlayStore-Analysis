import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage
from datetime import datetime
from zoneinfo import ZoneInfo
import plotly.express as px 
import zipfile
import plotly.graph_objects as go
# Page settings
st.set_page_config(
    page_title="Google Play Store Analysis",
    layout="wide"
)

# Load project files
category_data = pd.read_csv(
    "category_performance.csv", index_col=0
)

normalized_df = pd.read_csv(
    "normalized_data.csv", index_col=0
)

top10_categories = pd.read_csv(
    "top10_categories.csv"
)["Category"].tolist()
# Load original Google Play Store dataset
with zipfile.ZipFile("googleplaystore.csv.zip", "r") as zip_ref:
    with zip_ref.open("googleplaystore.csv") as file:
        df = pd.read_csv(file)
# ==========================================
# CLUSTERED HEATMAP DATA CLEANING
# ==========================================

cluster_df = df.copy()

# Clean Rating and Reviews
cluster_df["Rating"] = pd.to_numeric(
    cluster_df["Rating"], errors="coerce"
)

cluster_df["Reviews"] = pd.to_numeric(
    cluster_df["Reviews"], errors="coerce"
)

# Clean Installs
cluster_df["Installs"] = pd.to_numeric(
    cluster_df["Installs"].astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False),
    errors="coerce"
)

# Convert Size into MB
def cluster_size_to_mb(size):
    try:
        size = str(size).strip()

        if size.endswith("M"):
            return float(size.replace("M", ""))

        elif size.endswith("k"):
            return float(size.replace("k", "")) / 1024

        return None
    except:
        return None

cluster_df["Size_MB"] = cluster_df["Size"].apply(
    cluster_size_to_mb
)

# Convert Last Updated into datetime
cluster_df["Last Updated"] = pd.to_datetime(
    cluster_df["Last Updated"],
    errors="coerce"
)

# Apply January and eligibility filters
cluster_df = cluster_df[
    (cluster_df["Rating"] >= 4.0) &
    (cluster_df["Size_MB"] > 10) &
    (cluster_df["Installs"] >= 10000) &
    (cluster_df["Reviews"] > 1000) &
    (cluster_df["Last Updated"].dt.month == 1) &
    (~cluster_df["App"].astype(str).str.contains(
        r"\d", regex=True
    ))
].copy()
# ==========================================
# CALCULATE CATEGORY PERFORMANCE METRICS
# ==========================================

# Calculate metrics for each category
category_metrics = (
    cluster_df.groupby("Category")
    .apply(
        lambda x: pd.Series({
            "Weighted_Rating": (
                (x["Rating"] * x["Reviews"]).sum()
                / x["Reviews"].sum()
            ),
            "Total_Reviews": x["Reviews"].sum(),
            "Total_Installs": x["Installs"].sum(),
            "Average_Size": x["Size_MB"].mean(),
            "Engagement_Rate": (
                x["Reviews"].sum()
                / x["Installs"].sum() * 100
            ),
            "Update_Frequency": x["App"].nunique()
        }),
        include_groups=False
    )
    .reset_index()
)

# Select top 10 categories by total installs
category_metrics = (
    category_metrics
    .sort_values("Total_Installs", ascending=False)
    .head(10)
    .set_index("Category")
)

st.subheader("Top 10 Category Performance Metrics")

st.dataframe(
    category_metrics.round(2),
    use_container_width=True
)
# ==========================================
# Z-SCORE NORMALIZATION
# ==========================================

cluster_metrics = [
    "Weighted_Rating",
    "Total_Reviews",
    "Total_Installs",
    "Average_Size",
    "Engagement_Rate",
    "Update_Frequency"
]

# Normalize all six metrics using Z-score
normalized_cluster_metrics = category_metrics[cluster_metrics].copy()

for metric in cluster_metrics:
    mean_value = normalized_cluster_metrics[metric].mean()
    std_value = normalized_cluster_metrics[metric].std(ddof=0)

    if std_value == 0:
        normalized_cluster_metrics[metric] = 0
    else:
        normalized_cluster_metrics[metric] = (
            normalized_cluster_metrics[metric] - mean_value
        ) / std_value

# Calculate equal-weighted composite score
category_metrics["Composite_Score"] = (
    normalized_cluster_metrics[cluster_metrics].mean(axis=1)
)

# Dynamically rank categories
category_metrics["Rank"] = (
    category_metrics["Composite_Score"]
    .rank(ascending=False, method="dense")
    .astype(int)
)

st.subheader("Category Composite Performance Ranking")

st.dataframe(
    category_metrics[
        ["Composite_Score", "Rank"]
    ].sort_values("Rank"),
    use_container_width=True
)
# Metrics
metrics = [
    "Weighted_Rating",
    "Total_Reviews",
    "Total_Installs",
    "Average_Size"
]

# Calculate composite scores
score_data = normalized_df[metrics].copy()
score_data["Average_Size"] *= -1

score_data["Composite_Score"] = (
    score_data["Weighted_Rating"] * 0.35
    + score_data["Total_Reviews"] * 0.25
    + score_data["Total_Installs"] * 0.25
    + score_data["Average_Size"] * 0.15
)

ranking = score_data.sort_values(
    "Composite_Score", ascending=False
)

# Dashboard title
st.title("Google Play Store App Performance Analysis")
st.write("Interactive Clustered Heatmap Dashboard")

st.divider()

# Category ranking
st.subheader("Category Performance Ranking")
st.dataframe(ranking.round(2), use_container_width=True)

# Top and bottom categories
col1, col2 = st.columns(2)

with col1:
    st.subheader("Top 3 Categories")
    st.dataframe(
        ranking.head(3)[["Composite_Score"]].round(2)
    )

with col2:
    st.subheader("Bottom 3 Categories")
    st.dataframe(
        ranking.tail(3)[["Composite_Score"]].round(2)
    )

st.divider()

# ==========================================
# INTERACTIVE CLUSTERED HEATMAP
# ==========================================

now = datetime.now(ZoneInfo("Asia/Kolkata"))

if 15 <= now.hour < 17:

    st.subheader("Interactive Clustered Heatmap")

    choice = st.radio(
        "Choose data type:",
        ["Normalized Data", "Raw Data"],
        horizontal=True,
        key="cluster_data_choice"
    )

    # Select raw or normalized values
    if choice == "Raw Data":
        display_data = category_metrics[cluster_metrics].copy()
    else:
        display_data = normalized_cluster_metrics.copy()

    # Identify top 3 and bottom 3 categories
    top3 = set(
        category_metrics.nlargest(
            3, "Composite_Score"
        ).index
    )

    bottom3 = set(
        category_metrics.nsmallest(
            3, "Composite_Score"
        ).index
    )

    # Add ranking annotations to category names
    display_labels = []

    for category in display_data.index:

        if category in top3:
            display_labels.append(f"★ {category} (Top 3)")

        elif category in bottom3:
            display_labels.append(f"▼ {category} (Bottom 3)")

        else:
            display_labels.append(category)

    display_data.index = display_labels

    # Hierarchical clustering based on normalized metrics
    cluster_linkage = linkage(
        normalized_cluster_metrics[cluster_metrics],
        method="ward",
        metric="euclidean"
    )

    # Create clustered heatmap
    graph = sns.clustermap(
        display_data,
        row_linkage=cluster_linkage,
        col_cluster=False,
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        figsize=(14, 9)
    )

    graph.fig.suptitle(
        "Top 10 App Categories – Performance Heatmap",
        y=1.02
    )

    st.pyplot(graph.fig)
    plt.close(graph.fig)

    st.caption(
        "★ Top 3 categories | ▼ Bottom 3 categories"
    )

else:
    st.warning(
        "The Clustered Heatmap is available only "
        "between 3:00 PM and 5:00 PM IST."
    )
# ==========================================
# STEP 10: INTERACTIVE HIERARCHICAL SUNBURST
# ==========================================

st.header("Interactive Hierarchical Sunburst Chart")
# Step 4: Prepare data for Sunburst Chart
# Step 4: Prepare data for Sunburst Chart

sunburst_df = df.copy()

# Convert Rating into numeric
sunburst_df["Rating"] = pd.to_numeric(
    sunburst_df["Rating"], errors="coerce"
)

# Convert Reviews into numeric
sunburst_df["Reviews"] = pd.to_numeric(
    sunburst_df["Reviews"], errors="coerce"
)

# Clean Installs column
sunburst_df["Installs"] = (
    sunburst_df["Installs"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False)
)

sunburst_df["Installs"] = pd.to_numeric(
    sunburst_df["Installs"], errors="coerce"
)

# Convert Size into MB
def convert_size_to_mb(size):
    if pd.isna(size):
        return None

    size = str(size).strip()

    if size.endswith("M"):
        return float(size.replace("M", ""))

    elif size.endswith("k"):
        return float(size.replace("k", "")) / 1024

    else:
        return None

sunburst_df["Size_MB"] = sunburst_df["Size"].apply(
    convert_size_to_mb
)

# Remove missing values
sunburst_df = sunburst_df.dropna(
    subset=[
        "Rating",
        "Reviews",
        "Installs",
        "Size_MB"
    ]
)

# Apply eligibility filters
sunburst_df = sunburst_df[
    (sunburst_df["Rating"] >= 4.0) &
    (sunburst_df["Installs"] > 10000) &
    (sunburst_df["Reviews"] > 1000) &
    (sunburst_df["Size_MB"] >= 15) &
    (sunburst_df["Size_MB"] <= 80)
]

# Remove app names containing numbers
sunburst_df = sunburst_df[
    ~sunburst_df["App"].astype(str).str.contains(
        r"\d", regex=True
    )
]

# Exclude categories beginning with A, C, G, S
sunburst_df = sunburst_df[
    ~sunburst_df["Category"].astype(str).str.startswith(
        ("A", "C", "G", "S")
    )
]

# Display results
st.write(
    "Eligible apps for Sunburst Chart:",
    len(sunburst_df)
)

st.write(
    "Eligible categories:",
    sunburst_df["Category"].nunique()
)
# Step 5: Select Top 5 Eligible Categories

# Calculate total installs for each category
category_installs = (
    sunburst_df.groupby("Category")["Installs"]
    .sum()
    .sort_values(ascending=False)
)

# Select top 5 categories
top5_sunburst_categories = (
    category_installs.head(5).index.tolist()
)

# Keep only top 5 categories
sunburst_df = sunburst_df[
    sunburst_df["Category"].isin(
        top5_sunburst_categories
    )
]

# Display top 5 categories
st.subheader("Top 5 Categories by Global Installs")

st.dataframe(
    category_installs.head(5).reset_index(),
    use_container_width=True
)

st.write(
    "Apps included in top 5 categories:",
    len(sunburst_df)
)
# Step 6: Create App Type and Rating Bands

# Clean App Type column
sunburst_df["Type"] = (
    sunburst_df["Type"].astype(str).str.strip()
)

# Keep only Free and Paid apps
sunburst_df = sunburst_df[
    sunburst_df["Type"].isin(["Free", "Paid"])
]

# Create Rating Bands
sunburst_df["Rating_Band"] = pd.cut(
    sunburst_df["Rating"],
    bins=[4.0, 4.2, 4.5, 4.7, 5.000001],
    labels=[
        "4.0–4.2",
        "4.2–4.5",
        "4.5–4.7",
        "4.7–5.0"
    ],
    right=False
)

# Remove missing rating bands
sunburst_df = sunburst_df.dropna(
    subset=["Rating_Band"]
)

# Display App Type counts
st.subheader("App Type Distribution")

st.write(
    sunburst_df["Type"].value_counts()
)

# Display Rating Band counts
st.subheader("Rating Band Distribution")

st.write(
    sunburst_df["Rating_Band"].value_counts()
)
# Step 7: Calculate weighted rating and segment totals

sunburst_summary = (
    sunburst_df.groupby(
        ["Category", "Type", "Rating_Band"],
        observed=True
    )
    .apply(
        lambda x: pd.Series({
            "Total_Installs": x["Installs"].sum(),
            "Total_Reviews": x["Reviews"].sum(),
            "Weighted_Rating": (
                (x["Rating"] * x["Reviews"]).sum()
                / x["Reviews"].sum()
            )
        }),
        include_groups=False
    )
    .reset_index()
)

# Display summary
st.subheader("Sunburst Segment Calculations")

st.dataframe(
    sunburst_summary.round(2),
    use_container_width=True
)
# Step 8: Calculate Parent Contribution

# Calculate total installs for each category
category_totals = (
    sunburst_df.groupby("Category")["Installs"]
    .sum()
)

# Calculate total installs for each App Type
type_totals = (
    sunburst_df.groupby(
        ["Category", "Type"]
    )["Installs"].sum()
)

# Calculate percentage contribution
sunburst_summary["Parent_Contribution"] = (
    sunburst_summary.apply(
        lambda row: (
            row["Total_Installs"] /
            type_totals.loc[
                (row["Category"], row["Type"])
            ] * 100
        ),
        axis=1
    )
)

# Display percentage contribution
st.subheader("Parent Contribution Analysis")

st.dataframe(
    sunburst_summary[
        [
            "Category",
            "Type",
            "Rating_Band",
            "Total_Installs",
            "Parent_Contribution"
        ]
    ].round(2),
    use_container_width=True
)

# ==========================================
# STEP 9: INTERACTIVE HIERARCHICAL SUNBURST
# ==========================================

# Sunburst Chart: Visible only from 6 PM to 8 PM IST
now = datetime.now(ZoneInfo("Asia/Kolkata"))

if 18 <= now.hour < 20:
    st.subheader("Global App Performance – Sunburst Chart")
    
    # Category translations
    category_translation = {
        "BUSINESS": "வணிகம்",
        "TRAVEL_AND_LOCAL": "Voyages et infos locales",
        "PRODUCTIVITY": "Productividad"
    }
    
    nodes = []

    # Calculate weighted rating
    def weighted_rating(data):
        total_reviews = data["Reviews"].sum()
    
        if total_reviews == 0:
            return 0
    
        return (
            (data["Rating"] * data["Reviews"]).sum()
            / total_reviews
        )
    
    
    # Add a hierarchy node
    def add_node(node_id, label, parent, data, parent_installs):
        installs = data["Installs"].sum()
        reviews = data["Reviews"].sum()
        rating = weighted_rating(data)
    
        contribution = (
            installs / parent_installs * 100
            if parent_installs > 0 else 100
        )
    
        display_label = f"★ {label}" if installs > 1000000 else label
    
        nodes.append({
            "id": node_id,
            "label": label,
            "text": display_label,
            "parent": parent,
            "installs": installs,
            "reviews": reviews,
            "rating": rating,
            "contribution": contribution
        })
    
    
    # Root level
    global_installs = sunburst_df["Installs"].sum()
    
    add_node(
        "Global",
        "Global",
        "",
        sunburst_df,
        global_installs
    )
    
    # Category level
    for category in sunburst_df["Category"].unique():
    
        category_data = sunburst_df[
            sunburst_df["Category"] == category
        ]
    
        category_label = category_translation.get(
            category, category.replace("_", " ").title()
        )
    
        category_id = f"Global/{category}"
    
        add_node(
            category_id,
            category_label,
            "Global",
            category_data,
            global_installs
        )
    
        category_installs = category_data["Installs"].sum()
    
        # App Type level
        for app_type in category_data["Type"].unique():
    
            type_data = category_data[
                category_data["Type"] == app_type
            ]
    
            type_id = f"{category_id}/{app_type}"
    
            add_node(
                type_id,
                app_type,
                category_id,
                type_data,
                category_installs
            )
    
            type_installs = type_data["Installs"].sum()
    
            # Rating Band level
            for band in type_data["Rating_Band"].unique():
    
                band_data = type_data[
                    type_data["Rating_Band"] == band
                ]
    
                add_node(
                    f"{type_id}/{band}",
                    str(band),
                    type_id,
                    band_data,
                    type_installs
                )
    
    
    # Convert nodes into chart data
    chart_df = pd.DataFrame(nodes)
    
    fig = go.Figure(go.Sunburst(
        ids=chart_df["id"],
        labels=chart_df["label"],
        parents=chart_df["parent"],
        values=chart_df["installs"],
        branchvalues="total",
        text=chart_df["text"],
        textinfo="text",
        insidetextorientation="radial",
        customdata=chart_df[
            ["installs", "rating", "reviews", "contribution"]
        ].to_numpy(),
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Total Installs: %{customdata[0]:,.0f}<br>"
            "Weighted Rating: %{customdata[1]:.2f}<br>"
            "Total Reviews: %{customdata[2]:,.0f}<br>"
            "Parent Contribution: %{customdata[3]:.2f}%"
            "<extra></extra>"
        ),
        marker=dict(
            colors=chart_df["rating"],
            colorscale="RdYlGn",
            cmin=4,
            cmax=5,
            showscale=True,
            colorbar=dict(title="Weighted Rating"),
            line=dict(width=1, color="white")
        )
    ))
    
    fig.update_layout(
        title="Global → Category → App Type → Rating Band",
        height=750,
        margin=dict(t=60, l=10, r=10, b=10)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.caption(
        "★ indicates segments with more than 1 million installs. "
        "Click a segment to explore its subcategories."
    )
else:
    st.warning(
        "The Sunburst Chart is available only between "
        "6:00 PM and 8:00 PM IST."
    )

# ==========================================
# STEP 11: FREE VS PAID RADAR CHART
# STEP 1: CLEAN DATA
# ==========================================

radar_df = df.copy()

# Clean Rating
radar_df["Rating"] = pd.to_numeric(
    radar_df["Rating"], errors="coerce"
)

# Clean Reviews
radar_df["Reviews"] = pd.to_numeric(
    radar_df["Reviews"], errors="coerce"
)

# Clean Installs
radar_df["Installs"] = (
    radar_df["Installs"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False)
)

radar_df["Installs"] = pd.to_numeric(
    radar_df["Installs"], errors="coerce"
)

# Clean Size into MB
def radar_size_to_mb(size):
    if pd.isna(size):
        return None

    size = str(size).strip()

    if size.endswith("M"):
        return float(size.replace("M", ""))

    elif size.endswith("k"):
        return float(size.replace("k", "")) / 1024

    return None

radar_df["Size_MB"] = radar_df["Size"].apply(
    radar_size_to_mb
)

# Clean Price into numeric dollars
radar_df["Price"] = (
    radar_df["Price"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

radar_df["Price"] = pd.to_numeric(
    radar_df["Price"], errors="coerce"
)

# Clean Android Version
radar_df["Android_Version"] = pd.to_numeric(
    radar_df["Android Ver"]
    .astype(str)
    .str.extract(r"(\d+(?:\.\d+)?)")[0],
    errors="coerce"
)

# Display cleaning results
st.subheader("Radar Chart Data Cleaning")

st.write("Total records:", len(radar_df))

st.write(
    "Missing values after cleaning:"
)

st.write(
    radar_df[
        [
            "Rating",
            "Reviews",
            "Installs",
            "Size_MB",
            "Price",
            "Android_Version"
        ]
    ].isna().sum()
)

# ==========================================
# STEP 2: APPLY ELIGIBILITY FILTERS
# ==========================================

# Calculate paid app revenue
radar_df["Revenue"] = (
    radar_df["Installs"] * radar_df["Price"]
)

# Apply eligibility filters
radar_df = radar_df[
    (radar_df["Installs"] >= 10000) &
    (radar_df["Android_Version"] > 4.0) &
    (radar_df["Size_MB"] > 15) &
    (radar_df["Content Rating"] == "Everyone") &
    (radar_df["App"].astype(str).str.len() <= 30) &
    (radar_df["Type"].isin(["Free", "Paid"])) &
    (
        (radar_df["Type"] == "Free") |
        (radar_df["Revenue"] > 10000)
    )
].copy()

# Display filtered results
st.subheader("Radar Chart Eligibility Results")

st.write(
    "Eligible apps:",
    len(radar_df)
)

st.write(
    "Eligible categories:",
    radar_df["Category"].nunique()
)

st.write(
    "Free and Paid app counts:"
)

st.write(
    radar_df["Type"].value_counts()
)
# ==========================================
# STEP 3: FIND TOP 5 CATEGORIES
# ==========================================

top5_radar_categories = (
    radar_df.groupby("Category")["Installs"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .index.tolist()
)

st.subheader("Top 5 Categories by Installs")

st.write(top5_radar_categories)
# ==========================================
# STEP 4: CALCULATE PERFORMANCE METRICS
# ==========================================

# Calculate weighted rating
radar_df["Weighted_Rating"] = (
    radar_df["Rating"] * radar_df["Reviews"]
)

# Calculate engagement rate
radar_df["Engagement_Rate"] = (
    radar_df["Reviews"] /
    radar_df["Installs"] * 100
)

# Keep only top 5 categories
radar_top5_df = radar_df[
    radar_df["Category"].isin(top5_radar_categories)
].copy()

# Calculate metrics for Free and Paid apps
radar_summary = (
    radar_top5_df
    .groupby(["Category", "Type"])
    .agg(
        Average_Installs=("Installs", "mean"),
        Weighted_Rating_Sum=("Weighted_Rating", "sum"),
        Total_Reviews=("Reviews", "sum"),
        Average_Size=("Size_MB", "mean"),
        Revenue=("Revenue", "sum"),
        Total_Installs=("Installs", "sum"),
        Total_Weighted_Reviews=("Reviews", "sum")
    )
    .reset_index()
)

# Final weighted rating
radar_summary["Weighted_Rating"] = (
    radar_summary["Weighted_Rating_Sum"] /
    radar_summary["Total_Weighted_Reviews"]
)

# Overall engagement rate
radar_summary["Engagement_Rate"] = (
    radar_summary["Total_Reviews"] /
    radar_summary["Total_Installs"] * 100
)

st.subheader("Free vs Paid Performance Metrics")

st.dataframe(radar_summary)
# ==========================================
# STEP 5: PERCENTILE NORMALIZATION
# ==========================================

radar_metrics = [
    "Average_Installs",
    "Weighted_Rating",
    "Total_Reviews",
    "Average_Size",
    "Revenue",
    "Engagement_Rate"
]

# Normalize every metric using percentile ranking
for metric in radar_metrics:
    radar_summary[metric + "_Normalized"] = (
        radar_summary[metric].rank(pct=True) * 100
    )

st.subheader("Normalized Performance Metrics")

st.dataframe(
    radar_summary[
        ["Category", "Type"] +
        [metric + "_Normalized" for metric in radar_metrics]
    ]
)
# ==========================================
# STEP 6: COMPOSITE PERFORMANCE SCORE
# ==========================================

normalized_columns = [
    metric + "_Normalized"
    for metric in radar_metrics
]

# Calculate average score across all six metrics
radar_summary["Performance_Score"] = (
    radar_summary[normalized_columns].mean(axis=1)
)

# Display better-performing app type
st.subheader("Composite Performance Score")

st.dataframe(
    radar_summary[
        ["Category", "Type", "Performance_Score"]
    ].sort_values(
        by="Performance_Score",
        ascending=False
    )
)
# ==========================================
# STEP 7: CATEGORY DROPDOWN
# ==========================================

st.subheader("Select Category for Radar Chart")

category_options = [
    "Overall Comparison"
] + top5_radar_categories

selected_radar_category = st.selectbox(
    "Choose a category:",
    category_options,
    key="radar_category_dropdown"
)

st.write("Selected:", selected_radar_category)
# ==========================================
# STEP 8: PREPARE RADAR CHART DATA
# ==========================================

if selected_radar_category == "Overall Comparison":

    radar_plot_data = (
        radar_top5_df
        .groupby("Type")
        .agg(
            Average_Installs=("Installs", "mean"),
            Weighted_Rating_Sum=("Weighted_Rating", "sum"),
            Total_Reviews=("Reviews", "sum"),
            Average_Size=("Size_MB", "mean"),
            Revenue=("Revenue", "sum"),
            Total_Installs=("Installs", "sum"),
            Total_Weighted_Reviews=("Reviews", "sum")
        )
        .reset_index()
    )

    radar_plot_data["Weighted_Rating"] = (
        radar_plot_data["Weighted_Rating_Sum"] /
        radar_plot_data["Total_Weighted_Reviews"]
    )

    radar_plot_data["Engagement_Rate"] = (
        radar_plot_data["Total_Reviews"] /
        radar_plot_data["Total_Installs"] * 100
    )

else:

    radar_plot_data = radar_summary[
        radar_summary["Category"] == selected_radar_category
    ].copy()

# Normalize selected data for the radar chart
for metric in radar_metrics:

    radar_plot_data[metric + "_Normalized"] = (
        radar_plot_data[metric].rank(pct=True) * 100
    )

# Calculate selected comparison scores
radar_plot_data["Performance_Score"] = (
    radar_plot_data[
        [metric + "_Normalized" for metric in radar_metrics]
    ].mean(axis=1)
)

st.subheader("Prepared Radar Chart Data")

st.dataframe(
    radar_plot_data[
        ["Type"] +
        [metric + "_Normalized" for metric in radar_metrics] +
        ["Performance_Score"]
    ]
)
# ==========================================
# STEP 11: TIME-RESTRICTED RADAR CHART
# ==========================================

now = datetime.now(ZoneInfo("Asia/Kolkata"))

if 13 <= now.hour < 14:

    st.subheader("Free vs Paid Apps Radar Chart")

    if not radar_plot_data.empty:

        fig_radar = go.Figure()

        for app_type in ["Free", "Paid"]:

            app_data = radar_plot_data[
                radar_plot_data["Type"] == app_type
            ]

            if not app_data.empty:

                values = [
                    app_data.iloc[0][metric + "_Normalized"]
                    for metric in radar_metrics
                ]

                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=values + [values[0]],
                        theta=radar_metrics + [radar_metrics[0]],
                        fill="toself",
                        name=app_type
                    )
                )

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            title=f"Free vs Paid: {selected_radar_category}",
            showlegend=True
        )

        st.plotly_chart(
            fig_radar,
            use_container_width=True
        )

        best_app = radar_plot_data.loc[
            radar_plot_data["Performance_Score"].idxmax()
        ]

        st.success(
            f"Better Performing App Type: {best_app['Type']} "
            f"(Score: {best_app['Performance_Score']:.2f})"
        )

    else:
        st.warning("No data available for this selection.")

else:
    st.warning(
        "The Free vs Paid Radar Chart is available only "
        "between 1:00 PM and 2:00 PM IST."
    )

# ==========================================
# STEP 1: MONTHLY APP UPDATE HEATMAP
# ==========================================

now = datetime.now(ZoneInfo("Asia/Kolkata"))

if 18 <= now.hour < 21:

    st.divider()
    st.subheader("Interactive Monthly App Update Heatmap")

    calendar_df = df.copy()
    # Load Google Play Store user reviews
    reviews_df = pd.read_csv("googleplaystore_user_reviews.csv")

    # Clean sentiment subjectivity
    reviews_df["Sentiment_Subjectivity"] = pd.to_numeric(
        reviews_df["Sentiment_Subjectivity"],
        errors="coerce"
    )

    reviews_df["App"] = reviews_df["App"].astype(str).str.strip()
    calendar_df["App"] = calendar_df["App"].astype(str).str.strip()

    # Calculate average subjectivity for each app
    app_subjectivity = (
        reviews_df.dropna(subset=["Sentiment_Subjectivity"])
        .groupby("App")["Sentiment_Subjectivity"]
        .mean()
        .reset_index(name="Average_Subjectivity")
    )

    # Merge subjectivity into app data
    calendar_df = calendar_df.merge(
        app_subjectivity,
        on="App",
        how="left"
    )

    # Clean required columns
    calendar_df["Rating"] = pd.to_numeric(
        calendar_df["Rating"], errors="coerce"
    )

    calendar_df["Reviews"] = pd.to_numeric(
        calendar_df["Reviews"], errors="coerce"
    )

    calendar_df["Installs"] = pd.to_numeric(
        calendar_df["Installs"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("+", "", regex=False),
        errors="coerce"
    )

    # Convert app size into MB
    def convert_size(size):
        try:
            if "M" in str(size):
                return float(str(size).replace("M", ""))
            elif "k" in str(size):
                return float(str(size).replace("k", "")) / 1024
            return None
        except:
            return None

    calendar_df["Size_MB"] = calendar_df["Size"].apply(convert_size)

    # Convert Last Updated into date
    calendar_df["Last Updated"] = pd.to_datetime(
        calendar_df["Last Updated"], errors="coerce"
    )

    # Apply available filters
    calendar_df = calendar_df[
        (calendar_df["Rating"] >= 4.0) &
        (calendar_df["Installs"] > 10000) &
        (calendar_df["Reviews"] > 500) &
        (calendar_df["Size_MB"].between(15, 80)) &
        (calendar_df["Average_Subjectivity"] > 0.5) &
        (calendar_df["Category"].str.startswith(("E", "C", "B"), na=False)) &
        (~calendar_df["App"].str.upper().str.startswith(("X", "Y", "Z"), na=False)) &
        (~calendar_df["App"].str.upper().str.contains("S", na=False))
    ].copy()

    # Remove rows without update dates
    calendar_df = calendar_df.dropna(subset=["Last Updated"])

    # Create month column
    calendar_df["Month"] = (
        calendar_df["Last Updated"].dt.to_period("M").astype(str)
    )

    st.write("Eligible apps:", len(calendar_df))

    if not calendar_df.empty:

        # Find top 5 eligible categories
        top5_calendar_categories = (
            calendar_df.groupby("Category")["Installs"]
            .sum()
            .nlargest(5)
            .index.tolist()
        )

        st.write("Top 5 Categories:", top5_calendar_categories)

        # Category selector
        selected_calendar_category = st.selectbox(
            "Select App Category",
            top5_calendar_categories,
            key="calendar_category_dropdown"
        )

        selected_calendar_df = calendar_df[
            calendar_df["Category"] == selected_calendar_category
        ].copy()

        st.write("Apps in selected category:", len(selected_calendar_df))

        # Monthly app update activity
        monthly_data = (
            selected_calendar_df.groupby("Month")
            .agg(
                Installs=("Installs", "sum"),
                Reviews=("Reviews", "sum")
            )
            .reset_index()
            .sort_values("Month")
        )

        # Month-over-month growth
        monthly_data["Growth"] = (
            monthly_data["Installs"].pct_change() * 100
        )

        # Three-month moving average
        monthly_data["Rolling Average"] = (
            monthly_data["Installs"]
            .rolling(window=3, min_periods=1)
            .mean()
        )

        monthly_data["High Growth"] = (
            monthly_data["Growth"] > 20
        )

        monthly_data["Status"] = "Actual"

        st.write("Monthly data:", monthly_data)

        st.write(
            "Months with growth above 20%:",
            monthly_data[monthly_data["High Growth"]]["Month"].tolist()
        )

       # Generate rolling three-month moving-average forecast
monthly_data = monthly_data.sort_values("Month").reset_index(drop=True)

history = monthly_data["Installs"].dropna().astype(float).tolist()

forecast_values = []
        # Prepare historical installs for forecasting
        history = (
            monthly_data["Installs"]
            .dropna()
            .astype(float)
            .tolist()
        )

        forecast_values = []
for _ in range(3):
    recent_values = history[-3:]
    next_forecast = sum(recent_values) / len(recent_values)

    forecast_values.append(next_forecast)
    history.append(next_forecast)

        last_month = pd.Period(
            monthly_data["Month"].max(), freq="M"
        )

        forecast_months = pd.period_range(
            start=last_month + 1,
            periods=3,
            freq="M"
        )

        forecast_df = pd.DataFrame({
            "Month": forecast_months.astype(str),
            "Installs": forecast_values,
            "Reviews": [None] * 3,
            "Growth": [None] * 3,
            "Rolling Average": forecast_values,
            "High Growth": [False] * 3,
            "Status": ["Forecast"] * 3
        })

        combined_data = pd.concat(
            [monthly_data, forecast_df],
            ignore_index=True
        )

        st.write("Actual and forecast data:", combined_data)

        # Separate actual and forecast values
        actual_data = combined_data[
            combined_data["Status"] == "Actual"
        ]

        forecast_data = combined_data[
            combined_data["Status"] == "Forecast"
        ]

        # Create heatmap
        fig_calendar = go.Figure()

        # Actual values
        fig_calendar.add_trace(go.Heatmap(
            x=actual_data["Month"],
            y=["Actual"],
            z=[actual_data["Installs"].tolist()],
            customdata=actual_data[
                ["Growth", "Rolling Average", "Reviews", "Status"]
            ].to_numpy().reshape(1, -1, 4),
            hovertemplate=(
                "<b>Month:</b> %{x}<br>"
                "<b>Installs:</b> %{z:,.0f}<br>"
                "<b>Growth:</b> %{customdata[0]:.2f}%<br>"
                "<b>Rolling Average:</b> %{customdata[1]:,.0f}<br>"
                "<b>Reviews:</b> %{customdata[2]}<br>"
                "<b>Status:</b> %{customdata[3]}<extra></extra>"
            ),
            colorscale="Blues",
            name="Actual",
            showscale=True,
            colorbar=dict(title="Installs")
        ))
        # Highlight months with growth above 20%
        high_growth_data = actual_data[
            actual_data["Growth"] > 20
        ]

        fig_calendar.add_trace(go.Scatter(
            x=high_growth_data["Month"],
            y=["Actual"] * len(high_growth_data),
            mode="markers",
            marker=dict(
                symbol="square",
                size=18,
                color="red",
                line=dict(color="black", width=1)
            ),
            name="Growth Above 20%",
            hovertemplate=(
                "<b>High Growth Month</b><br>"
                "Month: %{x}<br>"
                "Growth exceeded 20%<extra></extra>"
            )
        ))
        # Forecast values
        fig_calendar.add_trace(go.Heatmap(
            x=forecast_data["Month"],
            y=["Forecast"],
            z=[forecast_data["Installs"].tolist()],
            customdata=forecast_data[
                ["Growth", "Rolling Average", "Reviews", "Status"]
            ].to_numpy().reshape(1, -1, 4),
            hovertemplate=(
                "<b>Month:</b> %{x}<br>"
                "<b>Installs:</b> %{z:,.0f}<br>"
                "<b>Growth:</b> %{customdata[0]}<br>"
                "<b>Rolling Average:</b> %{customdata[1]:,.0f}<br>"
                "<b>Reviews:</b> %{customdata[2]}<br>"
                "<b>Status:</b> %{customdata[3]}<extra></extra>"
            ),
            colorscale="Oranges",
            name="Forecast",
            showscale=False
        ))

        # Category translations
        category_translations = {
            "BEAUTY": "सुंदरता",
            "BUSINESS": "வணிகம்",
            "DATING": "Partnersuche"
        }

        translated_category = category_translations.get(
            selected_calendar_category,
            selected_calendar_category
        )

        fig_calendar.update_layout(
            title=f"Monthly App Update Activity - {translated_category}",
            xaxis_title="Month",
            yaxis_title="Data Type",
            height=350
        )

        # Highlight months with growth above 20%
        high_growth_data = actual_data[
            actual_data["High Growth"] == True
        ]

        fig_calendar.add_trace(go.Scatter(
            x=high_growth_data["Month"],
            y=["Actual"] * len(high_growth_data),
            mode="markers",
            marker=dict(
                color="orange",
                size=14,
                symbol="star"
            ),
            name="Growth Above 20%",
            hovertemplate="High Growth: %{x}<extra></extra>"
        ))

        st.plotly_chart(
            fig_calendar,
            use_container_width=True,
            key="monthly_calendar_heatmap"
        )

    else:
        st.warning("No eligible apps found for the selected filters.")

else:
    st.warning(
        "The Monthly App Update Heatmap is available only "
        "between 6:00 PM and 9:00 PM IST."
    )

