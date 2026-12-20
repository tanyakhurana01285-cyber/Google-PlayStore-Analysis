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
import re
import numpy as np
from plotly.subplots import make_subplots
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

# Assign equal weights to all six normalized metrics
metric_weights = {
    metric: 1 / len(cluster_metrics)
    for metric in cluster_metrics
}

# Calculate weighted composite performance score
category_metrics["Composite_Score"] = sum(
    normalized_cluster_metrics[metric] * weight
    for metric, weight in metric_weights.items()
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
# Use the same six-metric composite score for dashboard ranking
ranking = (
    category_metrics[["Composite_Score", "Rank"]]
    .sort_values("Rank")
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
# Sunburst Chart display timing
now = datetime.now(ZoneInfo("Asia/Kolkata"))

if 18 <= now.hour < 20:
    st.header("Interactive Hierarchical Sunburst Chart")
    
    # Load the prepared country-level dataset
    sunburst_df = pd.read_csv("sunburst_country_data.csv")
    
    # ------------------------------------------
    # STEP 1: CLEAN AND PREPARE DATA
    # ------------------------------------------
    required_columns = [
        "Country",
        "Category",
        "Category Display",
        "App Type",
        "App Name",
        "Rating",
        "Rating Band",
        "Installs",
        "Reviews",
        "Size (MB)"
    ]
    
    missing_columns = [
        col for col in required_columns
        if col not in sunburst_df.columns
    ]
    
    if missing_columns:
        st.error(f"Missing columns in sunburst dataset: {missing_columns}")
    
    else:
        # Convert numeric columns
        for col in ["Rating", "Installs", "Reviews", "Size (MB)"]:
            sunburst_df[col] = pd.to_numeric(
                sunburst_df[col],
                errors="coerce"
            )
    
        # Remove incomplete records
        sunburst_df = sunburst_df.dropna(
            subset=required_columns
        ).copy()
    
        # Keep only eligible records
        sunburst_df = sunburst_df[
            (sunburst_df["Rating"] >= 4.0) &
            (sunburst_df["Installs"] > 10000) &
            (sunburst_df["Reviews"] > 1000) &
            (sunburst_df["Size (MB)"].between(15, 80)) &
            (~sunburst_df["App Name"].str.contains(
                r"\d",
                regex=True,
                na=False
            )) &
            (~sunburst_df["Category"].str.startswith(
                ("A", "C", "G", "S"),
                na=False
            ))
        ].copy()
    
        # Make text columns consistent
        for col in [
            "Country",
            "Category",
            "Category Display",
            "App Type",
            "Rating Band"
        ]:
            sunburst_df[col] = (
                sunburst_df[col].astype(str).str.strip()
            )
    
        # ------------------------------------------
        # STEP 2: CATEGORY TRANSLATIONS
        # ------------------------------------------
    
        category_translation = {
            "BUSINESS": "வணிகம்",
            "TRAVEL_AND_LOCAL": "Voyages et infos locales",
            "PRODUCTIVITY": "Productividad"
        }
    
        def get_category_label(category, display_name):
            translated = category_translation.get(
                str(category).upper()
            )
    
            if translated:
                return translated
    
            if pd.notna(display_name) and str(display_name).strip():
                return str(display_name)
    
            return str(category)
    
        # ------------------------------------------
        # STEP 3: SELECT TOP FIVE CATEGORIES
        # ------------------------------------------
    
        category_totals = (
            sunburst_df.groupby("Category")["Installs"]
            .sum()
            .sort_values(ascending=False)
        )
    
        top_five_categories = category_totals.head(5).index.tolist()
    
        sunburst_df = sunburst_df[
            sunburst_df["Category"].isin(top_five_categories)
        ].copy()
    
        # ------------------------------------------
        # STEP 4: INTERACTIVE FILTERS
        # ------------------------------------------
    
        st.subheader("Filter Sunburst Chart")
    
        filter_col1, filter_col2 = st.columns(2)
    
        with filter_col1:
            country_options = ["All Countries"] + sorted(
                sunburst_df["Country"].unique().tolist()
            )
    
            selected_country = st.selectbox(
                "Select Country",
                country_options,
                key="sunburst_country_filter"
            )
    
        with filter_col2:
            category_options = ["All Categories"] + top_five_categories
    
            selected_category = st.selectbox(
                "Select Category",
                category_options,
                format_func=lambda x: (
                    "All Categories"
                    if x == "All Categories"
                    else get_category_label(
                        x,
                        sunburst_df.loc[
                            sunburst_df["Category"] == x,
                            "Category Display"
                        ].iloc[0]
                    )
                ),
                key="sunburst_category_filter"
            )
    
        filtered_sunburst_df = sunburst_df.copy()
    
        if selected_country != "All Countries":
            filtered_sunburst_df = filtered_sunburst_df[
                filtered_sunburst_df["Country"] == selected_country
            ]
    
        if selected_category != "All Categories":
            filtered_sunburst_df = filtered_sunburst_df[
                filtered_sunburst_df["Category"] == selected_category
            ]
    
        # ------------------------------------------
        # STEP 5: CALCULATE WEIGHTED RATINGS
        # ------------------------------------------
    
        def calculate_weighted_rating(group):
            total_reviews = group["Reviews"].sum()
    
            if total_reviews > 0:
                return (
                    (group["Rating"] * group["Reviews"]).sum()
                    / total_reviews
                )
    
            return group["Rating"].mean()
    
        # ------------------------------------------
        # STEP 6: BUILD HIERARCHICAL SUNBURST NODES
        # ------------------------------------------
    
        if filtered_sunburst_df.empty:
            st.warning("No records available for the selected filters.")
    
        else:
            nodes = []
    
            def add_sunburst_node(
                node_id,
                label,
                parent_id,
                group,
                parent_installs
            ):
                installs = float(group["Installs"].sum())
                reviews = float(group["Reviews"].sum())
    
                weighted_rating = calculate_weighted_rating(group)
    
                contribution = (
                    (installs / parent_installs) * 100
                    if parent_installs > 0
                    else 0
                )
    
                nodes.append({
                    "id": node_id,
                    "label": label,
                    "parent": parent_id,
                    "installs": installs,
                    "rating": weighted_rating,
                    "reviews": reviews,
                    "contribution": contribution
                })
    
            # Root node
            total_installs = float(
                filtered_sunburst_df["Installs"].sum()
            )
    
            add_sunburst_node(
                "root",
                "All Countries",
                "",
                filtered_sunburst_df,
                total_installs
            )
    
            # Country level
            for country, country_group in filtered_sunburst_df.groupby(
                "Country"
            ):
                country_id = f"country|{country}"
    
                country_installs = country_group["Installs"].sum()
    
                add_sunburst_node(
                    country_id,
                    country,
                    "root",
                    country_group,
                    total_installs
                )
    
                # Category level
                for category, category_group in country_group.groupby(
                    "Category"
                ):
                    category_id = (
                        f"{country_id}|category|{category}"
                    )
    
                    category_display = category_group[
                        "Category Display"
                    ].iloc[0]
    
                    category_label = get_category_label(
                        category,
                        category_display
                    )
    
                    category_installs = category_group[
                        "Installs"
                    ].sum()
    
                    add_sunburst_node(
                        category_id,
                        category_label,
                        country_id,
                        category_group,
                        country_installs
                    )
    
                    # App Type level
                    for app_type, type_group in category_group.groupby(
                        "App Type"
                    ):
                        type_id = (
                            f"{category_id}|type|{app_type}"
                        )
    
                        type_installs = type_group[
                            "Installs"
                        ].sum()
    
                        add_sunburst_node(
                            type_id,
                            app_type,
                            category_id,
                            type_group,
                            category_installs
                        )
    
                        # Rating Band level
                        for rating_band, band_group in type_group.groupby(
                            "Rating Band"
                        ):
                            band_id = (
                                f"{type_id}|band|{rating_band}"
                            )
    
                            add_sunburst_node(
                                band_id,
                                str(rating_band),
                                type_id,
                                band_group,
                                type_installs
                            )
    
            # ------------------------------------------
            # STEP 7: CREATE SUNBURST DATAFRAME
            # ------------------------------------------
    
            chart_df = pd.DataFrame(nodes)
    
            # Add star marker for nodes with over 1 million installs
            chart_df["text"] = chart_df["installs"].apply(
                lambda x: "★" if x > 1000000 else ""
            )
    
            # ------------------------------------------
            # STEP 8: DISPLAY SUMMARY
            # ------------------------------------------
    
            summary_col1, summary_col2, summary_col3 = st.columns(3)
    
            summary_col1.metric(
                "Country-App Records",
                f"{len(filtered_sunburst_df):,}"
            )
    
            summary_col2.metric(
                "Total Installs",
                f"{filtered_sunburst_df['Installs'].sum():,.0f}"
            )
    
            summary_col3.metric(
                "Countries",
                filtered_sunburst_df["Country"].nunique()
            )
    
            st.caption(
                "Install values are country-level minimum-install estimates "
                "from the prepared dataset."
            )
    
            # ------------------------------------------
            # STEP 9: TIME-BASED VISUALIZATION
            # ------------------------------------------
    
               
            st.subheader(
                "Country → Category → App Type → Rating Band"
            )
            
            # ------------------------------------------
            # STEP 10: INTERACTIVE SUNBURST CHART
            # ------------------------------------------
            
            fig = go.Figure(
                go.Sunburst(
                    ids=chart_df["id"],
                    labels=chart_df["label"],
                    parents=chart_df["parent"],
                    values=chart_df["installs"],
                    branchvalues="total",
                    sort=False,
                    maxdepth=-1,
                    text=chart_df["text"],
                    textinfo="label+text",
                    insidetextorientation="radial",
            
                    marker=dict(
                        colors=chart_df["rating"],
                        colorscale="RdYlGn",
                        cmin=4,
                        cmax=5,
                        colorbar=dict(
                            title="Weighted Rating"
                        ),
                        line=dict(
                            color="white",
                            width=1
                        )
                    ),
            
                    customdata=chart_df[
                        ["rating", "reviews", "contribution"]
                    ].values,
            
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Installs: %{value:,.0f}<br>"
                        "Weighted Rating: %{customdata[0]:.2f}<br>"
                        "Total Reviews: %{customdata[1]:,.0f}<br>"
                        "Parent Contribution: %{customdata[2]:.2f}%"
                        "<extra></extra>"
                    )
                )
            )
            
            fig.update_layout(
                title=(
                    "Google Play Store: Country-Based "
                    "Hierarchical App Analysis"
                ),
                height=750,
                margin=dict(
                    t=70,
                    l=10,
                    r=10,
                    b=10
                )
            )
            
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            
            st.info(
                "Click any segment to drill down into its child level. "
                "Use the center of the chart to move back to the parent level. "
                "★ indicates more than 1 million installs."
            )
else:
    st.warning(
      "The Sunburst Chart is available only "
      "between 6:00 PM and 8:00 PM IST."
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
radar_df["Reviews"] = (
    radar_df["Reviews"]
    .astype(str)
    .str.replace(",", "", regex=False)
)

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
def radar_android_version(version):
    if pd.isna(version):
        return None

    version = str(version).strip()

    match = re.search(r"(\d+(?:\.\d+)*)", version)

    if not match:
        return None

    parts = [int(x) for x in match.group(1).split(".")]

    major = parts[0] if len(parts) > 0 else 0
    minor = parts[1] if len(parts) > 1 else 0
    patch = parts[2] if len(parts) > 2 else 0

    return major * 1000000 + minor * 1000 + patch


radar_df["Android_Version"] = radar_df["Android Ver"].apply(
    radar_android_version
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
    (radar_df["Android_Version"] > 4000000) &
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

normalized_columns = [
    metric + "_Normalized"
    for metric in radar_metrics
]

if selected_radar_category == "Overall Comparison":

    radar_plot_data = (
        radar_summary
        .groupby("Type")[normalized_columns]
        .mean()
        .reset_index()
    )

else:

    radar_plot_data = radar_summary[
        radar_summary["Category"] == selected_radar_category
    ].copy()

# Calculate composite performance score
radar_plot_data["Performance_Score"] = (
    radar_plot_data[normalized_columns].mean(axis=1)
)

st.subheader("Prepared Radar Chart Data")

st.dataframe(
    radar_plot_data[
        ["Type"] +
        normalized_columns +
        ["Performance_Score"]
    ].round(2)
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
        category_translations = {
            "BEAUTY": "सुंदरता",
            "BUSINESS": "வணிகம்",
            "DATING": "Partnersuche"
        }

        selected_calendar_category = st.selectbox(
            "Select App Category",
            top5_calendar_categories,
            format_func=lambda x: category_translations.get(x, x),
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


# ==========================================================
# TASK 5: INTERACTIVE HEXBIN DENSITY CHART
# ==========================================================

# Display chart only between 5 PM and 7 PM IST
hexbin_now = datetime.now(ZoneInfo("Asia/Kolkata"))

if 17 <= hexbin_now.hour < 19:

    st.divider()
    st.subheader("Interactive App Size vs Rating Hexbin Density Chart")

    # ------------------------------------------------------
    # STEP 1: PREPARE INDEPENDENT DATA
    # ------------------------------------------------------

    hexbin_df = df.copy()

    # Load user reviews and calculate average subjectivity
    hex_reviews_df = pd.read_csv("googleplaystore_user_reviews.csv")

    hex_reviews_df["App"] = (
        hex_reviews_df["App"].astype(str).str.strip()
    )

    hex_reviews_df["Sentiment_Subjectivity"] = pd.to_numeric(
        hex_reviews_df["Sentiment_Subjectivity"],
        errors="coerce"
    )

    hex_subjectivity = (
        hex_reviews_df.dropna(subset=["Sentiment_Subjectivity"])
        .groupby("App")["Sentiment_Subjectivity"]
        .mean()
        .reset_index(name="Average_Subjectivity")
    )

    hexbin_df["App"] = hexbin_df["App"].astype(str).str.strip()

    hexbin_df = hexbin_df.merge(
        hex_subjectivity,
        on="App",
        how="left"
    )

    # ------------------------------------------------------
    # STEP 2: CLEAN NUMERIC COLUMNS
    # ------------------------------------------------------

    def hex_size_to_mb(size):
        try:
            size = str(size).strip()

            if size.endswith("M"):
                return float(size[:-1])

            elif size.endswith("k"):
                return float(size[:-1]) / 1024

            return None

        except (ValueError, TypeError):
            return None

    def hex_clean_number(value):
        try:
            value = str(value).strip().replace(",", "")

            if value.endswith("+"):
                value = value[:-1]

            if value.endswith("M"):
                return float(value[:-1]) * 1000000

            if value.endswith("k") or value.endswith("K"):
                return float(value[:-1]) * 1000

            return float(value)

        except (ValueError, TypeError):
            return None

    hexbin_df["Size_MB"] = hexbin_df["Size"].apply(
        hex_size_to_mb
    )

    hexbin_df["Rating"] = pd.to_numeric(
        hexbin_df["Rating"],
        errors="coerce"
    )

    hexbin_df["Installs"] = hexbin_df["Installs"].apply(
        hex_clean_number
    )

    hexbin_df["Reviews"] = hexbin_df["Reviews"].apply(
        hex_clean_number
    )

    # ------------------------------------------------------
    # STEP 3: APPLY CATEGORY AND ELIGIBILITY FILTERS
    # ------------------------------------------------------

    eligible_hex_categories = [
        "Game",
        "Beauty",
        "Business",
        "Comics",
        "Communication",
        "Dating",
        "Entertainment",
        "Social",
        "Events"
    ]

    hexbin_df = hexbin_df[
        (hexbin_df["Category"].isin(eligible_hex_categories)) &
        (hexbin_df["Rating"] > 3.5) &
        (hexbin_df["Installs"] > 50000) &
        (hexbin_df["Reviews"] > 500) &
        (hexbin_df["Size_MB"].between(10, 100)) &
        (hexbin_df["Average_Subjectivity"] > 0.5) &
        (~hexbin_df["App"].str.contains("S", case=False, na=False))
    ].copy()

    # ------------------------------------------------------
    # STEP 4: CATEGORY TRANSLATIONS
    # ------------------------------------------------------

    hex_category_translations = {
        "BEAUTY": "सुंदरता",
        "BUSINESS": "வணிகம்",
        "DATING": "Partnersuche"
    }

    hexbin_df["Category Display"] = (
        hexbin_df["Category"].map(
            lambda x: hex_category_translations.get(x.upper(), x)
        )
    )

    # ------------------------------------------------------
    # STEP 5: CHECK ELIGIBLE DATA
    # ------------------------------------------------------

    if not hexbin_df.empty:

        # --------------------------------------------------
        # STEP 6: CATEGORY-LEVEL IQR OUTLIER DETECTION
        # --------------------------------------------------

        hex_outlier_list = []

        for category in hexbin_df["Category"].unique():

            category_data = hexbin_df[
                hexbin_df["Category"] == category
            ].copy()

            size_q1 = category_data["Size_MB"].quantile(0.25)
            size_q3 = category_data["Size_MB"].quantile(0.75)
            size_iqr = size_q3 - size_q1

            rating_q1 = category_data["Rating"].quantile(0.25)
            rating_q3 = category_data["Rating"].quantile(0.75)
            rating_iqr = rating_q3 - rating_q1

            size_lower = size_q1 - 1.5 * size_iqr
            size_upper = size_q3 + 1.5 * size_iqr

            rating_lower = rating_q1 - 1.5 * rating_iqr
            rating_upper = rating_q3 + 1.5 * rating_iqr

            category_outliers = category_data[
                (
                    (category_data["Size_MB"] < size_lower) |
                    (category_data["Size_MB"] > size_upper) |
                    (category_data["Rating"] < rating_lower) |
                    (category_data["Rating"] > rating_upper)
                )
            ].copy()

            hex_outlier_list.append(category_outliers)

        if hex_outlier_list:
            hex_outliers = pd.concat(
                hex_outlier_list,
                ignore_index=True
            )
        else:
            hex_outliers = pd.DataFrame()

        # --------------------------------------------------
        # STEP 7: CREATE HEXAGONAL DENSITY BINS
        # --------------------------------------------------

        x_min = hexbin_df["Size_MB"].min()
        x_max = hexbin_df["Size_MB"].max()

        y_min = hexbin_df["Rating"].min()
        y_max = hexbin_df["Rating"].max()

        x_range = max(x_max - x_min, 0.001)
        y_range = max(y_max - y_min, 0.001)

        # Normalize both axes for consistent hexagonal bins
        hexbin_df["_x_norm"] = (
            (hexbin_df["Size_MB"] - x_min) / x_range
        )

        hexbin_df["_y_norm"] = (
            (hexbin_df["Rating"] - y_min) / y_range
        )

        hex_radius = 0.045
        hex_vertical_spacing = np.sqrt(3) * hex_radius

        hexbin_df["_hex_col"] = (
            hexbin_df["_x_norm"] / (1.5 * hex_radius)
        ).round().astype(int)

        hexbin_df["_hex_row"] = (
            (
                hexbin_df["_y_norm"] -
                (hexbin_df["_hex_col"] % 2) *
                hex_vertical_spacing / 2
            ) / hex_vertical_spacing
        ).round().astype(int)

        # Calculate hexagon centers and average installs
        hex_summary = (
            hexbin_df.groupby(
                ["_hex_col", "_hex_row"]
            )
            .agg(
                Average_Installs=("Installs", "mean"),
                App_Count=("App", "count")
            )
            .reset_index()
        )

        hex_summary["Center_X"] = (
            hex_summary["_hex_col"] *
            1.5 * hex_radius
        )

        hex_summary["Center_Y"] = (
            hex_summary["_hex_row"] +
            (hex_summary["_hex_col"] % 2) * 0.5
        ) * hex_vertical_spacing

        hex_summary["Size_MB"] = (
            x_min + hex_summary["Center_X"] * x_range
        )

        hex_summary["Rating"] = (
            y_min + hex_summary["Center_Y"] * y_range
        )

        # --------------------------------------------------
        # STEP 8: CREATE INTERACTIVE CHART WITH MARGINALS
        # --------------------------------------------------

        fig_hexbin = make_subplots(
            rows=2,
            cols=2,
            shared_xaxes="columns",
            shared_yaxes="rows",
            row_heights=[0.20, 0.80],
            column_widths=[0.82, 0.18],
            vertical_spacing=0.04,
            horizontal_spacing=0.04,
            specs=[
                [{"type": "xy"}, {"type": "xy"}],
                [{"type": "xy"}, {"type": "xy"}]
            ]
        )

        # Main hexbin density layer
        fig_hexbin.add_trace(
            go.Scatter(
                x=hex_summary["Size_MB"],
                y=hex_summary["Rating"],
                mode="markers",
                marker=dict(
                    symbol="hexagon",
                    size=22,
                    color=hex_summary["Average_Installs"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(
                        title="Average<br>Installs",
                        x=1.02
                    ),
                    line=dict(
                        color="white",
                        width=0.5
                    )
                ),
                customdata=hex_summary[
                    ["Average_Installs", "App_Count"]
                ],
                name="Hexbin Density",
                hovertemplate=(
                    "App Size: %{x:.2f} MB<br>"
                    "Rating: %{y:.2f}<br>"
                    "Average Installs: %{customdata[0]:,.0f}<br>"
                    "Apps in Region: %{customdata[1]}<extra></extra>"
                )
            ),
            row=2,
            col=1
        )

        # --------------------------------------------------
        # STEP 9: HIGHLIGHT GAME APPS IN PINK
        # --------------------------------------------------

        game_hex_df = hexbin_df[
            hexbin_df["Category"] == "Game"
        ]

        if not game_hex_df.empty:

            fig_hexbin.add_trace(
                go.Scatter(
                    x=game_hex_df["Size_MB"],
                    y=game_hex_df["Rating"],
                    mode="markers",
                    marker=dict(
                        color="pink",
                        size=7,
                        opacity=0.75,
                        symbol="circle",
                        line=dict(
                            color="deeppink",
                            width=0.7
                        )
                    ),
                    text=game_hex_df["App"],
                    name="Game Apps",
                    hovertemplate=(
                        "Game App: %{text}<br>"
                        "Size: %{x:.2f} MB<br>"
                        "Rating: %{y:.2f}<extra></extra>"
                    )
                ),
                row=2,
                col=1
            )

        # --------------------------------------------------
        # STEP 10: OVERLAY LABELLED IQR OUTLIERS
        # --------------------------------------------------

        if not hex_outliers.empty:

            fig_hexbin.add_trace(
                go.Scatter(
                    x=hex_outliers["Size_MB"],
                    y=hex_outliers["Rating"],
                    mode="markers+text",
                    marker=dict(
                        color="red",
                        size=11,
                        symbol="diamond",
                        line=dict(
                            color="white",
                            width=1
                        )
                    ),
                    text=hex_outliers["App"],
                    textposition="top center",
                    customdata=hex_outliers[
                        ["Category Display"]
                    ],
                    name="IQR Outliers",
                    hovertemplate=(
                        "App: %{text}<br>"
                        "Category: %{customdata[0]}<br>"
                        "Size: %{x:.2f} MB<br>"
                        "Rating: %{y:.2f}<extra></extra>"
                    )
                ),
                row=2,
                col=1
            )

        # --------------------------------------------------
        # STEP 11: MARGINAL DISTRIBUTION - APP SIZE
        # --------------------------------------------------

        fig_hexbin.add_trace(
            go.Histogram(
                x=hexbin_df["Size_MB"],
                marker=dict(
                    color="lightblue"
                ),
                name="App Size Distribution",
                showlegend=False,
                hovertemplate=(
                    "App Size: %{x:.2f} MB<br>"
                    "Count: %{y}<extra></extra>"
                )
            ),
            row=1,
            col=1
        )

        # --------------------------------------------------
        # STEP 12: MARGINAL DISTRIBUTION - RATING
        # --------------------------------------------------

        fig_hexbin.add_trace(
            go.Histogram(
                y=hexbin_df["Rating"],
                marker=dict(
                    color="lightgreen"
                ),
                name="Rating Distribution",
                showlegend=False,
                hovertemplate=(
                    "Rating: %{y:.2f}<br>"
                    "Count: %{x}<extra></extra>"
                )
            ),
            row=2,
            col=2
        )

        # --------------------------------------------------
        # STEP 13: FINAL CHART FORMATTING
        # --------------------------------------------------

        fig_hexbin.update_layout(
            title=(
                "App Size vs Rating - Hexbin Density Analysis"
            ),
            height=750,
            template="plotly_white",
            hovermode="closest",
            bargap=0.05,
            showlegend=True
        )

        fig_hexbin.update_xaxes(
            title_text="App Size (MB)",
            row=2,
            col=1
        )

        fig_hexbin.update_yaxes(
            title_text="App Rating",
            row=2,
            col=1
        )

        fig_hexbin.update_xaxes(
            showticklabels=False,
            row=1,
            col=1
        )

        fig_hexbin.update_yaxes(
            showticklabels=False,
            row=2,
            col=2
        )

        fig_hexbin.update_xaxes(
            showgrid=False,
            row=1,
            col=1
        )

        fig_hexbin.update_yaxes(
            showgrid=False,
            row=2,
            col=2
        )

        # --------------------------------------------------
        # STEP 14: DISPLAY CHART AND OUTLIER SUMMARY
        # --------------------------------------------------

        st.plotly_chart(
            fig_hexbin,
            use_container_width=True,
            key="interactive_hexbin_density_chart"
        )

        st.write(
            "Eligible apps:",
            len(hexbin_df)
        )

        st.write(
            "Category-level IQR outliers:",
            len(hex_outliers)
        )

    else:
        st.warning(
            "No eligible apps found for the selected Task 5 filters."
        )

else:
    st.warning(
        "The Interactive Hexbin Density Chart is available "
        "only between 5:00 PM and 7:00 PM IST."
    )

