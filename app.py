import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

st.set_page_config(page_title="Real Estate Valuation Analytics Dashboard", layout="wide")

# ==============================================================================
# 1. HEADING & DATASET OVERVIEW
# ==============================================================================
st.title("🏢 Real Estate Valuation & Acquisition — Business Analytics Dashboard")
st.markdown("""
* **Dataset:** UCI Real Estate Valuation (`Real estate valuation data set.xlsx`) — 414 historical property transactions from Sindian District, New Taipei City across 6 numeric location/property features and unit area price.
* **What it is about:** Evaluates how property age, distance to the nearest MRT (metro) station, local convenience store density, and geographic coordinates drive housing prices per unit area.
* **Why we used it:** Compact, 100% numeric, and zero missing values; ideal for building an automated property screening model to identify high-value listings and guide real estate acquisition budgets.
""")
st.markdown("---")

# Load & Audit Data (Reads .xlsx first, falls back to .csv if needed)
try:
    df = pd.read_excel("Real estate valuation data set.xlsx")
except FileNotFoundError:
    df = pd.read_csv("Real estate valuation data set.csv")

df.columns = ["No", "Date", "House_Age", "MRT_Dist", "Conv_Stores", "Lat", "Lon", "Price"]
dup_count = int(df.drop(columns=["No"]).duplicated().sum())
missing_count = int(df.isna().sum().sum())

# Binary Business Target: High-Value Property (Price >= Median) vs Standard (< Median)
median_price = df["Price"].median()
df["high_value"] = (df["Price"] >= median_price).astype(int)

# ==============================================================================
# 2. FOUR TYPES OF ANALYTICS
# ==============================================================================

# ------------------------------------------------------------------------------
# SUB-HEADER 1: DESCRIPTIVE ANALYTICS
# ------------------------------------------------------------------------------
st.header("1. Descriptive Analytics: What Happened?")
st.markdown(f"""
* **What is calculated:** Data quality audit (missing values & duplicates), central tendency (Mean, Median), dispersion (SD, IQR, Coefficient of Variation `CV%`), and high-value tier split (`Price >= {median_price:.2f}`).
* **Key values found:** `414` property transactions (`{missing_count}` missing values, `{dup_count}` duplicates). Mean unit price is **`37.98`** vs. Median **`38.45`** (`CV = 35.83%`). Distance to MRT shows extreme relative spread (**CV = 116.44%**), spanning from `23.4m` to `6,488m`.
* **Business interpretation:** While property prices center tightly around ~38.45 units, transit accessibility varies dramatically across listings, creating distinct micro-markets within the same district.
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Listings", f"{len(df):,}")
c2.metric("Mean Price / Unit", f"{df['Price'].mean():.2f}")
c3.metric("Median Price / Unit", f"{median_price:.2f}")
c4.metric("Avg MRT Distance", f"{df['MRT_Dist'].mean():,.0f} m")

col_d1, col_d2 = st.columns([1.2, 1])
with col_d1:
    num_cols = ["House_Age", "MRT_Dist", "Conv_Stores", "Price"]
    desc = df[num_cols].describe().T[["mean", "50%", "std"]]
    desc["IQR"] = df[num_cols].quantile(0.75) - df[num_cols].quantile(0.25)
    desc["CV (%)"] = (desc["std"] / desc["mean"]) * 100
    st.dataframe(desc.round(2), use_container_width=True)

with col_d2:
    fig1, ax1 = plt.subplots(1, 2, figsize=(9, 3.8))
    sns.histplot(df["Price"], kde=True, ax=ax1[0], color="teal")
    ax1[0].set_title("Unit Area Price Distribution")
    sns.boxplot(x="high_value", y="MRT_Dist", data=df, ax=ax1[1], palette="Set2")
    ax1[1].set_title("MRT Distance: Standard (0) vs High-Value (1)")
    plt.tight_layout()
    st.pyplot(fig1)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 2: DIAGNOSTIC ANALYTICS
# ------------------------------------------------------------------------------
st.header("2. Diagnostic Analytics: Why Did It Happen?")
st.markdown("""
* **What is calculated:** Contingency table (`pd.crosstab`) of MRT proximity (`<500m` vs. `>=500m`) vs. high-value status, OLS explanatory regression (`Price ~ MRT_Dist + House_Age + Conv_Stores`), and K-Means clustering (`k=3`) to uncover neighborhood tiers.
* **Key values found:** Properties within `500m` of an MRT station achieve High-Value status **79.1%** of the time vs. just **19.7%** for distant listings. OLS ($R^2 = 0.541$, $p < 0.001$) shows every `1,000m` away from MRT drops price by **`-5.40`** units, every `10` years of age drops price by **`-2.53`** units, and each convenience store adds **`+1.30`** units.
* **Business interpretation:** Transit proximity and walkable retail amenities are the primary structural drivers of valuation—though observational regression captures market association rather than isolated causal effects.
""")

col_g1, col_g2 = st.columns(2)
with col_g1:
    df["MRT_Zone"] = np.where(df["MRT_Dist"] < 500, "Near MRT (<500m)", "Far MRT (>=500m)")
    st.markdown("**Contingency Table: MRT Proximity vs. High-Value Share**")
    st.dataframe(pd.crosstab(df["MRT_Zone"], df["high_value"], normalize="index").round(3), use_container_width=True)

    ols = smf.ols("Price ~ MRT_Dist + House_Age + Conv_Stores", data=df).fit()
    st.markdown(f"**OLS Regression Coefficients ($R^2 = {ols.rsquared:.3f}$)**")
    st.dataframe(ols.summary2().tables[1][["Coef.", "Std.Err.", "t", "P>|t|"]].round(4), use_container_width=True)

with col_g2:
    feats = ["House_Age", "MRT_Dist", "Conv_Stores"]
    df["cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(df[feats]))
    cluster_summary = df.groupby("cluster")[feats + ["Price", "high_value"]].mean().round(2)
    st.markdown("**K-Means Segmentation: 3 Property Location Profiles**")
    st.dataframe(cluster_summary, use_container_width=True)

    fig2, ax2 = plt.subplots(figsize=(6, 2.6))
    sns.scatterplot(x="MRT_Dist", y="Price", hue="cluster", palette="viridis", data=df, ax=ax2)
    ax2.set_title("Price vs. MRT Distance by K-Means Cluster")
    ax2.set_xlabel("Distance to MRT (m)")
    ax2.set_ylabel("Price per Unit Area")
    plt.tight_layout()
    st.pyplot(fig2)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 3: PREDICTIVE ANALYTICS
# ------------------------------------------------------------------------------
st.header("3. Predictive Analytics: What Might Happen?")
st.markdown("""
* **What is calculated:** Stratified 80/20 train-test split (`83` unseen test listings) with leak-free scaling (`fit` on train only), comparing **Logistic Regression** (probability estimation) against a **Decision Tree (`max_depth=3`)** to classify High-Value properties.
* **Key values found:** At the `0.50` cutoff, Logistic Regression achieves **80.7% Accuracy**, **75.5% Precision**, and **90.2% Recall** (`TP=37, FP=12, FN=4, TN=30`), outperforming the Decision Tree (`77.1%` Accuracy, `72.0%` Precision).
* **Business interpretation:** Acquisition analysts can accurately pre-screen incoming property listings for above-market valuation potential before commissioning physical appraisals.
""")

X = df[["Date", "House_Age", "MRT_Dist", "Conv_Stores", "Lat", "Lon"]]
y = df["high_value"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

log_model = LogisticRegression(random_state=42, max_iter=1000).fit(X_train_sc, y_train)
y_prob = log_model.predict_proba(X_test_sc)[:, 1]
y_pred_log = (y_prob >= 0.50).astype(int)

tree_model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

col_p1, col_p2, col_p3 = st.columns([1, 1, 1.2])
with col_p1:
    st.markdown("**Logistic Regression (Test Set)**")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_log):.1%}")
    st.write(f"Precision: **{precision_score(y_test, y_pred_log):.3f}** | Recall: **{recall_score(y_test, y_pred_log):.3f}**")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred_log), index=["Actual Std (0)", "Actual High (1)"], columns=["Pred Std (0)", "Pred High (1)"]))

with col_p2:
    st.markdown("**Decision Tree (`max_depth=3`)**")
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred_tree):.1%}")
    st.write(f"Precision: **{precision_score(y_test, y_pred_tree):.3f}** | Recall: **{recall_score(y_test, y_pred_tree):.3f}**")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred_tree), index=["Actual Std (0)", "Actual High (1)"], columns=["Pred Std (0)", "Pred High (1)"]))

with col_p3:
    fig3, ax3 = plt.subplots(figsize=(5, 3.2))
    sns.heatmap(confusion_matrix(y_test, y_pred_log), annot=True, fmt="d", cmap="Greens", cbar=False,
                xticklabels=["Pred Std", "Pred High"], yticklabels=["Actual Std", "Actual High"], ax=ax3)
    ax3.set_title("Logistic Regression Confusion Matrix")
    plt.tight_layout()
    st.pyplot(fig3)

st.markdown("---")

# ------------------------------------------------------------------------------
# SUB-HEADER 4: PRESCRIPTIVE / DECISION ANALYTICS
# ------------------------------------------------------------------------------
st.header("4. Prescriptive / Decision Analytics: What Should We Do?")
st.markdown("""
* **What is calculated:** Probability threshold calibration (`0.30`, `0.50`, `0.70`) evaluated against an acquisition **Error-Cost / Payoff Matrix** (`+$50k` net gain per True Positive high-value acquisition, `-$40k` capital tie-up loss per False Positive overpayment, `-$20k` opportunity cost per False Negative missed deal).
* **Key values found:** Cutoff `0.30` yields **`$1,230k`** (`17` FPs); cutoff `0.70` yields **`$900k`** (`13` FNs); cutoff **`0.50`** maximizes portfolio payoff at **`$1,290k`** (`75.5%` Precision, `90.2%` Recall).
* **Business interpretation:** Investment teams should filter acquisition shortlists at the **`0.50` probability cutoff** and prioritize properties within `500m` of MRT stations with `5+` nearby convenience stores (Cluster 1 profile).
""")

user_cutoff = st.slider("Interactive Threshold Calibration (Adjust Probability Cutoff):", 0.10, 0.90, 0.50, 0.05)
cutoffs = sorted(list(set([0.30, 0.50, 0.70, round(user_cutoff, 2)])))

rows = []
for c in cutoffs:
    preds = (y_prob >= c).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds)
    payoff = (tp * 50) - (fp * 40) - (fn * 20)
    rows.append({"Cutoff": c, "TP": tp, "FP": fp, "FN": fn, "Precision": round(prec, 3), "Recall": round(rec, 3), "Net Payoff ($k)": payoff})

payoff_df = pd.DataFrame(rows)

col_pr1, col_pr2 = st.columns([1.3, 1])
with col_pr1:
    st.dataframe(payoff_df, use_container_width=True)
with col_pr2:
    fig4, ax4 = plt.subplots(figsize=(5.5, 3))
    sns.barplot(x="Cutoff", y="Net Payoff ($k)", data=payoff_df, palette="coolwarm", ax=ax4)
    ax4.axhline(0, color="black", linewidth=0.8)
    ax4.set_title("Net Portfolio Payoff ($k) by Probability Cutoff")
    plt.tight_layout()
    st.pyplot(fig4)

st.markdown("---")

# ==============================================================================
# 3. CONCLUSION
# ==============================================================================
st.header("5. Conclusion: Who Is This Dashboard Useful For?")
st.markdown("""
* **Real Estate Investment & Acquisition Teams:** Automates deal screening by flagging high-potential properties using objective transit and neighborhood metrics while avoiding costly False Positive overpayments.
* **Property Developers & Urban Planners:** Quantifies the exact valuation premium of transit proximity (`<500m` MRT access) and retail convenience density to guide land-bidding and site-selection decisions.
* **Mortgage Underwriters & Appraisers:** Provides a fast, transparent benchmark model to cross-check manual property valuations and detect pricing anomalies across micro-markets.
""")