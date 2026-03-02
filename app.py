import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Product Return Loss Dashboard", layout="wide")

# ======================================================
# 1️⃣ LOAD DATA (Same as Notebook)
# ======================================================
@st.cache_data
def load_data():
    data = pd.read_csv("ecommerce_returns_synthetic_data.csv")

    data.columns = data.columns.str.strip()

    # Drop unnecessary columns (same as notebook)
    data.drop({"Order_ID", "Product_ID", "User_ID", 
               "User_Age", "User_Gender"}, 
               axis=1, inplace=True)

    # Convert dates
    data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="coerce")
    data["Return_Date"] = pd.to_datetime(data["Return_Date"], errors="coerce")

    data["Days_to_Return"] = (data["Return_Date"] - data["Order_Date"]).dt.days

    # Remove invalid values
    data = data[data["Days_to_Return"] >= 0]
    data = data[data["Days_to_Return"] <= 60]

    data["Days_to_Return"] = data["Days_to_Return"].fillna(
        data["Days_to_Return"].median()
    )

    # Total Order Value
    data["Total_Order_Value"] = data["Product_Price"] * data["Order_Quantity"]

    # Loss calculation (same logic)
    data["Loss"] = data["Total_Order_Value"]
    data.loc[data["Return_Status"] == "Not Returned", "Loss"] = 0

    # Encode binary columns
    data["Return_Status"] = data["Return_Status"].map({
        "Not Returned": 0,
        "Returned": 1
    })

    data["Discount_Applied"] = data["Discount_Applied"].map({
        "Yes": 1,
        "No": 0
    })

    # Drop date columns
    data = data.drop(columns=["Order_Date", "Return_Date"])

    # Fill categorical missing values
    categorical_cols = [
        "Product_Category",
        "Return_Reason",
        "User_Location",
        "Payment_Method",
        "Shipping_Method"
    ]

    for col in categorical_cols:
        data[col] = data[col].fillna(data[col].mode()[0])

    return data


data = load_data()

# ======================================================
# 2️⃣ MODEL TRAINING (Notebook Logic)
# ======================================================
@st.cache_resource
def train_model(data):

    categorical_cols = [
        "Product_Category",
        "Return_Reason",
        "User_Location",
        "Payment_Method",
        "Shipping_Method"
    ]

    X = data.drop(columns=["Loss"])
    y = data["Loss"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False
            ), categorical_cols)
        ],
        remainder="passthrough"
    )

    X_encoded = preprocessor.fit_transform(X)

    encoded_feature_names = preprocessor.named_transformers_["cat"] \
        .get_feature_names_out(categorical_cols)

    final_columns = list(encoded_feature_names) + [
        col for col in X.columns if col not in categorical_cols
    ]

    X_final = pd.DataFrame(X_encoded, columns=final_columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return model, preprocessor, final_columns, X_test, y_test, y_pred, r2, mae, rmse


model, preprocessor, final_columns, X_test, y_test, y_pred, r2, mae, rmse = train_model(data)

# ======================================================
# 3️⃣ DASHBOARD UI
# ======================================================
st.title("📊 Returned Product Loss & Risk Dashboard")

# Sidebar Filter
st.sidebar.header("Filter Options")
selected_category = st.sidebar.selectbox(
    "Select Product Category",
    data["Product_Category"].unique()
)

filtered_data = data[data["Product_Category"] == selected_category]

# ======================================================
# 4️⃣ KPI METRICS
# ======================================================
st.subheader("💰 Financial Overview")

col1, col2, col3 = st.columns(3)

total_loss = filtered_data["Loss"].sum()
avg_loss = filtered_data["Loss"].mean()
return_rate = filtered_data["Return_Status"].mean() * 100

col1.metric("Total Loss", f"₹ {round(total_loss,2)}")
col2.metric("Average Loss", f"₹ {round(avg_loss,2)}")
col3.metric("Return Rate", f"{round(return_rate,2)} %")

# ======================================================
# 5️⃣ LOSS BY RETURN REASON
# ======================================================
st.subheader("📦 Average Loss by Return Reason")

loss_by_reason = (
    filtered_data.groupby("Return_Reason")["Loss"]
    .mean()
    .sort_values(ascending=False)
)

fig1 = plt.figure()
loss_by_reason.plot(kind="bar")
plt.xticks(rotation=45)
st.pyplot(fig1)

# ======================================================
# 6️⃣ FEATURE IMPORTANCE
# ======================================================
st.subheader("🌳 Top 10 Important Features")

feature_importance = pd.Series(
    model.feature_importances_,
    index=final_columns
).sort_values(ascending=False).head(10)

fig2 = plt.figure()
feature_importance.sort_values().plot(kind="barh")
st.pyplot(fig2)

# ======================================================
# 7️⃣ MODEL PERFORMANCE
# ======================================================
st.subheader("📈 Model Performance")

fig3 = plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Loss")
plt.ylabel("Predicted Loss")
st.pyplot(fig3)

st.write("R² Score:", round(r2,3))
st.write("MAE:", round(mae,2))
st.write("RMSE:", round(rmse,2))

# ======================================================
# 8️⃣ SMART RECOMMENDATION ENGINE
# ======================================================
st.subheader("🧠 Suggested Actions")

top_reason = loss_by_reason.idxmax()

if "Defective" in top_reason:
    st.success("Improve quality checks & supplier audits.")
elif "Not as described" in top_reason:
    st.success("Improve product descriptions & images.")
elif "Wrong item" in top_reason:
    st.success("Strengthen warehouse verification system.")
elif "Changed mind" in top_reason:
    st.success("Optimize discount strategy & product previews.")
else:
    st.success("Monitor return behavior & logistics process.")

# ======================================================
# 9️⃣ CATEGORY LOSS PREDICTION
# ======================================================
st.subheader("🔮 Predicted Average Loss for Selected Category")

X_filtered = filtered_data.drop(columns=["Loss"])
X_filtered_encoded = preprocessor.transform(X_filtered)

X_filtered_final = pd.DataFrame(
    X_filtered_encoded,
    columns=final_columns
)

sample_input = X_filtered_final.mean().values.reshape(1, -1)
predicted_loss = model.predict(sample_input)

st.metric("Predicted Average Loss", f"₹ {round(float(predicted_loss[0]),2)}")