import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("exam_data_202255011.csv")

# Normalize column names to avoid case sensitivity
df.columns = df.columns.str.strip().str.lower()

print("Initial shape:", df.shape)
print(df.info())
print(df.describe())

# Data Quality Audit

print("\nMissing values per column:\n", df.isna().sum())
empty_rows = df[df.isna().all(axis=1)]
print("Completely empty rows:", empty_rows.shape[0])

# Checks the data types
print("\nColumn types:\n", df.dtypes)

# Checks unique values for coordinates (to detect hex)
print("X Coord sample values:", df["x_coord"].unique()[:20])
print("Y Coord sample values:", df["y_coord"].unique()[:20])

# Data Cleaning and preprocessing
# DCP1 Remove fully empty rows
df = df.dropna(how='all')

# DCP2 Convert numeric columns safely
numeric_cols = [
    "measurement_gamma_0",
    "value_alpha_1",
    "measurement_beta_2",
    "reading_theta_3",
    "x_coord",
    "y_coord",
    "aux_reading",
    "target_value"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# DCP3 Convert hexadecimal coordinates if present
def convert_hex(val):
    try:
        if isinstance(val, str) and val.startswith("0x"):
            return int(val, 16)
        return val
    except:
        return np.nan

df["x_coord"] = df["x_coord"].apply(convert_hex)
df["y_coord"] = df["y_coord"].apply(convert_hex)

# DCP4 Impute missing values with KNN
features_for_impute = df.drop(columns=["target_category"])
imputer = KNNImputer(n_neighbors=5)
df_imputed = pd.DataFrame(
    imputer.fit_transform(features_for_impute),
    columns=features_for_impute.columns
)
df_imputed["target_category"] = df["target_category"].values

# DCP5 Outlier detection (Isolation Forest)
iso = IsolationForest(contamination=0.02, random_state=42)
outliers = iso.fit_predict(df_imputed[numeric_cols])
df_imputed["outlier"] = outliers
df_clean = df_imputed[df_imputed["outlier"] == 1].drop(columns=["outlier"])

print("\nShape after cleaning:", df_clean.shape)

# Operational Status Prediction
X = df_clean.drop(columns=["target_category", "target_value"])
y = df_clean["target_category"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\n--- Classification Results ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Target Category")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Energy Output Analysis
X_reg = df_clean.drop(columns=["target_value", "target_category"])
y_reg = df_clean["target_value"]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg = RandomForestRegressor(n_estimators=200, random_state=42)
reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)

print("\n--- Regression Results ---")
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print("MAE:", mean_absolute_error(y_test_r, y_pred_r))
print("RMSE:", np.sqrt(mean_squared_error(y_test_r, y_pred_r)))
print("R2:", r2_score(y_test_r, y_pred_r))

# Feature importance
importances = pd.Series(reg.feature_importances_, index=X_reg.columns)
importances.sort_values().plot(kind="barh", title="Feature Importance for Energy Output")
plt.show()

# Panel Segmentation (clustering)
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_clean[X_reg.columns])

kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(scaled_features)
df_clean["cluster"] = clusters

# Plot clusters on coordinates
sns.scatterplot(
    x=df_clean["x_coord"],
    y=df_clean["y_coord"],
    hue=df_clean["cluster"],
    palette="tab10"
)
plt.title("Panel Clusters by Coordinates")
plt.show()

# Save cleaned data for report/analysis
df_clean.to_csv("cleaned_data.csv", index=False)
print("\nCleaned data saved to 'cleaned_data.csv'")