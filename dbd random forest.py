# ==============================
# Library
# ==============================
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import pickle

# ==============================
# Data Collection
# ==============================
file_path = "dataset.csv"
df = pd.read_csv(file_path)

# ==============================
# Data Preprocessing
# ==============================
label_encoders = {}
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
label_encoders['Gender'] = le

X = df[['Gender', 'Age', 'NS1', 'IgG', 'IgM']]
y = df['Outcome']

# Handling imbalance dengan SMOTE
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

# ==============================
# Data Splitting
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==============================
# Model Selection & Hyperparameter Tuning
# ==============================
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)

model = grid_search.best_estimator_

# ==============================
# Model Evaluation
# ==============================
train_accuracy = accuracy_score(y_train, model.predict(X_train))
test_accuracy = accuracy_score(y_test, model.predict(X_test))

print(f"\n===== Model Evaluation =====")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Training Accuracy: {train_accuracy:.2f}")
print(f"Testing Accuracy : {test_accuracy:.2f}")

y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ==============================
# Save Model + Preprocessing
# ==============================
with open("dbd_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

# ==============================
# Prediction Function
# ==============================
def predict_patient():
    print("\n===== Patient Prediction =====")
    gender = input("Gender (Male/Female): ").strip().capitalize()
    if gender not in label_encoders['Gender'].classes_:
        print("⚠️ Invalid gender input. Please enter 'Male' or 'Female'.")
        return

    try:
        age = int(input("Age: "))
        ns1 = int(input("NS1 (0=Negatif, 1=Positif): "))
        igg = int(input("IgG (0=Negatif, 1=Positif): "))
        igm = int(input("IgM (0=Negatif, 1=Positif): "))
    except ValueError:
        print("⚠️ Invalid input. Please enter numeric values for Age, NS1, IgG, IgM.")
        return

    # Transform gender
    gender_val = label_encoders['Gender'].transform([gender])[0]

    # Buat dataframe pasien
    patient_data = pd.DataFrame([[gender_val, age, ns1, igg, igm]],
                                columns=['Gender', 'Age', 'NS1', 'IgG', 'IgM'])

    # Scale data
    patient_data = scaler.transform(patient_data)

    # Prediksi
    prediction = model.predict(patient_data)[0]
    proba = model.predict_proba(patient_data)[0][prediction]

    result = "🩸 Positive for Dengue" if prediction == 1 else "✅ Negative for Dengue"
    print(f"\nPrediction: {result} (Confidence: {proba:.2f})")

# ==============================
# Run Patient Prediction (CLI)
# ==============================
if __name__ == "__main__":
    predict_patient()
import matplotlib.pyplot as plt

# Ambil importance
importances = model.feature_importances_
features = ['Gender', 'Age', 'NS1', 'IgG', 'IgM']

# Visualisasi
plt.bar(features, importances)
plt.title("Feature Importance Random Forest")
plt.ylabel("Importance")
plt.show()

# Print ranking
for f, imp in zip(features, importances):
    print(f"{f}: {imp:.4f}")
