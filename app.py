from flask import Flask, render_template, request
import pickle
import pandas as pd

# ==============================
# Load Model + Preprocessing
# ==============================
model = pickle.load(open("dbd_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
label_encoders = pickle.load(open("label_encoders.pkl", "rb"))

# ==============================
# Flask App
# ==============================
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        gender = request.form["gender"]
        age = int(request.form["age"])
        ns1 = int(request.form["ns1"])
        igg = int(request.form["igg"])
        igm = int(request.form["igm"])

        # Encode gender
        gender_val = label_encoders['Gender'].transform([gender])[0]

        # Buat dataframe pasien
        patient_data = pd.DataFrame(
            [[gender_val, age, ns1, igg, igm]],
            columns=['Gender', 'Age', 'NS1', 'IgG', 'IgM']
        )

        # Scale data
        patient_data = scaler.transform(patient_data)

        # Prediksi
        prediction = model.predict(patient_data)[0]
        proba = max(model.predict_proba(patient_data)[0])

        result = "🩸 Positive for Dengue" if prediction == 1 else "✅ Negative for Dengue"

        return render_template("index.html",
                               prediction_text=f"{result} (Confidence: {proba:.2f})")
    except Exception as e:
        return render_template("index.html", prediction_text=f"⚠️ Error: {e}")

if __name__ == "__main__":
    # host=0.0.0.0 supaya bisa diakses lewat HP (jaringan lokal)
    app.run(host="0.0.0.0", port=5000, debug=True)

