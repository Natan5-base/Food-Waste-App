import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["StockQty", "DailySaleAvg", "DaysUntilExpiry"]
CAT = ["TemperatureSensitive", "TemperatureSupport", "OnPromotion"]

@st.cache_resource
def train_model():
    df = pd.read_csv("enhanced_smart_waste_dataset_v4.csv", sep=None, engine="python")
    df[CAT] = df[CAT].astype(str)
    X = df[NUM + CAT]
    y = df["IsSpoiled"].astype(str).str.lower().map({"true": 1, "false": 0})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])),
        ("clf", RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"))])
    model.fit(X_train, y_train)
    scores = {}
    for name, Xs, ys in [("Train", X_train, y_train), ("Test", X_test, y_test)]:
        pred = model.predict(Xs)
        scores[name] = (accuracy_score(ys, pred), f1_score(ys, pred))
    options = {c: sorted(X[c].unique()) for c in CAT}
    return model, scores, options

st.title("Prediksi Risiko Barang Kadaluarsa")
model, scores, options = train_model()

st.subheader("Evaluasi Model (Random Forest)")
for col, (name, (acc, f1)) in zip(st.columns(2), scores.items()):
    col.metric(f"Accuracy {name}", f"{acc:.3f}")
    col.metric(f"F1-score {name}", f"{f1:.3f}")

st.subheader("Input Data Produk")
data = {
    "StockQty": st.number_input("Jumlah stok", 0, 1000, 150),
    "DailySaleAvg": st.number_input("Rata-rata penjualan harian", 0.0, 100.0, 12.0),
    "DaysUntilExpiry": st.number_input("Sisa hari kadaluarsa", 0.0, 30.0, 2.0, 0.5),
}
for c in CAT:
    data[c] = st.selectbox(c, options[c])

if st.button("Prediksi"):
    row = pd.DataFrame([data])
    pred = model.predict(row)[0]
    prob = model.predict_proba(row)[0][1]
    if pred == 1:
        st.error(f"Berisiko BASI (probabilitas {prob:.1%})")
    else:
        st.success(f"Tidak basi (probabilitas basi {prob:.1%})")
