# Analisis Penjualan Produk Sebelum Masa Kadaluarsa
Proyek analisis perilaku penjualan dan promosi untuk membantu mencegah
kerugian akibat barang kadaluarsa. Model Random Forest memprediksi apakah
suatu produk berisiko basi (`IsSpoiled`).

**Demo:** https://food-waste-app-8mkpdg9tfovkqc8pz6lakn.streamlit.app

## Fitur Input
- Jumlah stok (`StockQty`)
- Rata-rata penjualan harian (`DailySaleAvg`)
- Sisa hari kadaluarsa (`DaysUntilExpiry`)
- `TemperatureSensitive`, `TemperatureSupport`, `OnPromotion`

## Metode
- Algoritma: Random Forest Classifier (100 pohon, class weight balanced)
- Preprocessing: StandardScaler dan One-Hot Encoding
- Pembagian data: 80% train, 20% test (stratified)
- Dataset: 1.000 baris data produk

## Hasil Evaluasi
| Metrik | Train | Test |
|---|---|---|
| Accuracy | 1.000 | 1.000 |
| F1-score | 1.000 | 1.000 |

## Menjalankan di Lokal
    pip install -r requirements.txt
    streamlit run app.py
