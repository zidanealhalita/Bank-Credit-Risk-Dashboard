# Dashboard Risk Management — Credit Scoring & Early Warning System

## Isi Paket
- `app.py` — kode utama dashboard Streamlit
- `requirements.txt` — daftar library yang dibutuhkan
- `credit_risk_dataset_3500.csv` — dataset contoh (bawaan). Bisa diganti dengan dataset lain
  yang memiliki skema kolom sama, atau diunggah langsung dari sidebar aplikasi.

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy ke Streamlit Community Cloud
1. Push ketiga file di atas ke satu repo GitHub (bisa dalam folder yang sama).
2. Buka https://share.streamlit.io → New app → pilih repo tersebut → file utama `app.py`.
3. Deploy. Dataset bawaan otomatis terbaca karena berada di folder yang sama dengan `app.py`.
   Pengguna juga bisa mengunggah dataset lain lewat tombol upload di sidebar tanpa perlu redeploy.

## Skema Kolom Dataset yang Didukung
`Loan_ID, Customer_ID, Age, Employment_Type, Monthly_Income_IDR, Loan_Amount_IDR,
Tenor_Months, Interest_Rate_Pct, Monthly_Installment_IDR, Other_Installments_IDR,
Debt_to_Income_Ratio, Collateral_Value_IDR, Days_Past_Due, SLIK_Collectibility,
Missed_Payments_Last_12M`

`Employment_Type` bebas berisi kategori apa pun, namun model & fitur what-if di dashboard ini
di-hardcode untuk 3 kategori: `Salaried`, `Self-Employed`, `Professional`. Jika dataset lain
memakai kategori berbeda, sesuaikan bagian `emp_options` / dummy encoding di `app.py`.

`SLIK_Collectibility` diasumsikan memakai 3 label: `Kol-1 (Lancar)`, `Kol-2 (DPK)`,
`Kol-3 (Kurang Lancar)` — dipakai sebagai target model (Risk_Flag = bukan Kol-1) dan NPL_Flag
(= Kol-3).

## Fitur Utama
1. **Ringkasan Eksekutif** — KPI portofolio, komposisi kolektibilitas, insight otomatis.
2. **Analisis Portofolio** — distribusi variabel, heatmap bad rate, korelasi, scatter & boxplot interaktif.
3. **Early Warning System** — skor EWS rule-based (bobot & ambang batas bisa dikustomisasi), watchlist nasabah, unduh CSV.
4. **Model Credit Scoring** — Logistic Regression + Random Forest, ROC/KS/Gini, confusion matrix dengan threshold slider, feature importance, pemetaan skor ke grade kredit (A-F).
5. **Profil Nasabah** — pencarian individual, gauge PD & EWS, radar chart vs rata-rata segmen/portofolio, narasi otomatis.
6. **Simulasi What-If & Stress Test** — ubah parameter nasabah hipotetis secara real-time, atau jalankan skenario shock makro ke seluruh portofolio.
7. **Data & Ekspor** — tabel data lengkap, unduh CSV (terfilter, lengkap+skor, ringkasan statistik).

Seluruh filter global di sidebar (jenis pekerjaan, usia, DTI, DPD, plafon, status SLIK)
memengaruhi semua tab secara konsisten.
