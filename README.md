# 🎸 Analisis Sentimen Ulasan Produk Amazon Menggunakan K-Nearest Neighbors (KNN)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Sentiment%20Analysis-success?style=for-the-badge)

> **Mengubah ribuan ulasan pelanggan menjadi wawasan bisnis yang terukur secara otomatis.**  
> Proyek *Natural Language Processing* (NLP) ini mengimplementasikan algoritma **K-Nearest Neighbors (KNN)** dengan pembobotan fitur **TF-IDF** untuk mengklasifikasikan sentimen ulasan produk kategori *Musical Instruments* dari Amazon.

---

## 📑 Daftar Isi
- [Latar Belakang & Tujuan](#-latar-belakang--tujuan)
- [Deskripsi Dataset](#-deskripsi-dataset)
- [Alur Kerja Proyek (Pipeline)](#-alur-kerja-proyek-pipeline)
- [Struktur Direktori](#-struktur-direktori)
- [Instalasi & Penggunaan](#-instalasi--penggunaan)
- [Evaluasi & Metrik Model](#-evaluasi--metrik-model)
- [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)

---

## 🎯 Latar Belakang & Tujuan

Di platform *e-commerce* seperti Amazon, ulasan pelanggan (*customer reviews*) memegang peranan vital dalam memengaruhi keputusan pembelian serta evaluasi kualitas produk. Namun, membaca ribuan ulasan secara manual sangat tidak efisien.

**Tujuan utama proyek ini adalah:**
1. Membangun *pipeline* pemrosesan teks (*Text Preprocessing*) untuk membersihkan data ulasan mentah berbahasa Inggris.
2. Mengekstraksi fitur teks menjadi representasi vektor numerik menggunakan metode **TF-IDF**.
3. Mengimplementasikan dan mengoptimalkan algoritma **K-Nearest Neighbors (KNN)** dengan berbagai parameter $k$ dan metrik jarak (*Euclidean* vs. *Cosine*).
4. Mengevaluasi performa klasifikasi sentimen secara objektif menggunakan metrik evaluasi standar.

---

## 📁 Deskripsi Dataset

Dataset yang digunakan adalah **Amazon Product Reviews (Kategori: *Musical Instruments*)** yang disimpan dalam format *JSON Lines* (`.json`).

### 1. Skema Atribut Data
| Atribut | Tipe Data | Deskripsi | Status dalam Pemodelan |
| :--- | :--- | :--- | :--- |
| `reviewerID` | `string` | ID unik pemberi ulasan | ❌ *Dihapus (Tidak relevan)* |
| `asin` | `string` | ID unik produk (*Amazon Standard ID*) | ❌ *Dihapus (Tidak relevan)* |
| `reviewerName` | `string` | Nama pengguna Amazon | ❌ *Dihapus (Tidak relevan)* |
| `helpful` | `list[int]` | Rasio pengguna yang terbantu `[ya, total]` | ❌ *Dihapus (Tidak relevan)* |
| `reviewText` | `string` | **Teks lengkap ulasan pelanggan** | ✅ **Fitur Utama ($X$)** |
| `overall` | `float` | **Rating bintang produk (`1.0` – `5.0`)** | ✅ **Target Label ($y$)** |
| `summary` | `string` | Judul atau ringkasan singkat ulasan | ➕ *Opsional (Digabung ke $X$)* |
| `unixReviewTime` | `int` | Waktu ulasan dalam format *Unix Timestamp* | ❌ *Dihapus (Tidak relevan)* |
| `reviewTime` | `string` | Tanggal ulasan (`MM DD, YYYY`) | ❌ *Dihapus (Tidak relevan)* |

### 2. Contoh Sampel Data Mentah
```json
{
  "reviewerID": "A2IBPI20UZIR0U",
  "asin": "1384719342",
  "reviewerName": "cassandra tu",
  "helpful": [0, 0],
  "reviewText": "Not much to write about here, but it does exactly what it's supposed to. filters out the pop sounds. now my recordings are much more crisp...",
  "overall": 5.0,
  "summary": "good",
  "unixReviewTime": 1393545600,
  "reviewTime": "02 28, 2014"
}
```

### 3. Transformasi Label Sentimen (*Sentiment Labeling*)
Karena dataset asli berbentuk rating numerik (`overall`), dilakukan pemetaan (*mapping*) ke dalam kelas sentimen berikut:

* 🟢 **Positif (`Positive`)** $\rightarrow$ Rating `4.0` dan `5.0`
* 🟡 **Netral (`Neutral`)** $\rightarrow$ Rating `3.0` *(dapat dipertahankan atau difilter untuk skenario klasifikasi biner)*
* 🔴 **Negatif (`Negative`)** $\rightarrow$ Rating `1.0` dan `2.0`

---

## ⚙️ Alur Kerja Proyek (*Pipeline*)

```text
[Data JSON Mentah] 
       │
       ▼
[1. Data Cleaning & Labeling] ──► Hapus duplikat/null, konversi rating 'overall' ke label
       │
       ▼
[2. Text Preprocessing]       ──► Lowercasing, Hapus Tanda Baca/Emotikon, Stopwords, Lemmatization
       │
       ▼
[3. Feature Extraction]       ──► Pembobotan kata menggunakan TF-IDF Vectorizer
       │
       ▼
[4. Pemodelan KNN]            ──► Train-Test Split (80:20) + Tuning nilai k & Cosine Distance
       │
       ▼
[5. Evaluasi Model]           ──► Accuracy, Precision, Recall, F1-Score & Confusion Matrix
```

### Detail *Text Preprocessing*
Data ulasan nyata mengandung banyak noise (seperti emotikon `:D`, `:]`, tanda baca berlebih, dan kata sambung). Tahapan pembersihan meliputi:
1. **Case Folding:** Mengubah seluruh huruf menjadi huruf kecil (*lowercase*).
2. **Noise Removal:** Menghapus angka, simbol, tanda baca, dan *emoticon*.
3. **Tokenization & Stopwords Removal:** Memecah kalimat menjadi token kata dan membuang kata umum bahasa Inggris (*the, is, at, which*, dll.) menggunakan pustaka `NLTK`.
4. **Lemmatization:** Mengembalikan kata ke bentuk dasarnya (*contoh: "recordings" $\rightarrow$ "recording"*, *"filters" $\rightarrow$ "filter"*).

---

## 📂 Struktur Direktori

```text
analisis-sentimen-knn/
├── data/
│   └── Musical_Instruments_5.json    # Dataset ulasan produk Amazon
├── notebooks/
│   └── analisis_sentimen_knn.ipynb   # Eksplorasi data, visualisasi, & pemodelan
├── src/
│   ├── preprocessing.py              # Fungsi pembersihan teks
│   └── train_model.py                # Skrip pelatihan & evaluasi KNN
├── requirements.txt                  # Daftar dependensi Python
└── README.md                         # Dokumentasi proyek
```

---

## 🚀 Instalasi & Penggunaan

Ikuti langkah-langkah berikut untuk menjalankan proyek ini di komputer lokal Anda:

### 1. *Clone* Repositori
```bash
git clone https://github.com/username/analisis-sentimen-knn.git
cd analisis-sentimen-knn
```

### 2. Buat *Virtual Environment* (Direkomendasikan)
```bash
python -m venv venv
# Aktivasi di Windows:
venv\Scripts\activate
# Aktivasi di macOS/Linux:
source venv/bin/activate
```

### 3. *Install* Dependensi
```bash
pip install -r requirements.txt
# Atau install secara manual:
pip install pandas numpy scikit-learn nltk matplotlib seaborn jupyter
```

### 4. Jalankan Notebook
```bash
jupyter notebook notebooks/analisis_sentimen_knn.ipynb
```

---

## 📊 Evaluasi & Metrik Model

Karena data ulasan *e-commerce* umumnya memiliki distribusi yang tidak seimbang (*imbalanced dataset*—ulasan bintang 5 jauh lebih banyak daripada bintang 1), evaluasi model tidak hanya bergantung pada **Accuracy**, melainkan juga memperhatikan:

* **Precision:** Ketepatan model dalam memprediksi suatu kelas sentimen.
* **Recall:** Kemampuan model menemukan kembali seluruh sampel pada kelas tertentu.
* **F1-Score (Macro & Weighted):** Rata-rata harmonik antara *Precision* dan *Recall* untuk mengukur keseimbangan performa pada kelas minoritas.
* **Confusion Matrix:** Visualisasi detail kesalahan klasifikasi antar kelas sentimen.

> 💡 **Tips Optimasi KNN pada Teks:** Penggunaan metrik jarak **`cosine`** (`metric='cosine'`) pada algoritma KNN umumnya memberikan hasil yang jauh lebih akurat dibandingkan jarak *Euclidean* karena vektor TF-IDF bersifat *high-dimensional* dan *sparse*.

---

## 🔮 Pengembangan Selanjutnya

Beberapa ide peningkatan yang dapat diterapkan pada proyek ini ke depannya:
- [ ] Menangani ketidakseimbangan kelas (*imbalanced data*) menggunakan teknik **SMOTE** atau *Random Undersampling*.
- [ ] Menggabungkan fitur `summary` dengan `reviewText` untuk memperkaya konteks sentimen.
- [ ] Melakukan perbandingan performa KNN dengan algoritma lain seperti **Naive Bayes**, **Support Vector Machine (SVM)**, dan **Logistic Regression**.
- [ ] Membangun antarmuka web interaktif sederhana menggunakan **Streamlit** untuk prediksi sentimen secara *real-time*.

---

<p align="center">
  Dibuat dengan ❤️ untuk eksplorasi <i>Data Science</i> & <i>Natural Language Processing</i>.
</p>
