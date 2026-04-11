import pandas as pd
import matplotlib.pyplot as plt
import re
import string
import nltk
import warnings
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from tkinter import Tk, Button, Label, filedialog, Text, Scrollbar, RIGHT, Y, END, messagebox
from tkinter import *

warnings.filterwarnings('ignore')
nltk.download('punkt')
nltk.download('wordnet')


# Fungsi preprocessing
def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    text = re.sub(r'([^\s\w]|_)+', ' ', str(text))  # hapus tanda baca
    tokens = word_tokenize(text.lower())            # tokenisasi + lowercase
    return ' '.join([lemmatizer.lemmatize(token) for token in tokens])


# Fungsi untuk klasifikasi dan evaluasi
def train_and_evaluate():
    global review_data, tfidf_df

    # Preprocessing
    review_data['cleaned_review_text'] = review_data['reviewText'].apply(preprocess_text)

    # TF-IDF
    tfidf_model = TfidfVectorizer(max_features=500)
    X_tfidf = tfidf_model.fit_transform(review_data['cleaned_review_text'])
    tfidf_df = pd.DataFrame(X_tfidf.todense(), columns=sorted(tfidf_model.vocabulary_))

    # Target
    review_data['target'] = review_data['overall'].apply(lambda x: 0 if x <= 4 else 1)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        tfidf_df, review_data['target'], test_size=0.3, random_state=42)

    # Model KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    # Evaluasi
    conf_matrix = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    #presentase evaluasi
    hsl_accuracy = f"{accuracy:.4f}"
    hsl_precision = f"{precision:.4f}"
    hsl_recall = f"{recall:.4f}"
    presentase_accuracy = f"{accuracy * 100:.2f}%"
    presentase_precision = f"{precision * 100:.2f}%"
    presentase_recall = f"{recall * 100:.2f}%"

    suitability_result = "\n=== Kelayakan Model ===\n"

    # Penilaian untuk aplikasi KESEHATAN
    if presentase_recall >= f"{85}%" :
        suitability_result += "✅ Cocok untuk aplikasi KESEHATAN (Recall tinggi)\n"
    else:
        suitability_result += "❌ Tidak cocok untuk aplikasi KESEHATAN (Recall terlalu rendah)\n"

    # Penilaian untuk aplikasi PENIPUAN
    if presentase_precision >= f"{85}%":
        suitability_result += "✅ Cocok untuk DETEKSI PENIPUAN (Precision tinggi)\n"
    else:
        suitability_result += "❌ Tidak cocok untuk DETEKSI PENIPUAN (Precision terlalu rendah)\n"

    

    # Tampilkan hasil di GUI
    output_box.delete(1.0, END)
    output_box.insert(END, "=== Confusion Matrix ===\n")
    output_box.insert(END, f"{conf_matrix}\n\n")
    output_box.insert(END, "=== Evaluation Metrics ===\n")
    output_box.insert(END, f"Accuracy : {hsl_accuracy}({presentase_accuracy})")
    output_box.insert(END, f"\nPrecision: {hsl_precision}({presentase_precision})")
    output_box.insert(END, f"\nRecall   : {hsl_recall}({presentase_recall})")
    output_box.insert(END, "\n=== Kelayakan Model ===\n")
    output_box.insert(END, f"{suitability_result}")


# Fungsi untuk memuat dataset
def load_dataset():
    global review_data
    file_path = filedialog.askopenfilename(title="Pilih file JSON", filetypes=[("JSON Files", "*.json")])
    if file_path:
        try:
            review_data = pd.read_json(file_path, lines=True)
            messagebox.showinfo("Berhasil", f"Dataset berhasil dimuat: {len(review_data)} data")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal memuat dataset:\n{e}")


# GUI

root = Tk()
root.title("Klasifikasi Sentimen dengan KNN")
root.geometry("600x500")
root.configure(bg="lightgreen")
# Label Judul
Label(root, text="Klasifikasi Sentimen Menggunakan KNN", font=("Arial", 14, "bold"), bg="lightgreen").pack(pady=10)
Label(root, text="Nama : Muhammad Isa Irawanto(42423049)", font=("Arial", 12), bg="lightgreen").pack(pady=10)
# Label dan tombol untuk memuat dataset
Label(root, text="Masukan Dataset JSON", font=("Arial", 10),bg='lightgreen').pack()
btn_load = Button(root, text="📂 Muat Dataset", command=load_dataset, width=20, bg="yellow")
btn_load.pack(pady=5)
# Label dan tombol untuk melatih model
Label(root, text="Latih dan Evaluasi Model", font=("Arial", 10),bg="lightgreen").pack()
btn_train = Button(root, text="🚀 Latih & Evaluasi Model", command=train_and_evaluate, width=25, bg="lightgreen")
btn_train.pack(pady=5)
# Label dan kotak hasil evaluasi
Label(root, text="Hasil Evaluasi:", font=("Arial", 11, "bold"), bg="lightgreen" ).pack(pady=10)
output_box = Text(root, height=15, width=70, bg="yellow")
output_box.pack(padx=10, pady=5)

scrollbar = Scrollbar(root)
scrollbar.pack(side=RIGHT, fill=Y)
output_box.config(yscrollcommand=scrollbar.set)
scrollbar.config(command=output_box.yview)

root.mainloop()
