import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize
import re, string
import nltk
import seaborn as sns
from sklearn.decomposition import PCA

# Unduh data NLTK
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Inisialisasi stopwords dan lemmatizer
stop_words = stopwords.words('english') + list(string.printable)
lemmatizer = WordNetLemmatizer()

class TextClusteringApp:
    def __init__(self, master):
        self.master = master
        master.title("KMeans Text Clustering (Input Manual)")

        # Input jumlah cluster
        self.k_label = ttk.Label(master, text="Jumlah Cluster:")
        self.k_label.pack()
        self.k_entry = ttk.Entry(master)
        self.k_entry.pack(pady=5)

        # Area input teks
        self.text_input_label = ttk.Label(master, text="Masukkan Teks (1 dokumen per baris):")
        self.text_input_label.pack()
        self.text_input = tk.Text(master, height=10, width=80)
        self.text_input.pack(pady=5)

        # Tombol proses clustering
        self.cluster_btn = ttk.Button(master, text="Clusterkan", command=self.cluster_text)
        self.cluster_btn.pack(pady=5)

        # Area output
        self.output_text = tk.Text(master, height=12, width=80)
        self.output_text.pack()

    def clean_text(self, text):
        tokens = word_tokenize(re.sub(r'([^\s\w]|_)+', ' ', str(text)))
        return ' '.join([lemmatizer.lemmatize(word.lower()) for word in tokens if word.lower() not in stop_words])

    def cluster_text(self):
        raw_text = self.text_input.get("1.0", tk.END).strip()
        if not raw_text:
            messagebox.showwarning("Peringatan", "Teks tidak boleh kosong.")
            return

        try:
            k = int(self.k_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Jumlah cluster harus berupa angka!")
            return

        documents = [line.strip() for line in raw_text.split("\n") if line.strip()]
        if len(documents) < k:
            messagebox.showerror("Error", "Jumlah dokumen lebih sedikit dari jumlah cluster.")
            return

        df = pd.DataFrame({'text': documents})
        df['cleaned_text'] = df['text'].apply(self.clean_text)

        # TF-IDF
        tfidf = TfidfVectorizer(max_features=200)
        X = tfidf.fit_transform(df['cleaned_text'])

        # Clustering
        model = KMeans(n_clusters=k, random_state=42)
        df['cluster'] = model.fit_predict(X)

        # Output ke GUI
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, "Hasil Clustering:\n\n")
        for i, row in df.iterrows():
            self.output_text.insert(tk.END, f"[Cluster {row['cluster']}] {row['text']}\n")

        # Visualisasi
        try:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X.toarray())
            df['x'], df['y'] = coords[:, 0], coords[:, 1]

            plt.figure(figsize=(8,6))
            sns.scatterplot(data=df, x='x', y='y', hue='cluster', palette='Set1')
            plt.title("Visualisasi Clustering (PCA)")
            plt.show()
        except Exception as e:
            self.output_text.insert(tk.END, f"\nGagal visualisasi: {e}")

        # Simpan hasil
        df.to_csv("hasil_clustering_manual.csv", index=False)
        self.output_text.insert(tk.END, "\nHasil disimpan ke 'hasil_clustering_manual.csv'\n")

# Jalankan aplikasi
root = tk.Tk()
app = TextClusteringApp(root)
root.mainloop()
