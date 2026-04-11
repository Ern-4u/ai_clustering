import pandas as pd
import matplotlib.pyplot as plt
import re
import string
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
from pylab import *
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import nltk
import warnings
warnings.filterwarnings('ignore')

# Unduh resource nltk (gunakan 'punkt', bukan 'punkt_tab')
nltk.download('punkt')
nltk.download('wordnet')

# Baca dataset
review_data = pd.read_json('reviews_Musical_Instruments_5.json', lines=True)
print(review_data[['reviewText', 'overall']].head())

# Preprocessing: Lemmatization
lemmatizer = WordNetLemmatizer()
review_data['cleaned_review_text'] = review_data['reviewText'].apply(
    lambda x: ' '.join([lemmatizer.lemmatize(word.lower())
                        for word in word_tokenize(re.sub(r'([^\s\w]|_)+', ' ', str(x)))]))

print(review_data[['cleaned_review_text', 'reviewText', 'overall']].head())

# TF-IDF vectorization
tfidf_model = TfidfVectorizer(max_features=500)
X_tfidf = tfidf_model.fit_transform(review_data['cleaned_review_text'])
tfidf_df = pd.DataFrame(X_tfidf.todense(), columns=sorted(tfidf_model.vocabulary_))
print(tfidf_df.head())

# Target: 0 jika overall <= 4, 1 jika 5
review_data['target'] = review_data['overall'].apply(lambda x: 0 if x <= 4 else 1)
print(review_data['target'].value_counts())


#  Tambahkan split data di sini

X_train, X_test, y_train, y_test = train_test_split(
    tfidf_df, review_data['target'], test_size=0.2, random_state=42)

print("\n=== Jumlah Data ===")
print(f"Total data      : {len(review_data)}")
print(f"Data latih (train): {len(X_train)}")
print(f"Data uji (test)  : {len(X_test)}")

print("\nDistribusi label di data latih:")
print(y_train.value_counts())
print("\nDistribusi label di data uji:")
print(y_test.value_counts())


# Train model Logistic Regression
from sklearn.neighbors import KNeighborsClassifier  # tambahkan import ini

# Train model K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)  # kamu bisa ubah jumlah tetangga (default 5)
knn.fit(X_train, y_train)

# Prediksi data test
y_pred = knn.predict(X_test)

# Evaluasi
conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

# Tampilkan hasil
print("\n=== Confusion Matrix ===")
print(conf_matrix)

print("\n=== Evaluation Metrics ===")
print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall   : {recall:.4f} ({recall * 100:.2f}%)")

