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
import nltk
import warnings
warnings.filterwarnings('ignore')

# from google.colab import drive
# drive.mount('/content/drive')

review_data = pd.read_json('reviews_Musical_Instruments_5.json', lines=True)

print(review_data[['reviewText', 'overall']].head())

import nltk
nltk.download('punkt_tab')

lemmatizer = WordNetLemmatizer()

# nltk.download('wordnet')
review_data['cleaned_review_text'] = review_data['reviewText'].apply(\
lambda x : ' '.join([lemmatizer.lemmatize(word.lower()) \
    for word in word_tokenize(re.sub(r'([^\s\w]|_)+', ' ', str(x)))]))

# Create a DataFrame from the TFIDF matrix representation of the cleaned version of the reviewText
print(review_data[['cleaned_review_text', 'reviewText','overall']].head())

#create a tf-idf matrix and transform it into dataframe
tfidf_model = TfidfVectorizer(max_features=500)
tfidf_df = pd.DataFrame(tfidf_model.fit_transform(review_data['cleaned_review_text']).todense())
tfidf_df.columns = sorted(tfidf_model.vocabulary_)
print(tfidf_df.head())

# we do need to create a new column target wich will have 0 if the overall parameter is less than 4 and 1 otherwise
review_data['target'] = review_data['overall'].apply(lambda x : 0 if x<=4 else 1)
review_data['target'].value_counts()

# We will use the sklearn logistic regresion function to fit a logistic regression model on the TF-IDF representation of these reviews after cleaning
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()
logreg.fit(tfidf_df,review_data['target'])
predicted_labels = logreg.predict(tfidf_df)
logreg.predict_proba(tfidf_df)[:,1]

# we will use the cross tab function of pandas to compare the result of our classification model with the actual classes
review_data['predicted_labels'] = predicted_labels
print(pd.crosstab(review_data['target'], review_data['predicted_labels']))

# Simulasi data dari hasil
y_true = ([0] * (1543 + 1780)) + ([1] * (623 + 6315))  # Target asli
y_pred = ([0] * 1543 + [1] * 1780) + ([0] * 623 + [1] * 6315)  # Prediksi

# Hitung metrik evaluasi
conf_matrix = confusion_matrix(y_true, y_pred)
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)

# Tampilkan hasil
print("=== Confusion Matrix ===")
print(conf_matrix)

print("\n=== Evaluation Metrics ===")
print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall   : {recall:.4f} ({recall * 100:.2f}%)")