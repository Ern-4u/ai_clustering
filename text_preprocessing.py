#Install terlebih dahulu library nltk, dengan perintahnya
#pip install nltk
#
#Berikut adalah cara melakukan tokenisasi
#ada dua method yang umum digunakan
#sent_tokenize dan word_tokenize

from nltk.tokenize import sent_tokenize
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer #PorterStemmer merupakan stemmer untuk bahasa Inggris

s = "Saya ingin menjadi orang sukses dan menyukseskan"

#Agar dua method (sent_ dan word_) dapat berjalan,
#terlebih dahulu download punkt_tab
#dengan perintahnya
# import nltk
# nltk.download('punkt_tab')

print(sent_tokenize(s))
print(word_tokenize(s))

#Proses stemming
sts = word_tokenize(s)
stemmer = PorterStemmer()
print ([stemmer.stem(st) for st in sts])

#Contoh kasus dalam bahasa Inggris

from nltk.corpus import stopwords
# import nltk
# nltk.download('stopwords')
 
es = "I want to be a successful person and help others succeed."
 
stop_words = set(stopwords.words('english'))
 
ests = word_tokenize(es)
#rubah menjadi huruf kecil jika ada stop word kapital
filtered_sentence = [est for est in ests if not est.lower() in stop_words]
# #jika tanpa kapital
# #filtered_sentence = []
# # for est in ests:
# #     if est not in stop_words:
# #         filtered_sentence.append(est)
 
print(ests)
print(filtered_sentence)

#Untuk dataset berupa bahasa Indonesia
#gunakan library Sastrawi
#install terlebih dahulu 
#pip install Sastrawi 
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# create stemmer
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# stemming process
sentence = 'Perekonomian Indonesia sedang dalam pertumbuhan yang membanggakan'
output   = stemmer.stem(sentence)

print(output)
# ekonomi indonesia sedang dalam tumbuh yang bangga

print(stemmer.stem('Saya ingin menjadi orang sukses dan menyukseskan'))