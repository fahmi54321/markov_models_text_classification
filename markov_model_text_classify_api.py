

# Mengimpor semua library yang diperlukan:
from flask import Flask, request, jsonify
import numpy as np
import string

import wget
from sklearn.model_selection import train_test_split


"""
Kita akan mulai dengan mengunduh dataset yang berisi kumpulan puisi dari Edgar Allan Poe dan Robert Frost.
Tujuan kita adalah membangun sebuah model yang dapat membedakan kedua penulis tersebut hanya dengan melihat satu baris puisi.
Jadi, setiap baris puisi akan dianggap sebagai satu sample (contoh data).
"""

url_edgar_allan_poe = "https://raw.githubusercontent.com/fahmi54321/markov_models_text_classification/refs/heads/main/edgar_allan_poe.txt"
url_robert_frost = "https://raw.githubusercontent.com/fahmi54321/markov_models_text_classification/refs/heads/main/robert_frost"
wget.download(url_edgar_allan_poe, 'edgar_allan_poe.txt') 
wget.download(url_robert_frost, 'robert_frost.txt') 

# Kemudian, kita membuat daftar nama file yang akan digunakan:
input_files = ['edgar_allan_poe.txt', 'robert_frost.txt']


# Pada percobaan ini, setiap satu baris puisi akan dianggap sebagai satu input sample, bukan satu bait (verse) atau seluruh puisi sekaligus.
input_texts = []
labels = []
for label, f in enumerate(input_files):
  for line in open(f):
    line = line.rstrip().lower()
    if line:
      line = line.translate(str.maketrans('', '', string.punctuation))
      input_texts.append(line)
      labels.append(label)

# Langkah selanjutnya adalah melakukan train-test split.
train_text, test_text, Ytrain, Ytest = train_test_split(input_texts, labels)

# Langkah selanjutnya adalah mengonversi teks menjadi angka (integer).
idx = 1
word2idx = {'<unk>': 0}

# Mengisi word2idx
for text in train_text:
    tokens = text.split()
    for token in tokens:
      if token not in word2idx:
        word2idx[token] = idx
        idx += 1      

# Langkah selanjutnya adalah mengubah data ini ke dalam format integer. Ingat, ini diperlukan agar kita bisa melakukan indexing pada A dan phi.
train_text_int = []
test_text_int = []
for text in train_text:
  tokens = text.split()
  line_as_int = [word2idx[token] for token in tokens]
  train_text_int.append(line_as_int)
for text in test_text:
  tokens = text.split()
  line_as_int = [word2idx.get(token, 0) for token in tokens]
  test_text_int.append(line_as_int)

# Karena kita memiliki dua kelas, berarti kita akan memiliki dua A dan dua phi.
V = len(word2idx)
A0 = np.ones((V, V))
pi0 = np.ones(V)
A1 = np.ones((V, V))
pi1 = np.ones(V)

"""
Langkah berikutnya adalah menginisialisasi A0, pi0, A1, dan pi1. 
Di sini, masing-masing array diinisialisasi dengan nilai 1. 
Alasannya adalah karena kita akan menggunakan teknik add-one smoothing (sebuah metode untuk menghindari probabilitas nol). 
Nilai 1 di sini adalah hitung palsu awal (initial fake counts) untuk setiap kata awal dan setiap transisi antar kata.
"""
def compute_counts(text_as_int, A, pi):
  for tokens in text_as_int:
    last_idx = None
    for idx in tokens:
      if last_idx is None:
        pi[idx] += 1
      else:
        A[last_idx, idx] += 1
      last_idx = idx
compute_counts([t for t, y in zip(train_text_int, Ytrain) if y == 0], A0, pi0)
compute_counts([t for t, y in zip(train_text_int, Ytrain) if y == 1], A1, pi1)

# Potongan kode ini digunakan untuk mengubah nilai hitungan (counts) pada matriks A dan vektor pi menjadi probabilitas valid.
A0 /= A0.sum(axis=1, keepdims=True)
pi0 /= pi0.sum()
A1 /= A1.sum(axis=1, keepdims=True)
pi1 /= pi1.sum()

# Mempermudah perhitungan, log probabilitas membuat operasi matematika pada model lebih sederhana dan efisien.
logA0 = np.log(A0)
logpi0 = np.log(pi0)
logA1 = np.log(A1)
logpi1 = np.log(pi1)

# Langkah berikutnya adalah menghitung prior (probabilitas awal).
count0 = sum(y == 0 for y in Ytrain)
count1 = sum(y == 1 for y in Ytrain)
total = len(Ytrain)
p0 = count0 / total
p1 = count1 / total
logp0 = np.log(p0)
logp1 = np.log(p1)

# Langkah selanjutnya adalah membangun classifier kita.
class Classifier:
  def __init__(self, logAs, logpis, logpriors):
    self.logAs = logAs
    self.logpis = logpis
    self.logpriors = logpriors
    self.K = len(logpriors)

  def _compute_log_likelihood(self, input_, class_):
    logA = self.logAs[class_]
    logpi = self.logpis[class_]
    last_idx = None
    logprob = 0
    for idx in input_:
      if last_idx is None:
        logprob += logpi[idx]
      else:
        logprob += logA[last_idx, idx]
      last_idx = idx
    return logprob
  
  def predict(self, inputs):
    predictions = np.zeros(len(inputs))
    for i, input_ in enumerate(inputs):
      posteriors = [self._compute_log_likelihood(input_, c) + self.logpriors[c] for c in range(self.K)]
      pred = np.argmax(posteriors)
      predictions[i] = pred
    return predictions

clf = Classifier([logA0, logA1], [logpi0, logpi1], [logp0, logp1])


# Inisialisasi Flask app
app = Flask(__name__)

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens_idx = [word2idx.get(token, 0) for token in tokens]
    return tokens_idx

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    input_tokens = preprocess_text(text)
    pred_label = clf.predict([input_tokens])[0]
    label_map = {0: 'Edgar Allan Poe', 1: 'Robert Frost'}
    pred_name = label_map.get(pred_label, 'Unknown')

    return jsonify({'prediction': pred_name, 'label': int(pred_label)})

if __name__ == '__main__':
    app.run(debug=True)
