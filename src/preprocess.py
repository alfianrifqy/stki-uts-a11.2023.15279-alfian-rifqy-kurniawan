import os
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import nltk
from collections import Counter

# ================================================================
#   PREPARASI RESOURCES
#   Mengecek apakah tokenizer NLTK tersedia.
#   Jika belum, sistem akan mengunduh punkt secara otomatis.
# ================================================================
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Inisialisasi stemmer Bahasa Indonesia (Sastrawi)
factory = StemmerFactory()
try:
    stemmer = factory.create_stemmer()
except Exception:
    # fallback apabila instalasi Sastrawi gagal
    stemmer = None

# Daftar stopword sederhana gabungan Indonesia & Inggris
stopwords_ind = set([
    'dan','di','yang','ke','dari','pada','untuk','dengan','ini','itu','sebuah','sebagai',
    'the','is','a','an','of','in','on','for','to','by','and','or','not'
])


# ================================================================
#   CLEANING TEXT (Case Folding, Remove Symbols, Numbers)
# ================================================================
def clean(text):
    """
    Membersihkan teks sebelum tokenisasi.
    Tahapan:
        1. Case-folding → huruf menjadi lowercase
        2. Menghapus URL
        3. Menghapus tanda baca
        4. Menghapus angka
        5. Normalisasi whitespace

    Return: string teks bersih.
    """
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ================================================================
#   TOKENIZATION (Memecah teks menjadi kata)
# ================================================================
def tokenize(text):
    """
    Melakukan tokenisasi menggunakan NLTK word_tokenize.
    Return: list token.
    """
    return nltk.word_tokenize(text)


# ================================================================
#   STOPWORD REMOVAL
# ================================================================
def remove_stopwords(tokens):
    """
    Menghapus stopword dan token berukuran 1 karakter.
    Return: list token yg disaring.
    """
    return [t for t in tokens if t not in stopwords_ind and len(t) > 1]


# ================================================================
#   STEMMING (Indonesia - Sastrawi)
# ================================================================
def stem(tokens):
    """
    Melakukan stemming menggunakan Sastrawi.
    Jika stemmer gagal inisialisasi → mengembalikan token apa adanya.
    """
    if stemmer:
        return [stemmer.stem(t) for t in tokens]
    else:
        return tokens   # fallback


# ================================================================
#   PIPELINE LENGKAP UNTUK SATU DOKUMEN
# ================================================================
def process_text(text):
    """
    Pipeline preprocessing lengkap untuk satu dokumen:
        - clean()
        - tokenize()
        - remove_stopwords()
        - stem()
    Return: list token akhir yang sudah diproses.
    """
    c = clean(text)
    toks = tokenize(c)
    toks = remove_stopwords(toks)
    toks = stem(toks)
    return toks


# ================================================================
#   PIPELINE UNTUK SELURUH KORPUS
#   Input: folder data/raw
#   Output: folder data/processed
#   Juga menyimpan log JSON berisi:
#       - jumlah token per dokumen
#       - top 10 frequent tokens
# ================================================================
def process_corpus(input_dir, output_dir, log_path=None):
    """
    Memproses seluruh dokumen dalam folder input_dir.

    Tahapan:
        1. Membaca file .txt
        2. Menjalankan pipeline preprocessing per dokumen
        3. Menyimpan hasil ke data/processed/*.txt
        4. Menyimpan log ringkas (jumlah token + top 10 token)

    Return: list log hasil per dokumen.
    """
    os.makedirs(output_dir, exist_ok=True)
    log = []

    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith('.txt'):
            continue  # skip non-txt files

        # Baca dokumen
        p = os.path.join(input_dir, fname)
        with open(p, 'r', encoding='utf-8') as f:
            raw = f.read()

        # Preprocessing lengkap
        toks = process_text(raw)

        # Simpan output dalam bentuk string "token1 token2 token3 ..."
        out = ' '.join(toks)
        with open(os.path.join(output_dir, fname), 'w', encoding='utf-8') as fout:
            fout.write(out)

        # Hitung frekuensi token (untuk laporan)
        counts = Counter(toks)

        # Catat metadata
        log.append({
            'file': fname,
            'tokens': len(toks),
            'top10': counts.most_common(10)
        })

    # Simpan log JSON jika diberikan path
    if log_path:
        import json
        with open(log_path, 'w', encoding='utf-8') as lj:
            json.dump(log, lj, indent=2, ensure_ascii=False)

    return log


# ================================================================
#   MODE COMMAND LINE (CLI)
# ================================================================
if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--input', default='../data/raw')
    p.add_argument('--output', default='../data/processed')
    p.add_argument('--log', default='../reports/preprocess_log.json')

    args = p.parse_args()

    l = process_corpus(args.input, args.output, args.log)
    print('Processed', len(l), 'documents.')
