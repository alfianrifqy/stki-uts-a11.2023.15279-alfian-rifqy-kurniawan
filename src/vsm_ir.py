import os, math
from collections import defaultdict

# ================================================================
#   TERM FREQUENCY (TF)
# ================================================================
def compute_tf(doc_tokens):
    """
    Menghitung Term Frequency (TF) sederhana:
        TF(t,d) = jumlah kemunculan t dalam dokumen d

    Input:
        doc_tokens : list token dalam dokumen

    Return:
        dict term -> frekuensi
    """
    tf = {}
    for t in doc_tokens:
        tf[t] = tf.get(t, 0) + 1
    return tf


# ================================================================
#   MEMBANGUN TF DAN DOCUMENT FREQUENCY
# ================================================================
def build_term_doc_maps(docs):
    """
    Membentuk struktur:
        - doc_tf : TF per dokumen
        - term_doc_freq : Document Frequency (DF)

    DF(t) = berapa banyak dokumen yang mengandung t

    Input:
        docs : dict {doc_id : "token token token"}

    Return:
        doc_tf, term_doc_freq
    """
    term_doc_freq = defaultdict(int)
    doc_tf = {}

    for doc_id, text in docs.items():
        tokens = text.split()
        tf = compute_tf(tokens)
        doc_tf[doc_id] = tf

        # DF dihitung sekali per dokumen (pakai set)
        for t in tf.keys():
            term_doc_freq[t] += 1

    return doc_tf, term_doc_freq


# ================================================================
#   INVERSE DOCUMENT FREQUENCY (IDF)
# ================================================================
def compute_idf(term_doc_freq, N):
    """
    Menghitung IDF menggunakan rumus klasik:
        IDF(t) = log(N / DF(t))

    Parameter:
        term_doc_freq : DF(t)
        N             : jumlah dokumen total

    Return:
        dict term -> idf value
    """
    idf = {}
    for t, df in term_doc_freq.items():
        idf[t] = math.log((N / df)) if df > 0 else 0.0
    return idf


# ================================================================
#   MEMBANGUN MATRICS TF-IDF
# ================================================================
def build_tfidf_matrix(docs):
    """
    Membangun matriks TF-IDF lengkap:
        baris = dokumen
        kolom = term dalam vocab

    Juga mengembalikan:
        - vocab (list term)
        - doc_ids (daftar dokumen terurut)
        - idf (nilai idf per term)

    Return:
        vocab, doc_ids, tfidf_matrix, idf
    """
    import numpy as np

    N = len(docs)

    # Hitung TF dan DF
    doc_tf, term_doc_freq = build_term_doc_maps(docs)

    # Hitung IDF
    idf = compute_idf(term_doc_freq, N)

    # Vocabulary (diurutkan agar konsisten)
    vocab = sorted(term_doc_freq.keys())
    idx = {t: i for i, t in enumerate(vocab)}

    # Matriks TF-IDF
    mat = np.zeros((N, len(vocab)))
    for i, doc_id in enumerate(sorted(docs.keys())):
        tf = doc_tf[doc_id]
        for t, f in tf.items():
            j = idx[t]
            mat[i, j] = f * idf.get(t, 0.0)

    return vocab, sorted(docs.keys()), mat, idf


# ================================================================
#   COSINE SIMILARITY
# ================================================================
def cosine_sim(vec1, vec2):
    """
    Menghitung cosine similarity:
        cos = dot(a,b) / (||a|| * ||b||)
    """
    import numpy as np

    dot = float((vec1 * vec2).sum())
    n1 = math.sqrt((vec1 * vec1).sum())
    n2 = math.sqrt((vec2 * vec2).sum())

    return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0


# ================================================================
#   RANKING QUERY (VSM)
# ================================================================
def rank_query(query, docs, top_k=3):
    """
    Melakukan ranking dokumen menggunakan:
        - Representasi TF-IDF
        - Cosine similarity

    Tahap:
        1. Bangun matriks TF-IDF dokumen
        2. Representasikan query sebagai TF-IDF
        3. Hitung similarity(query, dok)
        4. Sort berdasarkan skor tertinggi

    Return:
        top-k dokumen beserta skor
    """
    import numpy as np

    # Bangun TF-IDF corpora
    vocab, doc_ids, mat, idf = build_tfidf_matrix(docs)
    idx = {t: i for i, t in enumerate(vocab)}

    # Representasi query
    qvec = np.zeros((len(vocab),))
    for t in query.split():
        if t in idx:
            qvec[idx[t]] += 1 * idf.get(t, 0.0)

    # Hitung cosine similarity untuk setiap dokumen
    scores = []
    for i, doc_id in enumerate(doc_ids):
        s = cosine_sim(qvec, mat[i, :])
        scores.append((doc_id, float(s)))

    # Urutkan descending berdasarkan skor
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# ================================================================
#   CLI MODE (opsional)
# ================================================================
if __name__ == '__main__':
    import argparse, os
    p = argparse.ArgumentParser()
    p.add_argument('--processed', default='../data/processed')
    p.add_argument('--query', required=True)
    p.add_argument('--k', type=int, default=3)
    args = p.parse_args()

    docs = {}
    for fname in sorted(os.listdir(args.processed)):
        if fname.endswith('.txt'):
            with open(os.path.join(args.processed, fname), 'r', encoding='utf-8') as f:
                docs[fname] = f.read()

    res = rank_query(args.query, docs, top_k=args.k)
    for doc, score in res:
        print(doc, score)
