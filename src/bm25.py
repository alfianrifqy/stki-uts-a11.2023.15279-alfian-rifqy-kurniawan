import math
from collections import defaultdict

class BM25:
    """
    Implementasi BM25 (Best Match 25), salah satu algoritma ranking
    paling populer dalam Information Retrieval.

    BM25 memberikan skor relevansi berdasarkan:
    - Frekuensi kemunculan term dalam dokumen (TF)
    - Document Frequency (DF)
    - Panjang dokumen dibandingkan dengan panjang rata-rata corpus
    - Parameter k1 dan b yang mengontrol pembobotan BM25

    Dokumen yang digunakan harus berupa dictionary:
        { "doc1.txt": "teks hasil preprocessing", ... }
    Semua teks diasumsikan sudah diproses (tokenisasi, stopword removal, dll).
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        """
        Inisialisasi BM25.

        Parameter:
        - docs: dict (doc_id -> string tokenized)
        - k1: smoothing untuk TF (default 1.5)
        - b: panjang dokumen normalization (default 0.75)

        Atribut internal:
        - N: jumlah total dokumen dalam corpus
        - avgdl: panjang dokumen rata-rata
        - doc_len: panjang setiap dokumen
        - freqs: frekuensi term pada tiap dokumen
        - df: document frequency (berapa dokumen mengandung suatu term)
        """
        self.docs = docs
        self.N = len(docs)
        self.avgdl = 0.0

        # Parameter BM25
        self.k1 = k1
        self.b = b

        # Penyimpanan struktur index sederhana BM25
        self.doc_len = {}   # panjang setiap dokumen
        self.freqs = {}     # tf per dokumen
        self.df = defaultdict(int)  # document frequency

        # proses indexing awal
        self._initialize()

    # ---------------------------------------
    # MEMBANGUN FREKUENSI, DF, DAN AVG DL
    # ---------------------------------------

    def _initialize(self):
        """
        Membaca seluruh dokumen dan menghitung:
        - panjang dokumen
        - frekuensi term (tf)
        - document frequency (df)
        - average document length (avgdl)

        Proses ini berjalan satu kali saat BM25 diinisialisasi.
        """
        total_len = 0

        for doc_id, text in self.docs.items():
            tokens = text.split()

            # simpan panjang dokumen
            self.doc_len[doc_id] = len(tokens)
            total_len += len(tokens)

            # hitung frekuensi term di dokumen ini
            freqs = {}
            for t in tokens:
                freqs[t] = freqs.get(t, 0) + 1
            self.freqs[doc_id] = freqs

            # update document frequency
            for t in freqs.keys():
                self.df[t] += 1

        # hitung panjang dokumen rata-rata
        self.avgdl = (total_len / self.N) if self.N > 0 else 0.0

    # ---------------------------------------
    # HITUNG IDF (INVERSE DOCUMENT FREQUENCY)
    # ---------------------------------------

    def idf(self, term):
        """
        Menghitung skor IDF menggunakan rumus Robertson–Sparck Jones:

            idf = log(1 + (N - df + 0.5) / (df + 0.5))

        Rumus ini lebih stabil dan umum dipakai di BM25 dibandingkan IDF klasik.
        """
        n_q = self.df.get(term, 0)   # doc frequency
        return math.log(1 + (self.N - n_q + 0.5) / (n_q + 0.5))

    # ---------------------------------------
    # HITUNG SKOR BM25 UNTUK SATU DOKUMEN
    # ---------------------------------------

    def score(self, query, doc_id):
        """
        Menghitung skor BM25 satu dokumen terhadap query.

        Proses:
        - Untuk setiap term query:
            - cek apakah term ada dalam dokumen
            - hitung TF (f)
            - hitung IDF
            - hitung skor menurut formula BM25

        Rumus utama BM25:
            score += idf * ( (f * (k1 + 1)) / (f + k1 * (1 - b + b * (dl / avgdl))) )

        Parameter:
        - query: string sudah diproses
        - doc_id: id dokumen yang ingin dihitung

        Mengembalikan:
        - nilai float skor relevansi
        """
        s = 0.0
        freqs = self.freqs.get(doc_id, {})
        dl = self.doc_len.get(doc_id, 0)

        for t in query.split():
            # jika dokumen tidak mengandung term, skip
            if t not in freqs:
                continue

            f = freqs[t]           # term frequency
            idf_t = self.idf(t)    # inverse document frequency

            # denominator BM25
            # mengontrol penalti untuk dokumen yang terlalu panjang
            if self.avgdl > 0:
                denom = f + self.k1 * (1 - self.b + self.b * (dl / self.avgdl))
            else:
                denom = f + self.k1

            # rumus skor BM25 tiap term
            s += idf_t * ((f * (self.k1 + 1)) / denom)

        return s

    # ---------------------------------------
    # RANKING DOKUMEN TERBAIK
    # ---------------------------------------

    def rank(self, query, top_k=3):
        """
        Mengembalikan top-k dokumen paling relevan terhadap query.

        Proses:
        - Hitung skor BM25 untuk semua dokumen
        - Urutkan berdasarkan skor (descending)
        - Ambil k hasil teratas

        Output:
        - List berisi tuple (doc_id, score)
        """
        scores = []

        for doc_id in sorted(self.docs.keys()):
            sc = self.score(query, doc_id)
            scores.append((doc_id, sc))

        # urutkan dari skor terbesar ke terkecil
        scores.sort(key=lambda x: x[1], reverse=True)

        return scores[:top_k]
