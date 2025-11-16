import os, sys
from src import preprocess as pre
from src import boolean_ir as brink
from src import vsm_ir as vsm

# BASE adalah path utama dari proyek.
# Digunakan agar semua akses ke folder data/ dan reports/ tetap konsisten
# meskipun program dijalankan dari direktori yang berbeda.
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

def run_preprocess():
    """
    Menjalankan seluruh proses preprocessing dokumen.
    Tahapan yang dilakukan oleh preprocess.py:
    - case folding
    - tokenisasi
    - stopword removal
    - stemming
    - normalisasi teks
    Output disimpan ke folder data/processed dan log tercatat pada reports/.
    """
    print('Running preprocessing...')
    log = pre.process_corpus(
        os.path.join(BASE,'data','raw'),
        os.path.join(BASE,'data','processed'),
        os.path.join(BASE,'reports','preprocess_log.json')
    )
    print('Done. Processed {} files.'.format(len(log)))


def interactive():
    """
    Antarmuka CLI (Command Line Interface) sederhana untuk mencoba sistem IR.
    Fungsinya:
    1. Jalankan preprocessing terlebih dahulu.
    2. Memuat dokumen hasil preprocessing.
    3. Meminta user memasukkan query.
    4. User memilih model pencarian: Boolean atau VSM (TF-IDF).
    5. Menampilkan hasil pencarian.
    """

    # Jalankan preprocessing sebelum retrieval.
    run_preprocess()

    # Memuat dokumen hasil preprocessing
    docs = {}
    for fname in sorted(os.listdir(os.path.join(BASE,'data','processed'))):
        if fname.endswith('.txt'):
            with open(os.path.join(BASE,'data','processed', fname), 'r', encoding='utf-8') as f:
                docs[fname] = f.read()

    print('\nMini IR Interface (type "exit" to quit)')

    # Loop interaktif untuk menerima query dari pengguna
    while True:
        q = input('\nQuery> ').strip()
        if not q or q.lower()=='exit':
            break

        # Pemilihan model — default adalah VSM
        model = input('Model (boolean/vsm) [vsm]> ').strip() or 'vsm'

        if model == 'boolean':
            # Bangun inverted index dari dokumen
            inv = brink.build_inverted_index(docs)

            # Jalankan pencarian Boolean
            res = brink.boolean_query(q, inv, list(docs.keys()))
            print('Result:', res)

        else:
            # VSM ranking menggunakan TF-IDF + cosine similarity
            res = vsm.rank_query(q, docs, top_k=3)
            for d, s in res:
                print(d, round(s, 4))


if __name__ == '__main__':
    # Menjalankan interface interaktif jika file dipanggil langsung
    interactive()
