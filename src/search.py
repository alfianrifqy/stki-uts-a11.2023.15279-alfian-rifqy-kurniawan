import argparse, os
from src import preprocess as pre
from src import boolean_ir as brink
from src import vsm_ir as vsm
from src import bm25 as bm

# ================================================================
#   LOAD PROCESSED DOCUMENTS
# ================================================================
def load_processed(path):
    """
    Membaca seluruh dokumen yang sudah dipreprocessing
    dari folder data/processed/ menjadi dictionary:

        { 'doc1.txt' : "token token token", ... }

    Dokumentasi ini sangat penting karena seluruh model IR
    (Boolean, VSM, BM25) bekerja pada dokumen hasil preprocessing.
    """
    docs = {}
    for fname in sorted(os.listdir(path)):
        if fname.endswith('.txt'):
            with open(os.path.join(path, fname), 'r', encoding='utf-8') as f:
                docs[fname] = f.read()
    return docs


# ================================================================
#   MAIN EXECUTION LOGIC (CLI MODE)
# ================================================================
def main():
    """
    CLI (Command Line Interface) untuk menjalankan pencarian IR.
    Mendukung 3 model:
        1. Boolean Model
        2. Vector Space Model (TF-IDF)
        3. BM25 Ranking

    Contoh penggunaan:
        python search_cli.py --model vsm --query "sistem informasi"
        python search_cli.py --model bm25 --query "pencarian data" --k 5
        python search_cli.py --model boolean --query "data AND sistem"
    """

    # ------------------------------------------
    # Argument parser untuk CLI
    # ------------------------------------------
    p = argparse.ArgumentParser(description="Mini Search Engine CLI (Boolean, VSM, BM25)")
    p.add_argument('--model', choices=['boolean','vsm','bm25'], default='vsm',
                   help='Model pencarian yang digunakan.')
    p.add_argument('--k', type=int, default=3,
                   help='Jumlah dokumen top-k yang ditampilkan (khusus VSM/BM25).')
    p.add_argument('--query', required=True,
                   help='Query pencarian.')
    p.add_argument('--processed', default='data/processed',
                   help='Folder lokasi dokumen yang sudah dipreprocessing.')

    args = p.parse_args()

    # ------------------------------------------
    # Muat dokumen hasil preprocessing
    # ------------------------------------------
    docs = load_processed(args.processed)

    # ------------------------------------------
    # PEMILIHAN MODEL RETRIEVAL
    # ------------------------------------------

    # ========== 1. BOOLEAN MODEL ==========
    if args.model == 'boolean':
        # Membuat inverted index terlebih dahulu
        inv = brink.build_inverted_index(docs)

        # Menjalankan Boolean Query Processor
        res = brink.boolean_query(args.query, inv, list(docs.keys()))
        print('Boolean result:', res)

    # ========== 2. BM25 RANKING ==========
    elif args.model == 'bm25':
        engine = bm.BM25(docs)
        ranked = engine.rank(args.query, top_k=args.k)

        print('\nBM25 top-{}:'.format(args.k))
        for d, s in ranked:
            print(d, round(s, 4))

    # ========== 3. VSM (TF-IDF) ==========
    else:
        ranked = vsm.rank_query(args.query, docs, top_k=args.k)

        print('\nVSM top-{}:'.format(args.k))
        for d, s in ranked:
            print(d, round(s, 4))


# ================================================================
#   ENTRY POINT
# ================================================================
if __name__ == '__main__':
    main()
