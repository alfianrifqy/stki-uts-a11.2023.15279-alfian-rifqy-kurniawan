import streamlit as st
import os
import sys

# Menambahkan path folder utama agar modul di folder src dapat di-import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import modul IR utama
from src import preprocess as pre
from src import boolean_ir as brink
from src import vsm_ir as vsm
from src import bm25 as bm
from src import eval as ev
from PIL import Image

# Konfigurasi tampilan halaman Streamlit
st.set_page_config(page_title='Mini STKI Project', layout='wide')
st.title('Mini Search Engine — STKI')

# Mendapatkan path root project untuk akses folder data dan reports
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# ======================
#       SIDEBAR
# ======================
st.sidebar.header('Actions')

# Tombol untuk menjalankan preprocessing
if st.sidebar.button('Run Preprocessing'):
    st.sidebar.info('Preprocessing started...')

    # Memanggil proses pembersihan dokumen raw → processed
    log = pre.process_corpus(
        os.path.join(BASE, 'data', 'raw'),
        os.path.join(BASE, 'data', 'processed'),
        os.path.join(BASE, 'reports', 'preprocess_log.json')
    )

    # Menampilkan jumlah dokumen yang berhasil diproses
    st.sidebar.success(f'Processed {len(log)} documents. See reports/preprocess_log.json')

# Pilihan model IR yang digunakan
model = st.sidebar.selectbox('Model', ['vsm', 'bm25', 'boolean'])

# Jumlah hasil (top-k) yang ditampilkan
k = st.sidebar.slider('Top k', 1, 10, 3)

# Input query pencarian
q = st.text_input('Enter your query', '')

# Menu evaluasi IR menggunakan gold standard
st.sidebar.header('Evaluation (optional)')
use_gold = st.sidebar.checkbox('Use gold set for evaluation')

# Input gold standard (dokumen relevan)
gold_input = st.sidebar.text_area('Gold doc ids (comma-separated)', '.txt')


# ======================
#      SEARCH BUTTON
# ======================
if st.button('Search'):

    processed_dir = os.path.join(BASE, 'data', 'processed')
    docs = {}

    # Validasi: pastikan dokumen sudah diproses
    if not os.path.exists(processed_dir) or not os.listdir(processed_dir):
        st.warning('No processed documents found. Run preprocessing first.')
    else:
        # Memuat semua dokumen hasil preprocessing
        for fname in sorted(os.listdir(processed_dir)):
            if fname.endswith('.txt'):
                with open(os.path.join(processed_dir, fname), 'r', encoding='utf-8') as f:
                    docs[fname] = f.read()

        ranked = []  # wadah hasil ranking pencarian

        # ======================
        #     BOOLEAN MODEL
        # ======================
        if model == 'boolean':

            # Membangun inverted index dari dokumen
            inv = brink.build_inverted_index(docs)

            # Pencarian Boolean: AND, OR, NOT
            res = brink.boolean_query(q, inv, list(docs.keys()))

            # Boolean tidak memiliki skor, jadi skor = None
            ranked = [(d, None) for d in res]

            st.subheader(f"Boolean Result ({len(ranked)} docs)")

            # Menampilkan dokumen hasil retrieval
            if ranked:
                for d, _ in ranked:
                    st.markdown(f"### {d}")

                    # Menampilkan snippet dari dokumen raw
                    with open(os.path.join(BASE, 'data', 'raw', d), 'r', encoding='utf-8') as f:
                        content = f.read()

                    snippet = content[:300] + ('...' if len(content) > 300 else '')
                    st.text_area(f"Isi {d}", snippet, height=150)

            else:
                st.info("Tidak ada dokumen yang cocok dengan query Boolean.")


        # ======================
        #        BM25 MODEL
        # ======================
        elif model == 'bm25':

            # BM25 membutuhkan konstruksi index + IDF + average document length
            engine = bm.BM25(docs)

            # Menghasilkan daftar dokumen berdasarkan skor BM25
            ranked = engine.rank(q, top_k=k)

            st.subheader(f"BM25 Top-{k} Results")

            # Menampilkan dokumen + skor BM25
            for d, s in ranked:
                st.markdown(f"### {d} — Skor: `{round(s,4)}`")

                with open(os.path.join(BASE, 'data', 'raw', d), 'r', encoding='utf-8') as f:
                    content = f.read()

                snippet = content[:300] + ('...' if len(content) > 300 else '')
                st.text_area(f"Isi {d}", snippet, height=150)


        # ======================
        #       VSM (TF-IDF)
        # ======================
        elif model == 'vsm':

            # Ranking menggunakan cosine similarity pada TF-IDF
            ranked = vsm.rank_query(q, docs, top_k=k)

            st.subheader(f"VSM (TF-IDF) Top-{k} Results")

            # Menampilkan dokumen + skor cosine similarity
            for d, s in ranked:
                st.markdown(f"### {d} — Skor: `{round(s,4)}`")

                with open(os.path.join(BASE, 'data', 'raw', d), 'r', encoding='utf-8') as f:
                    content = f.read()

                snippet = content[:300] + ('...' if len(content) > 300 else '')
                st.text_area(f"Isi {d}", snippet, height=150)


        # ======================
        #     EVALUASI IR
        # ======================
        if use_gold and ranked:

            # Parsing gold doc IDs
            gold = [g.strip() for g in gold_input.split(',') if g.strip()]

            # Hanya mengambil daftar nama dokumen tanpa skor
            ranked_list = [d for d, _ in ranked]

            # Precision@k → seberapa benar hasil teratas
            prec = ev.precision_at_k(ranked_list, set(gold), k)

            # nDCG@k → memperhitungkan urutan & graded relevance
            ndcg = ev.ndcg_at_k(ranked_list, set(gold), k)

            st.markdown('---')
            st.markdown('### Evaluation Metrics')
            st.write(f'Precision@{k} = **{prec:.3f}**')
            st.write(f'nDCG@{k} = **{ndcg:.3f}**')

# Footer di sidebar
st.sidebar.markdown('---')
st.sidebar.markdown('Project by **Alfian Rifqy Kurniawan** — Mini IR System')
