ALFIAN RIFQY KURNIAWAN / A11.2023.15279

1. Deskripsi Proyek

Project ini merupakan implementasi mini Search Engine yang mencakup seluruh komponen inti STKI:
    a. Document preprocessing
    b. Boolean Retrieval
    c. Vector Space Model (TF–IDF + Cosine Similarity)
    d. BM25 Ranking (opsional bonus)
    e. Evaluation metrics (Precision@K, MAP, nDCG)
    f. Demo GUI menggunakan Streamlit
Project dibangun sesuai ketentuan UTS STKI (Soal 01–05).

2. Struktur Folder
STKI_UTS_A11.2023.15279/
│
├── data/
│   ├── raw/          # Dokumen mentah .txt
│   └── processed/    # Hasil preprocessing
│
├── src/
│   ├── preprocess.py       # Tahapan preprocessing lengkap
│   ├── boolean_ir.py       # Inverted index, boolean query parsing
│   ├── vsm_ir.py           # TF-IDF + Cosine Similarity
│   ├── bm25.py             # BM25 ranking
│   └── eval.py             # Precision@K, MAP, nDCG
│
├── app/
│   └── streamlit_app.py   
│
├── notebooks/
│   └── UTS_STKI.ipynb      
│
├── reports/
│   ├── preprocess_log.json
│   ├── compare_plot.png
│   └── laporan.pdf          
│
└── requirements.txt
└── ESAI Konsep STKI & Perkembangan.txt

3. Asumsi Sistem
| Komponen     | Asumsi                           |
| ------------ | -------------------------------- |
| Python       | 3.13.2                           |
| OS           | Windows                          |
| Library      | Ada pada `requirements.txt`      |
| Model bahasa | Korpus kecil (20 dokumen .txt)   |
| Pengguna     | Menggunakan terminal & streamlit |

4. Cara Instalasi

--Step 1 Clone Project-- 
git clone <repo>
cd stki-uts-<nim>-<nama>

--Step 2 Buat Virtual Environment--
python -m venv venv
venv\Scripts\activate

--Step 3 Install Dependencies--
pip install -r requirements.txt

--Step 4 Download Resource NLTK  (sekali)--
python
>>> import nltk
>>> nltk.download('punkt')
>>> nltk.download('stopwords')

5. Cara Menjalankan Sistem
A. Preprocessing (CLI) : python -m src.preprocess --input data/raw --output data/processed --log reports/preprocess_log.json
B. Boolean Retrieval (CLI) : python -m src.boolean_ir --processed data/processed --query "   "
C. VSM Ranking (CLI) : python -m src.vsm_ir --processed data/processed --query "   " --k 3
D. Menjalankan Search Engine via Streamlit (GUI) : streamlit run .\app\streamlit_app.py



