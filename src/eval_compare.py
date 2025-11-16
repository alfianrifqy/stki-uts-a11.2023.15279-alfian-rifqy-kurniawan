import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src import vsm_ir, bm25, eval as ev
import matplotlib.pyplot as plt

def load_processed(path):
    docs = {}
    for fname in sorted(os.listdir(path)):
        if fname.endswith('.txt'):
            with open(os.path.join(path, fname), 'r', encoding='utf-8') as f:
                docs[fname] = f.read()
    return docs

def compare(models, queries, gold_sets, processed='data/processed',
            out_prefix='reports/compare_plot', k=5):
    docs = load_processed(processed)

    results_p = {'vsm': [], 'bm25': []}
    results_ndcg = {'vsm': [], 'bm25': []}
    ranked_lists = {'vsm': [], 'bm25': []}

    for q, gold in zip(queries, gold_sets):
        # ranked doc ids
        v = [d for d,_ in vsm_ir.rank_query(q, docs, top_k=k)]
        b = [d for d,_ in bm25.BM25(docs).rank(q, top_k=k)]

        ranked_lists['vsm'].append(v)
        ranked_lists['bm25'].append(b)

        results_p['vsm'].append(ev.precision_at_k(v, set(gold), k))
        results_p['bm25'].append(ev.precision_at_k(b, set(gold), k))

        results_ndcg['vsm'].append(ev.ndcg_at_k(v, set(gold), k))
        results_ndcg['bm25'].append(ev.ndcg_at_k(b, set(gold), k))

    # print numeric results
    print("Precision@{} per query:".format(k))
    for i, q in enumerate(queries, start=1):
        print(f"Q{i}: '{q}'  VSM={results_p['vsm'][i-1]:.3f}  BM25={results_p['bm25'][i-1]:.3f}")
    print("\n nDCG@{} per query:".format(k))
    for i, q in enumerate(queries, start=1):
        print(f"Q{i}: '{q}'  VSM={results_ndcg['vsm'][i-1]:.3f}  BM25={results_ndcg['bm25'][i-1]:.3f}")

    # ---- Plot Precision@k ----
    plt.figure()
    plt.plot(range(1, len(queries)+1), results_p['vsm'], label='vsm')
    plt.plot(range(1, len(queries)+1), results_p['bm25'], label='bm25')
    plt.xlabel('Query #')
    plt.ylabel('Precision@{}'.format(k))
    plt.title('TF-IDF (VSM) vs BM25: Precision@{}'.format(k))
    plt.legend()
    out = f"{out_prefix}.png"
    plt.savefig(out)
    print('Saved comparison plot to', out)

    # ---- Plot nDCG@k ----
    plt.figure()
    plt.plot(range(1, len(queries)+1), results_ndcg['vsm'], label='vsm')
    plt.plot(range(1, len(queries)+1), results_ndcg['bm25'], label='bm25')
    plt.xlabel('Query #')
    plt.ylabel('nDCG@{}'.format(k))
    plt.title('TF-IDF (VSM) vs BM25: nDCG@{}'.format(k))
    plt.legend()
    out_ndcg = f"{out_prefix}_ndcg.png"
    plt.savefig(out_ndcg)
    print('Saved nDCG comparison plot to', out_ndcg)

    # save numeric report (json)
    try:
        import json
        report = {
            'queries': queries,
            'k': k,
            'precision': results_p,
            'ndcg': results_ndcg,
            'ranked': ranked_lists
        }
        with open(f"{out_prefix}_report.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print('Saved numeric report to', f'{out_prefix}_report.json')
    except Exception as e:
        print('Warning: could not save json report:', e)

    return results_p, results_ndcg, ranked_lists

if __name__ == '__main__':
    # contoh query/gold set (sesuaikan dengan file di data/processed)
    queries = [
        'bisnis kembang pesat',
        'anak muda di indonesia',
        'genre yang berkualitas',
        'kuliner lokal khas'
    ]
    gold_sets = [
        ['Bisnis Online.txt'],
        ['Ekonomi Kreatif.txt'],
        ['Film Nasional.txt'],
        ['Kuliner Tradisional.txt']
    ]

    # jalankan dengan k = 4
    compare(['vsm','bm25'], queries, gold_sets, k=4)
