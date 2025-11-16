import math

# ================================================================
#   PRECISION @ K
# ================================================================
def precision_at_k(ranked_list, gold_set, k):
    """
    Menghitung Precision@k.
    
    Parameter:
        ranked_list : daftar dokumen hasil ranking sistem IR
        gold_set    : himpunan dokumen relevan (ground truth)
        k           : jumlah dokumen teratas yang dievaluasi
    
    Rumus:
        P@k = (# dokumen relevan di top-k) / k
    """
    topk = ranked_list[:k]
    relevant = sum(1 for d in topk if d in gold_set)
    return relevant / k


# ================================================================
#   AVERAGE PRECISION (AP)
# ================================================================
def average_precision(ranked_list, gold_set, k=None):
    """
    Menghitung Average Precision (AP).

    Prinsip:
        - Precision dihitung setiap kali ditemukan dokumen relevan.
        - AP adalah rata-rata precision pada seluruh titik relevan.

    Parameter:
        ranked_list : daftar dokumen hasil ranking
        gold_set    : himpunan dokumen relevan
        k           : batas evaluasi, default = semua dokumen

    Rumus:
        AP = (1/|R|) * Σ Precision@i (untuk seluruh i di mana dokumen relevan muncul)
    """
    if k is None:
        k = len(ranked_list)

    hits = 0
    sum_prec = 0.0

    for i in range(min(k, len(ranked_list))):
        if ranked_list[i] in gold_set:
            hits += 1
            sum_prec += hits / (i + 1)

    return sum_prec / len(gold_set) if len(gold_set) > 0 else 0.0


# ================================================================
#   MEAN AVERAGE PRECISION (MAP)
# ================================================================
def map_at_k(list_of_ranked_lists, list_of_gold_sets, k=None):
    """
    Menghitung Mean Average Precision (MAP).

    Parameter:
        list_of_ranked_lists : list dari ranked_list untuk banyak query
        list_of_gold_sets    : list dari gold_set untuk banyak query
        k                    : batas top-k evaluasi

    Rumus:
        MAP = (1/Q) * Σ AP(q)
    """
    ap_sum = 0.0
    n = len(list_of_ranked_lists)

    for ranked, gold in zip(list_of_ranked_lists, list_of_gold_sets):
        ap_sum += average_precision(ranked, gold, k)

    return ap_sum / n if n > 0 else 0.0


# ================================================================
#   DISCOUNTED CUMULATIVE GAIN (DCG)
# ================================================================
def dcg(relevances):
    """
    Menghitung DCG dari daftar relevansi biner (0/1).
    Rumus DCG:
        DCG = rel1 + Σ (rel_i / log2(i))
    """
    dcg_val = relevances[0]

    for i, rel in enumerate(relevances[1:], start=2):
        dcg_val += rel / math.log2(i)

    return dcg_val


# ================================================================
#   NDCG @ K
# ================================================================
def ndcg_at_k(ranked_list, gold_set, k):
    """
    Menghitung Normalized DCG (nDCG) top-k.

    Relevansi:
        - 1 jika dokumen relevan
        - 0 jika tidak relevan

    Rumus:
        nDCG = DCG / IDCG
    """
    relevances = [1 if d in gold_set else 0 for d in ranked_list[:k]]

    # Ideal DCG: semua relevan duluan
    ideal = sorted(relevances, reverse=True)
    idcg = dcg(ideal) if ideal else 0.0

    if idcg == 0:
        return 0.0

    return dcg(relevances) / idcg
