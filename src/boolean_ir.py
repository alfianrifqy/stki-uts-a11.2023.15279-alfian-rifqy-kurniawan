import os
from collections import defaultdict

# ================================================================
#   BUILDING VOCABULARY
# ================================================================

def build_vocabulary(docs):
    """
    Membangun vocabulary dari seluruh corpus.
    Vocabulary adalah kumpulan unik dari setiap term yang muncul.
    Input:
        docs : dict {doc_id: "token token token ..."}
    Output:
        sorted list vocabulary
    """
    vocab = set()
    for d in docs.values():
        for t in d.split():
            vocab.add(t)
    return sorted(vocab)


# ================================================================
#   BUILDING INCIDENCE MATRIX (Boolean Model Representation)
# ================================================================

def build_incidence_matrix(docs):
    """
    Membangun incidence matrix untuk Boolean retrieval.

    Bentuk matrix:
        baris = term
        kolom = dokumen
        nilai = 1 jika term ada di dokumen, 0 jika tidak

    Digunakan untuk representasi Boolean Model klasik.
    """
    vocab = build_vocabulary(docs)
    idx = {t: i for i, t in enumerate(vocab)}  # mapping term → index baris

    # matrix jumlah_term × jumlah_dokumen
    matrix = [[0] * len(docs) for _ in vocab]
    doc_ids = list(docs.keys())

    for j, doc_id in enumerate(doc_ids):
        terms = docs[doc_id].split()  # token
        for t in set(terms):          # pakai set agar unik
            i = idx[t]
            matrix[i][j] = 1

    return vocab, doc_ids, matrix


# ================================================================
#   INVERTED INDEX (STRUKTUR UTAMA DALAM IR)
# ================================================================

def build_inverted_index(docs):
    """
    Membangun inverted index:
        term → [list dokumen yang mengandung term]

    Ini adalah struktur dasar pencarian IR modern.
    """
    inv = defaultdict(list)
    for doc_id, text in docs.items():
        for t in sorted(set(text.split())):
            inv[t].append(doc_id)
    return dict(inv)


# ================================================================
#   BOOLEAN RETRIEVAL EVALUATION (Precision, Recall, F1)
# ================================================================

def eval_boolean_result(result_set, gold_set):
    """
    Menghitung precision, recall, dan F1 untuk hasil Boolean Retrieval.

    Parameter:
      result_set : dokumen hasil retrieval
      gold_set   : daftar dokumen relevan (gold)

    Output:
      dict berisi precision, recall, f1-score
    """
    result = set(result_set)
    gold = set(gold_set)

    tp = len(result & gold)  # true positive
    prec = tp / len(result) if result else 0.0
    rec = tp / len(gold) if gold else 0.0

    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {'precision': prec, 'recall': rec, 'f1': f1}


# ================================================================
#   TOKENIZER UNTUK BOOLEAN QUERY
#   MENGGUNAKAN SHUNTING-YARD PARSER
# ================================================================

def _tokenize_query(query):
    """
    Memecah query Boolean menjadi token:
    - Term: kata biasa
    - Operator: AND, OR, NOT
    - Parentheses: ( )

    Contoh input:
        "(data AND mining) OR NOT ai"
    Output:
        ['(', 'data', 'AND', 'mining', ')', 'OR', 'NOT', 'ai']
    """
    tokens = []
    i = 0

    while i < len(query):
        c = query[i]

        # abaikan spasi
        if c.isspace():
            i += 1
            continue

        # parentheses
        if c == '(' or c == ')':
            tokens.append(c)
            i += 1
            continue

        # operator Boolean
        if query[i:i+3].upper() == 'NOT' and (i+3 == len(query) or query[i+3].isspace() or query[i+3] in '()'):
            tokens.append('NOT')
            i += 3
            continue

        if query[i:i+3].upper() == 'AND' and (i+3 == len(query) or query[i+3].isspace() or query[i+3] in '()'):
            tokens.append('AND')
            i += 3
            continue

        if query[i:i+2].upper() == 'OR' and (i+2 == len(query) or query[i+2].isspace() or query[i+2] in '()'):
            tokens.append('OR')
            i += 2
            continue

        # Jika bukan operator, maka treat sebagai TERM
        j = i
        while j < len(query) and not query[j].isspace() and query[j] not in '()':
            j += 1

        term = query[i:j]
        tokens.append(term)
        i = j

    return tokens


# ================================================================
#   KONVERSI INFIX → POSTFIX (SHUNTING YARD)
# ================================================================

def _to_postfix(tokens):
    """
    Mengubah token infix menjadi postfix (Reverse Polish Notation) agar
    evaluasi Boolean expression lebih mudah.

    Precedence:
        NOT > AND > OR
    NOT bersifat unary (hanya satu operand).
    """

    prec = {'NOT': 3, 'AND': 2, 'OR': 1}
    output = []
    stack = []

    for tok in tokens:

        if tok == '(':
            stack.append(tok)

        elif tok == ')':
            while stack and stack[-1] != '(':
                output.append(stack.pop())
            if stack and stack[-1] == '(':
                stack.pop()
            else:
                raise ValueError("Parentheses tidak seimbang.")

        elif tok in ('AND', 'OR', 'NOT'):
            # Mengatur precedence operator
            # NOT memiliki right-associativity
            while stack and stack[-1] != '(' and \
                ((prec.get(stack[-1],0) > prec.get(tok,0)) or (prec.get(stack[-1],0) == prec.get(tok,0) and tok != 'NOT')):
                output.append(stack.pop())

            stack.append(tok)

        else:
            # TERM biasa langsung masuk output
            output.append(tok)

    # Ambil sisa operator
    while stack:
        if stack[-1] in ('(', ')'):
            raise ValueError("Parentheses tidak seimbang.")
        output.append(stack.pop())

    return output


# ================================================================
#   EVALUASI EKSPRESI BOOLEAN (POSTFIX)
# ================================================================

def _eval_postfix(postfix, inverted_index, all_docs):
    """
    Mengevaluasi ekspresi Boolean sudah dalam postfix.
    Menggunakan stack:
      - AND  : intersection
      - OR   : union
      - NOT  : complement

    Output berupa set dokumen hasil retrieval.
    """
    stack = []
    all_docs_set = set(all_docs)

    for tok in postfix:

        if tok == 'NOT':
            # unary NOT
            if not stack:
                stack.append(all_docs_set.copy())
            else:
                a = stack.pop()
                stack.append(all_docs_set - a)

        elif tok == 'AND':
            if len(stack) < 2:
                return []
            b = stack.pop()
            a = stack.pop()
            stack.append(a & b)

        elif tok == 'OR':
            if len(stack) < 2:
                return []
            b = stack.pop()
            a = stack.pop()
            stack.append(a | b)

        else:
            # TERM → ambil posting list dari inverted index
            posting = set(inverted_index.get(tok, []))
            stack.append(posting)

    if not stack:
        return set()

    return stack.pop()


# ================================================================
#   MODE PEMANGGILAN UTAMA BOOLEAN QUERY
# ================================================================

def boolean_query(query, inverted_index, all_docs):
    """
    Pipeline lengkap boolean query:
      1. Tokenize query
      2. Convert to postfix
      3. Evaluate postfix
      4. Return document list terurut
    """
    tokens = _tokenize_query(query)
    postfix = _to_postfix(tokens)
    result = _eval_postfix(postfix, inverted_index, all_docs)
    return sorted(list(result)) if result else []


# ================================================================
#   COMMAND LINE MODE (untuk testing langsung)
# ================================================================

if __name__ == '__main__':
    import argparse, json

    p = argparse.ArgumentParser()
    p.add_argument('--processed', default='../data/processed')
    p.add_argument('--query', required=True)
    args = p.parse_args()

    docs = {}

    # Load dokumen hasil preprocessing
    for fname in sorted(os.listdir(args.processed)):
        if fname.endswith('.txt'):
            with open(os.path.join(args.processed, fname), 'r', encoding='utf-8') as f:
                docs[fname] = f.read()

    # Bangun inverted index
    inv = build_inverted_index(docs)
    all_docs = list(docs.keys())

    # Eksekusi query
    res = boolean_query(args.query, inv, all_docs)
    print('Result docs:', res)
