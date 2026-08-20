"""Phase 2: Fast BM25 benchmark using numpy vectorization."""
import json, re, sys, time, unicodedata, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CORPUS_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "corpus.jsonl"
QUERIES_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "queries.jsonl"
QRELS_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "qrels.jsonl"
METADATA_DIR = BASE_DIR / "data" / "production" / "metadata"
ALL_LANGUAGES = ["eng","asm","ben","guj","hin","kan","mal","mar","nep","ori","pan","san","tam","urd"]

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def tokenize_naive(text):
    if not text: return []
    return [w for w in re.split(r"\W+", text.lower()) if w]

def tokenize_nfkc(text):
    if not text: return []
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    return [re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t).lower()
            for t in tokens if re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t)]

class VectorBM25:
    """BM25 with precomputed score vectors for fast per-document scoring."""
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.term_doc_matrix = None  # sparse: term_idx -> [(doc_idx, tf)]
        self.doc_lengths = None
        self.idf = None
        self.passage_ids = None
        self.passage_langs = None
        self.passage_texts = None
        self.term_to_idx = {}
        self.avg_dl = 0

    def build(self, corpus, tok_fn):
        # Build vocabulary
        df = Counter()
        doc_tokens = []
        self.passage_ids = []
        self.passage_langs = []
        self.passage_texts = []

        for r in corpus:
            tokens = tok_fn(r.get("normalized_text", r["text"]))
            self.passage_ids.append(r["passage_id"])
            self.passage_langs.append(r["language"])
            self.passage_texts.append(r["text"])
            doc_tokens.append(Counter(tokens))
            df.update(set(tokens))

        N = len(corpus)
        self.doc_lengths = np.array([sum(c.values()) for c in doc_tokens])
        self.avg_dl = self.doc_lengths.mean() if len(self.doc_lengths) > 0 else 1

        # Vocabulary mapping
        self.term_to_idx = {w: i for i, w in enumerate(sorted(df.keys()))}
        V = len(self.term_to_idx)

        # IDF vector
        self.idf = np.zeros(V)
        for w, count in df.items():
            self.idf[self.term_to_idx[w]] = math.log(1 + (N - count + 0.5) / (count + 0.5))

        # Build inverted index as dict
        self.inv = defaultdict(list)
        for doc_idx, tc in enumerate(doc_tokens):
            for tok, tf in tc.items():
                self.inv[self.term_to_idx[tok]].append((doc_idx, tf))

        # Precompute doc length denominator
        self.dlt = self.k1 * (1 - self.b + self.b * self.doc_lengths / self.avg_dl)

    def search(self, query, lang, tok_fn, top_k=10):
        tokens = tok_fn(query)
        if not tokens: return []

        scores = np.zeros(len(self.passage_ids))
        kp1 = self.k1 + 1

        for tok in tokens:
            if tok not in self.term_to_idx: continue
            tid = self.term_to_idx[tok]
            idf = self.idf[tid]
            for doc_idx, tf in self.inv.get(tid, []):
                if self.passage_langs[doc_idx] != lang: continue
                scores[doc_idx] += idf * kp1 * tf / (tf + self.dlt[doc_idx])

        # Get top-k
        if scores.sum() == 0: return []
        top_idx = np.argpartition(scores, -min(top_k, (scores > 0).sum()))[-top_k:]
        top_idx = top_idx[scores[top_idx] > 0]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        return [(self.passage_ids[i], float(scores[i])) for i in top_idx]

print("="*80)
print("PHASE 2: TOKENIZATION + BM25 BENCHMARK")
print("="*80)

corpus = load_jsonl(CORPUS_FILE)
queries = load_jsonl(QUERIES_FILE)
qrels = load_jsonl(QRELS_FILE)
qrel_map = defaultdict(set)
for r in qrels:
    if r["relevance"] == 1: qrel_map[r["query_id"]].add(r["passage_id"])

print(f"Loaded: {len(corpus):,} passages, {len(queries):,} queries")

# Tokenization stats
print("\n--- TOKENIZATION STATS ---")
for name, fn in [("naive", tokenize_naive), ("nfkc", tokenize_nfkc)]:
    all_t = []
    for r in corpus:
        all_t.extend(fn(r["text"]))
    print(f"  [{name}] total_tokens={len(all_t):,}, vocab={len(set(all_t)):,}, avg={len(all_t)/len(corpus):.1f}")

# Build indexes
print("\n--- BUILDING INDEXES ---")
bm25_n = VectorBM25()
t0=time.time(); bm25_n.build(corpus, tokenize_naive); print(f"  Naive: {time.time()-t0:.2f}s, V={len(bm25_n.term_to_idx):,}")

nfkc_corpus = [{**r, "normalized_text": re.sub(r"\s+"," ",unicodedata.normalize("NFKC",r["text"])).strip()} for r in corpus]
bm25_k = VectorBM25()
t0=time.time(); bm25_k.build(nfkc_corpus, tokenize_nfkc); print(f"  NFKC: {time.time()-t0:.2f}s, V={len(bm25_k.term_to_idx):,}")

# Evaluate
np.random.seed(42)
sample_idx = np.random.choice(len(queries), 500, replace=False)
sample_q = [queries[i] for i in sample_idx]

pid_lang = {r["passage_id"]: r["language"] for r in corpus}

def evaluate(engine, tok_fn, qs, label):
    r5,r10,mrr,sl10,cl10 = [],[],[],[],[]
    for q in qs:
        rel = qrel_map.get(q["query_id"], set())
        if not rel: continue
        hits = engine.search(q["text"], q["language"], tok_fn, 10)
        hids = [p for p,_ in hits]
        s5,s10 = set(hids[:5]),set(hids[:10])
        r5.append(len(rel&s5)/len(rel))
        r10.append(len(rel&s10)/len(rel))
        m=0
        for rank,p in enumerate(hids[:10],1):
            if p in rel: m=1/rank; break
        mrr.append(m)
        sl={p for p in rel if pid_lang.get(p)==q["language"]}
        cl=rel-sl
        if sl: sl10.append(len(sl&s10)/len(sl))
        if cl: cl10.append(len(cl&s10)/len(cl))
    res = {"R@5":np.mean(r5),"R@10":np.mean(r10),"MRR@10":np.mean(mrr),
           "SL_R@10":np.mean(sl10) if sl10 else 0, "CL_R@10":np.mean(cl10) if cl10 else 0}
    print(f"  [{label}] R@5={res['R@5']:.4f} R@10={res['R@10']:.4f} MRR={res['MRR@10']:.4f} SL={res['SL_R@10']:.4f} CL={res['CL_R@10']:.4f}")
    return res

print("\n--- RETRIEVAL QUALITY (500 queries) ---")
naive_r = evaluate(bm25_n, tokenize_naive, sample_q, "Naive")
nfkc_r = evaluate(bm25_k, tokenize_nfkc, sample_q, "NFKC")

# Per-language
print("\n--- PER-LANGUAGE R@10 ---")
def eval_pl(engine, tok_fn, qs):
    lr = defaultdict(list)
    for q in qs:
        rel = qrel_map.get(q["query_id"], set())
        if not rel: continue
        hits = engine.search(q["text"], q["language"], tok_fn, 10)
        hids = set(p for p,_ in hits[:10])
        lr[q["language"]].append(len(rel&hids)/len(rel))
    for l in ALL_LANGUAGES:
        v = lr.get(l,[])
        if v: print(f"  {l:>4}: {np.mean(v):.4f} (n={len(v)})")
    return {l: float(np.mean(v)) if v else 0 for l,v in lr.items()}

naive_pl = eval_pl(bm25_n, tokenize_naive, sample_q)
nfkc_pl = eval_pl(bm25_k, tokenize_nfkc, sample_q)

# Latency
print("\n--- LATENCY (200 queries) ---")
def bench(engine, tok_fn, qs, n=200):
    lats = []
    for q in qs[:n]:
        t0=time.time()
        engine.search(q["text"], q["language"], tok_fn, 10)
        lats.append((time.time()-t0)*1000)
    a=np.array(lats)
    r = {"min":float(np.min(a)),"mean":float(np.mean(a)),"p50":float(np.median(a)),
         "p95":float(np.percentile(a,95)),"p99":float(np.percentile(a,99))}
    return r

naive_lat = bench(bm25_n, tokenize_naive, queries)
nfkc_lat = bench(bm25_k, tokenize_nfkc, queries)
print(f"  Naive: p50={naive_lat['p50']:.2f}ms p95={naive_lat['p95']:.2f}ms p99={naive_lat['p99']:.2f}ms")
print(f"  NFKC:  p50={nfkc_lat['p50']:.2f}ms p95={nfkc_lat['p95']:.2f}ms p99={nfkc_lat['p99']:.2f}ms")

# Corpus candidates
print("\n--- CORPUS CANDIDATES ---")
relevant_pids = set(r["passage_id"] for r in qrels if r["relevance"]==1)

seen=set(); cand_b=[]
for r in corpus:
    n=re.sub(r"\s+"," ",unicodedata.normalize("NFKC",r["text"])).lower().strip()
    if n not in seen: seen.add(n); cand_b.append(r)

seen2=set(); cand_c=[]
for r in corpus:
    n=re.sub(r"\s+"," ",unicodedata.normalize("NFKC",r["text"])).lower().strip()
    if len(n)>=20 and n not in seen2: seen2.add(n); cand_c.append(r)

seen3=set(); cand_e=[]
for r in corpus:
    n=re.sub(r"\s+"," ",unicodedata.normalize("NFKC",r["text"])).lower().strip()
    rel=r["passage_id"] in relevant_pids
    if not rel and len(n)<20: continue
    if not rel and n in seen3: continue
    seen3.add(n)
    cand_e.append({"passage_id":r["passage_id"],"document_id":r["canonical_query_id"],
                    "language":r["language"],"text":r["text"],"normalized_text":n,"is_relevant":rel})

print(f"  A (Full):      {len(corpus):>8,}")
print(f"  B (Dedup):     {len(cand_b):>8,} (-{len(corpus)-len(cand_b):,})")
print(f"  C (Compact):   {len(cand_c):>8,} (-{len(corpus)-len(cand_c):,})")
print(f"  E (Optimized): {len(cand_e):>8,} (-{len(corpus)-len(cand_e):,})")

cand_results = {}
for name, cand in [("B",cand_b),("C",cand_c),("E",cand_e)]:
    print(f"\n  --- Candidate {name} ({len(cand):,}) ---")
    eng = VectorBM25()
    t0=time.time(); eng.build(cand, tokenize_nfkc); bt=time.time()-t0
    q = evaluate(eng, tokenize_nfkc, sample_q, f"Cand-{name}")
    l = bench(eng, tokenize_nfkc, queries, 200)
    print(f"    build={bt:.2f}s p50={l['p50']:.2f}ms p95={l['p95']:.2f}ms")
    cand_results[name] = {"size":len(cand),"build_s":bt,"quality":q,"latency":l}

# Save
METADATA_DIR.mkdir(parents=True, exist_ok=True)
def ser(o):
    if isinstance(o,dict): return {str(k):ser(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [ser(x) for x in o]
    if isinstance(o,(np.integer,)): return int(o)
    if isinstance(o,(np.floating,)): return float(o)
    return o

results = {
    "tokenization": {"naive": naive_r, "nfkc": nfkc_r},
    "per_language_naive": naive_pl, "per_language_nfkc": nfkc_pl,
    "latency": {"naive": naive_lat, "nfkc": nfkc_lat},
    "candidates": cand_results,
}
with open(METADATA_DIR/"benchmark_results.json","w",encoding="utf-8") as f:
    json.dump(ser(results), f, indent=2, ensure_ascii=False)

print(f"\n{'='*80}")
print("SUMMARY")
print(f"{'='*80}")
print(f"  Tokenization: Naive R@10={naive_r['R@10']:.4f} vs NFKC R@10={nfkc_r['R@10']:.4f}")
print(f"  Naive p50={naive_lat['p50']:.2f}ms vs NFKC p50={nfkc_lat['p50']:.2f}ms")
for n in ["B","C","E"]:
    c=cand_results[n]
    print(f"  Cand-{n}: {c['size']:>8,} R@10={c['quality']['R@10']:.4f} p50={c['latency']['p50']:.2f}ms")
print(f"  Saved: {METADATA_DIR/'benchmark_results.json'}")
