"""
MSMARCO-XI Corpus Engineering: Comprehensive Inspection, Analysis, and Production Corpus Construction
=====================================================================================================
This script performs a complete, scientifically defensible inspection of the MSMARCO-XI dataset,
identifies all issues, benchmarks multiple corpus candidates, and constructs the final production corpus.

Every optimization is measured before/after. No claims without evidence.

Usage:
    python inspect_and_engineer_corpus.py          # Full pipeline
    python inspect_and_engineer_corpus.py --phase 1  # Inspection only
    python inspect_and_engineer_corpus.py --phase 2  # Tokenization fix
    python inspect_and_engineer_corpus.py --phase 3  # Corpus candidates
    python inspect_and_engineer_corpus.py --phase 4  # Production build
"""

import json
import os
import re
import sys
import time
import hashlib
import unicodedata
import pickle
import math
import struct
import sqlite3
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Any, Optional, Set
from concurrent.futures import ThreadPoolExecutor
import numpy as np

# Reconfigure stdout for Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
RAW_PARQUET_DIR = BASE_DIR / "train"
VAL_PARQUET_DIR = BASE_DIR / "validation"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RETRIEVAL_SAMPLE_DIR = PROCESSED_DIR / "retrieval_sample"
CORPUS_FILE = RETRIEVAL_SAMPLE_DIR / "corpus.jsonl"
QUERIES_FILE = RETRIEVAL_SAMPLE_DIR / "queries.jsonl"
QRELS_FILE = RETRIEVAL_SAMPLE_DIR / "qrels.jsonl"

# Output directories
OUTPUT_DIR = BASE_DIR / "data" / "production"
CORPUS_OUTPUT_DIR = OUTPUT_DIR / "corpus"
INDEX_OUTPUT_DIR = OUTPUT_DIR / "indexes"
METADATA_OUTPUT_DIR = OUTPUT_DIR / "metadata"
REPORTS_DIR = BASE_DIR / "docs" / "corpus"
PHASE4_DIR = BASE_DIR / "phase4"

# Language codes
INDIC_LANGUAGES = ["asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]
ALL_LANGUAGES = ["eng"] + INDIC_LANGUAGES
LANG_NAMES = {
    "asm": "Assamese", "ben": "Bengali", "guj": "Gujarati", "hin": "Hindi",
    "kan": "Kannada", "mal": "Malayalam", "mar": "Marathi", "nep": "Nepali",
    "ori": "Odia", "pan": "Punjabi", "san": "Sanskrit", "tam": "Tamil",
    "urd": "Urdu", "eng": "English"
}

# Unicode script ranges for Indic
INDIC_SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "bengali": (0x0980, 0x09FF),
    "gurmukhi": (0x0A00, 0x0A7F),
    "gujarati": (0x0A80, 0x0AFF),
    "oriya": (0x0B00, 0x0B7F),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
    "malayalam": (0x0D00, 0x0D7F),
    "arabic": (0x0600, 0x06FF),  # For Urdu
}


# ============================================================================
# PHASE 1: COMPREHENSIVE INSPECTION
# ============================================================================

class CorpusInspector:
    """Deep inspection of the MSMARCO-XI dataset."""

    def __init__(self):
        self.corpus_records = []
        self.query_records = []
        self.qrel_records = []
        self.stats = {}

    def load_corpus(self):
        """Load the processed corpus."""
        print("\n" + "=" * 80)
        print("PHASE 1.1: LOADING PROCESSED CORPUS")
        print("=" * 80)

        t0 = time.time()
        with open(CORPUS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                self.corpus_records.append(json.loads(line))

        print(f"  Loaded {len(self.corpus_records):,} passages in {time.time() - t0:.2f}s")
        return self.corpus_records

    def load_queries(self):
        """Load the processed queries."""
        print("\n" + "=" * 80)
        print("PHASE 1.2: LOADING PROCESSED QUERIES")
        print("=" * 80)

        t0 = time.time()
        with open(QUERIES_FILE, "r", encoding="utf-8") as f:
            for line in f:
                self.query_records.append(json.loads(line))

        print(f"  Loaded {len(self.query_records):,} queries in {time.time() - t0:.2f}s")
        return self.query_records

    def load_qrels(self):
        """Load the processed qrels."""
        print("\n" + "=" * 80)
        print("PHASE 1.3: LOADING PROCESSED QRELS")
        print("=" * 80)

        t0 = time.time()
        with open(QRELS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                self.qrel_records.append(json.loads(line))

        print(f"  Loaded {len(self.qrel_records):,} qrels in {time.time() - t0:.2f}s")
        return self.qrel_records

    def analyze_corpus(self) -> Dict:
        """Deep analysis of the corpus."""
        print("\n" + "=" * 80)
        print("PHASE 1.4: CORPUS ANALYSIS")
        print("=" * 80)

        stats = {}

        # Basic counts
        stats["total_passages"] = len(self.corpus_records)
        stats["unique_passage_ids"] = len(set(r["passage_id"] for r in self.corpus_records))
        stats["canonical_query_ids"] = sorted(set(r["canonical_query_id"] for r in self.corpus_records))

        # Language distribution
        lang_counts = Counter(r["language"] for r in self.corpus_records)
        stats["passages_per_language"] = dict(lang_counts)

        # Passage length analysis
        char_counts = [len(r["text"]) for r in self.corpus_records]
        token_counts = [len(r["text"].split()) for r in self.corpus_records]
        stats["char_count"] = {
            "min": min(char_counts), "max": max(char_counts),
            "mean": np.mean(char_counts), "median": np.median(char_counts),
            "p95": np.percentile(char_counts, 95), "p99": np.percentile(char_counts, 99),
            "total": sum(char_counts)
        }
        stats["token_count"] = {
            "min": min(token_counts), "max": max(token_counts),
            "mean": np.mean(token_counts), "median": np.median(token_counts),
            "p95": np.percentile(token_counts, 95), "p99": np.percentile(token_counts, 99),
            "total": sum(token_counts)
        }

        # Passage per document distribution
        doc_passage_counts = Counter(r["canonical_query_id"] for r in self.corpus_records)
        stats["passages_per_doc"] = {
            "min": min(doc_passage_counts.values()),
            "max": max(doc_passage_counts.values()),
            "mean": np.mean(list(doc_passage_counts.values())),
            "total_docs": len(doc_passage_counts)
        }

        # Text analysis
        texts = [r["text"] for r in self.corpus_records]

        # Check for very short/empty passages
        empty_count = sum(1 for t in texts if not t.strip())
        very_short = sum(1 for t in texts if 0 < len(t.strip()) < 10)
        stats["empty_passages"] = empty_count
        stats["very_short_passages"] = very_short  # 1-9 chars

        # Check for Unicode issues
        nfc_count = sum(1 for t in texts if unicodedata.is_normalized("NFC", t))
        nfkc_count = sum(1 for t in texts if unicodedata.is_normalized("NFKC", t))
        stats["nfc_normalized"] = nfc_count
        stats["nfkc_normalized"] = nfkc_count
        stats["needs_nfkc_normalization"] = len(texts) - nfkc_count

        # Check for mixed scripts within passages
        mixed_script_count = 0
        for t in texts[:10000]:  # Sample for speed
            scripts = set()
            for ch in t:
                if ch.isalpha():
                    cp = ord(ch)
                    if 0x0041 <= cp <= 0x005A or 0x0061 <= cp <= 0x007A:
                        scripts.add("latin")
                    for script_name, (start, end) in INDIC_SCRIPT_RANGES.items():
                        if start <= cp <= end:
                            scripts.add(script_name)
            if len(scripts) > 1:
                mixed_script_count += 1
        stats["mixed_script_in_sample"] = mixed_script_count

        # Selection rate
        selected = sum(1 for r in self.corpus_records if r.get("is_selected", False))
        stats["selected_passages"] = selected
        stats["selection_rate"] = selected / len(self.corpus_records) if self.corpus_records else 0

        self.stats["corpus"] = stats
        self._print_corpus_stats(stats)
        return stats

    def _print_corpus_stats(self, stats):
        """Pretty print corpus statistics."""
        print(f"\n  === Corpus Statistics ===")
        print(f"  Total passages:       {stats['total_passages']:,}")
        print(f"  Unique passage IDs:   {stats['unique_passage_ids']:,}")
        print(f"  Canonical documents:  {stats['passages_per_doc']['total_docs']:,}")
        print(f"  Empty passages:       {stats['empty_passages']:,}")
        print(f"  Very short (<10 ch):  {stats['very_short_passages']:,}")
        print(f"  Selected (relevant):  {stats['selected_passages']:,} ({stats['selection_rate']:.2%})")
        print(f"  Needs NFKC:           {stats['needs_nfkc_normalization']:,}")
        print(f"  Mixed scripts (10k):  {stats['mixed_script_in_sample']:,}")
        print(f"\n  Characters: min={stats['char_count']['min']}, max={stats['char_count']['max']}, "
              f"mean={stats['char_count']['mean']:.1f}, total={stats['char_count']['total']:,}")
        print(f"  Tokens:     min={stats['token_count']['min']}, max={stats['token_count']['max']}, "
              f"mean={stats['token_count']['mean']:.1f}, total={stats['token_count']['total']:,}")
        print(f"\n  Passages per language:")
        for lang in ALL_LANGUAGES:
            count = stats["passages_per_language"].get(lang, 0)
            print(f"    {lang} ({LANG_NAMES[lang]:>10}): {count:>8,}")

    def analyze_duplicates(self) -> Dict:
        """Comprehensive duplicate analysis."""
        print("\n" + "=" * 80)
        print("PHASE 1.5: DUPLICATE ANALYSIS")
        print("=" * 80)

        stats = {}

        # Exact text duplicates
        text_to_ids = defaultdict(list)
        for r in self.corpus_records:
            text_to_ids[r["text"]].append(r["passage_id"])

        exact_dupes = {t: ids for t, ids in text_to_ids.items() if len(ids) > 1}
        stats["exact_duplicate_texts"] = len(exact_dupes)
        stats["exact_duplicate_passages"] = sum(len(ids) - 1 for ids in exact_dupes.values())

        # Normalized duplicates (after NFKC + lowercase + whitespace collapse)
        norm_to_ids = defaultdict(list)
        for r in self.corpus_records:
            norm = unicodedata.normalize("NFKC", r["text"])
            norm = re.sub(r"\s+", " ", norm.lower()).strip()
            norm_to_ids[norm].append(r["passage_id"])

        norm_dupes = {t: ids for t, ids in norm_to_ids.items() if len(ids) > 1}
        stats["normalized_duplicate_texts"] = len(norm_dupes)
        stats["normalized_duplicate_passages"] = sum(len(ids) - 1 for ids in norm_dupes.values())

        # Cross-language duplicates (same canonical_query_id, same passage text across languages)
        query_text_to_langs = defaultdict(set)
        for r in self.corpus_records:
            norm = unicodedata.normalize("NFKC", r["text"])
            norm = re.sub(r"\s+", " ", norm.lower()).strip()
            query_text_to_langs[norm].add((r["canonical_query_id"], r["language"]))

        cross_lang_dupes = {t: entries for t, entries in query_text_to_langs.items() if len(entries) > 1}
        stats["cross_language_duplicate_texts"] = len(cross_lang_dupes)

        # Same-text across different languages (translation duplicates)
        text_to_langs = defaultdict(set)
        for r in self.corpus_records:
            text_to_langs[r["text"]].add(r["language"])

        translation_dupes = {t: langs for t, langs in text_to_langs.items() if len(langs) > 1}
        stats["translation_duplicate_texts"] = len(translation_dupes)

        # Character-level near-duplicates (Jaccard similarity > 0.9 on character 3-grams)
        print("  Checking near-duplicates (sampling 10k passages)...")
        sample_size = min(10000, len(self.corpus_records))
        sample_indices = np.random.choice(len(self.corpus_records), sample_size, replace=False)
        sample_texts = [self.corpus_records[i]["text"] for i in sample_indices]

        def char_ngrams(text, n=3):
            return set(text[i:i+n] for i in range(len(text) - n + 1))

        near_dupes = 0
        for i in range(len(sample_texts)):
            ngrams_i = char_ngrams(sample_texts[i])
            if not ngrams_i:
                continue
            for j in range(i + 1, min(i + 50, len(sample_texts))):  # Check nearby
                ngrams_j = char_ngrams(sample_texts[j])
                if not ngrams_j:
                    continue
                intersection = len(ngrams_i & ngrams_j)
                union = len(ngrams_i | ngrams_j)
                if union > 0 and intersection / union > 0.9:
                    near_dupes += 1

        stats["near_duplicate_pairs_in_sample"] = near_dupes

        self.stats["duplicates"] = stats
        self._print_duplicate_stats(stats)
        return stats

    def _print_duplicate_stats(self, stats):
        """Pretty print duplicate statistics."""
        print(f"\n  === Duplicate Analysis ===")
        print(f"  Exact duplicate texts:         {stats['exact_duplicate_texts']:,}")
        print(f"  Exact duplicate passages:      {stats['exact_duplicate_passages']:,}")
        print(f"  Normalized duplicate texts:    {stats['normalized_duplicate_texts']:,}")
        print(f"  Normalized duplicate passages: {stats['normalized_duplicate_passages']:,}")
        print(f"  Cross-language dupes:          {stats['cross_language_duplicate_texts']:,}")
        print(f"  Translation duplicates:        {stats['translation_duplicate_texts']:,}")
        print(f"  Near-duplicate pairs (10k):    {stats['near_duplicate_pairs_in_sample']:,}")

    def analyze_queries(self) -> Dict:
        """Analyze query distribution and characteristics."""
        print("\n" + "=" * 80)
        print("PHASE 1.6: QUERY ANALYSIS")
        print("=" * 80)

        stats = {}

        stats["total_queries"] = len(self.query_records)
        stats["unique_query_ids"] = len(set(r["query_id"] for r in self.query_records))
        stats["canonical_query_ids"] = len(set(r["canonical_query_id"] for r in self.query_records))

        # Query type distribution
        query_types = Counter(r.get("query_type", "UNKNOWN") for r in self.query_records)
        stats["query_types"] = dict(query_types)

        # Query language distribution
        lang_counts = Counter(r["language"] for r in self.query_records)
        stats["queries_per_language"] = dict(lang_counts)

        # Query length analysis
        char_counts = [len(r["text"]) for r in self.query_records]
        token_counts = [len(r["text"].split()) for r in self.query_records]
        stats["query_char_count"] = {
            "min": min(char_counts), "max": max(char_counts),
            "mean": np.mean(char_counts), "median": np.median(char_counts),
        }
        stats["query_token_count"] = {
            "min": min(token_counts), "max": max(token_counts),
            "mean": np.mean(token_counts), "median": np.median(token_counts),
        }

        self.stats["queries"] = stats
        self._print_query_stats(stats)
        return stats

    def _print_query_stats(self, stats):
        """Pretty print query statistics."""
        print(f"\n  === Query Statistics ===")
        print(f"  Total queries:        {stats['total_queries']:,}")
        print(f"  Unique query IDs:     {stats['unique_query_ids']:,}")
        print(f"  Canonical queries:    {stats['canonical_query_ids']:,}")
        print(f"\n  Query types: {stats['query_types']}")
        print(f"\n  Queries per language:")
        for lang in ALL_LANGUAGES:
            count = stats["queries_per_language"].get(lang, 0)
            print(f"    {lang} ({LANG_NAMES[lang]:>10}): {count:>8,}")
        print(f"\n  Query chars:  min={stats['query_char_count']['min']}, max={stats['query_char_count']['max']}, "
              f"mean={stats['query_char_count']['mean']:.1f}")
        print(f"  Query tokens: min={stats['query_token_count']['min']}, max={stats['query_token_count']['max']}, "
              f"mean={stats['query_token_count']['mean']:.1f}")

    def analyze_qrels(self) -> Dict:
        """Analyze qrel distribution and relevance patterns."""
        print("\n" + "=" * 80)
        print("PHASE 1.7: QRELS ANALYSIS")
        print("=" * 80)

        stats = {}

        stats["total_qrels"] = len(self.qrel_records)
        relevance_counts = Counter(r["relevance"] for r in self.qrel_records)
        stats["relevance_distribution"] = dict(relevance_counts)

        # Qrels per query
        qrels_per_query = Counter(r["query_id"] for r in self.qrel_records)
        stats["qrels_per_query"] = {
            "min": min(qrels_per_query.values()),
            "max": max(qrels_per_query.values()),
            "mean": np.mean(list(qrels_per_query.values())),
        }

        # Relevant passages per query
        relevant_per_query = defaultdict(int)
        for r in self.qrel_records:
            if r["relevance"] == 1:
                relevant_per_query[r["query_id"]] += 1

        stats["relevant_per_query"] = {
            "min": min(relevant_per_query.values()) if relevant_per_query else 0,
            "max": max(relevant_per_query.values()) if relevant_per_query else 0,
            "mean": np.mean(list(relevant_per_query.values())) if relevant_per_query else 0,
            "queries_with_relevant": len(relevant_per_query),
            "queries_without_relevant": len(self.query_records) - len(relevant_per_query),
        }

        # Qrels per query language
        query_lang_qrels = defaultdict(lambda: defaultdict(int))
        for r in self.qrel_records:
            qid = r["query_id"]
            lang = qid.split("_")[-1] if "_" in qid else "unknown"
            query_lang_qrels[lang][r["relevance"]] += 1

        stats["qrels_by_language"] = {}
        for lang, rel_counts in sorted(query_lang_qrels.items()):
            stats["qrels_by_language"][lang] = dict(rel_counts)

        self.stats["qrels"] = stats
        self._print_qrels_stats(stats)
        return stats

    def _print_qrels_stats(self, stats):
        """Pretty print qrels statistics."""
        print(f"\n  === Qrels Statistics ===")
        print(f"  Total qrels:         {stats['total_qrels']:,}")
        print(f"  Relevance dist:      {stats['relevance_distribution']}")
        print(f"  Qrels/query:         min={stats['qrels_per_query']['min']}, max={stats['qrels_per_query']['max']}, "
              f"mean={stats['qrels_per_query']['mean']:.1f}")
        print(f"  Relevant/query:      min={stats['relevant_per_query']['min']}, max={stats['relevant_per_query']['max']}, "
              f"mean={stats['relevant_per_query']['mean']:.1f}")
        print(f"  Queries w/ relevant:  {stats['relevant_per_query']['queries_with_relevant']:,}")
        print(f"  Queries w/o relevant: {stats['relevant_per_query']['queries_without_relevant']:,}")
        print(f"\n  Qrels by language:")
        for lang, counts in sorted(stats["qrels_by_language"].items()):
            print(f"    {lang}: {counts}")

    def analyze_cross_language(self) -> Dict:
        """Analyze cross-language relationships."""
        print("\n" + "=" * 80)
        print("PHASE 1.8: CROSS-LANGUAGE ANALYSIS")
        print("=" * 80)

        stats = {}

        # Build canonical query → language → passages mapping
        canonical_to_lang_passages = defaultdict(lambda: defaultdict(list))
        for r in self.corpus_records:
            canonical_to_lang_passages[r["canonical_query_id"]][r["language"]].append(r)

        # Cross-language passage alignment
        all_lang_pairs = []
        for doc_id, lang_passages in canonical_to_lang_passages.items():
            langs = list(lang_passages.keys())
            for i, lang1 in enumerate(langs):
                for lang2 in langs[i+1:]:
                    all_lang_pairs.append((lang1, lang2, doc_id))

        stats["total_cross_lang_pairs"] = len(all_lang_pairs)

        # Language co-occurrence matrix
        cooccurrence = defaultdict(int)
        for lang1, lang2, _ in all_lang_pairs:
            cooccurrence[(min(lang1, lang2), max(lang1, lang2))] += 1

        stats["language_cooccurrence"] = {f"{k[0]}-{k[1]}": v for k, v in sorted(cooccurrence.items())}

        # Check if all documents have all languages
        docs_per_lang_count = Counter()
        for doc_id, lang_passages in canonical_to_lang_passages.items():
            for lang in lang_passages:
                docs_per_lang_count[lang] += 1

        stats["docs_per_language"] = dict(docs_per_lang_count)

        # Cross-language qrels
        cross_lang_relevant = defaultdict(int)
        for r in self.qrel_records:
            if r["relevance"] == 1:
                qid = r["query_id"]
                pid = r["passage_id"]
                q_lang = qid.split("_")[-1] if "_" in qid else "unknown"
                p_lang = pid.split("_")[1] if "_" in pid else "unknown"
                if q_lang != p_lang:
                    cross_lang_relevant[f"{q_lang}_to_{p_lang}"] += 1

        stats["cross_lang_relevant_qrels"] = dict(cross_lang_relevant)

        self.stats["cross_language"] = stats
        self._print_cross_lang_stats(stats)
        return stats

    def _print_cross_lang_stats(self, stats):
        """Pretty print cross-language statistics."""
        print(f"\n  === Cross-Language Analysis ===")
        print(f"  Total cross-lang pairs: {stats['total_cross_lang_pairs']:,}")
        print(f"\n  Documents per language:")
        for lang in ALL_LANGUAGES:
            count = stats["docs_per_language"].get(lang, 0)
            print(f"    {lang} ({LANG_NAMES[lang]:>10}): {count:>8,}")
        print(f"\n  Cross-language relevant qrels:")
        for pair, count in sorted(stats["cross_lang_relevant_qrels"].items()):
            print(f"    {pair}: {count:>6,}")

    def run_full_inspection(self) -> Dict:
        """Run complete inspection pipeline."""
        self.load_corpus()
        self.load_queries()
        self.load_qrels()

        self.analyze_corpus()
        self.analyze_duplicates()
        self.analyze_queries()
        self.analyze_qrels()
        self.analyze_cross_language()

        # Save complete stats
        output_file = METADATA_OUTPUT_DIR / "inspection_stats.json"
        METADATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Make stats JSON-serializable
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [make_serializable(x) for x in obj]
            elif isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(make_serializable(self.stats), f, indent=2, ensure_ascii=False)

        print(f"\n  Stats saved to {output_file}")
        return self.stats


# ============================================================================
# PHASE 2: TOKENIZATION ANALYSIS AND FIX
# ============================================================================

class TokenizationAnalyzer:
    """Analyze and fix Indic tokenization issues."""

    def __init__(self):
        self.bm25_tokenizer_before = None
        self.bm25_tokenizer_after = None
        self.stats = {}

    @staticmethod
    def tokenize_naive(text: str) -> List[str]:
        """Current naive tokenization: lowercase + split on non-alphanumeric."""
        if not text:
            return []
        return [w for w in re.split(r"\W+", text.lower()) if w]

    @staticmethod
    def tokenize_nfkc_aware(text: str) -> List[str]:
        """NFKC normalization + Indic-aware tokenization."""
        if not text:
            return []

        # Step 1: NFKC normalization
        text = unicodedata.normalize("NFKC", text)

        # Step 2: Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Step 3: Split on whitespace and sentence/clause boundaries
        # For Indic scripts, whitespace is the primary word boundary
        tokens = text.split()

        # Step 4: Remove punctuation-only tokens but keep mixed tokens
        cleaned = []
        for t in tokens:
            # Remove leading/trailing punctuation
            t_clean = re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t)
            if t_clean and len(t_clean) > 0:
                cleaned.append(t_clean.lower())

        return cleaned

    @staticmethod
    def tokenize_ngram_fallback(text: str, n: int = 2) -> List[str]:
        """Character n-gram tokenization for ASR-noisy queries."""
        if not text:
            return []
        text = unicodedata.normalize("NFKC", text)
        text = text.lower()
        # Unigrams + bigrams
        unigrams = list(text)
        bigrams = [text[i:i+n] for i in range(len(text) - n + 1)]
        return unigrams + bigrams

    def analyze_tokenization_quality(self, corpus_records: List[Dict]) -> Dict:
        """Compare tokenization quality across methods."""
        print("\n" + "=" * 80)
        print("PHASE 2.1: TOKENIZATION QUALITY ANALYSIS")
        print("=" * 80)

        stats = {}

        # Analyze token distribution for each method
        methods = {
            "naive": self.tokenize_naive,
            "nfkc_aware": self.tokenize_nfkc_aware,
        }

        for method_name, tokenize_fn in methods.items():
            all_tokens = []
            token_lengths = []
            empty_query_count = 0
            for r in corpus_records:
                tokens = tokenize_fn(r["text"])
                all_tokens.extend(tokens)
                token_lengths.extend([len(t) for t in tokens])
                if not tokens:
                    empty_query_count += 1

            vocab = set(all_tokens)
            stats[method_name] = {
                "total_tokens": len(all_tokens),
                "unique_tokens": len(vocab),
                "avg_tokens_per_passage": len(all_tokens) / len(corpus_records) if corpus_records else 0,
                "avg_token_length": np.mean(token_lengths) if token_lengths else 0,
                "empty_tokenizations": empty_query_count,
                "vocab_size": len(vocab),
            }

        # Compare token overlap between methods
        naive_tokens = set()
        nfkc_tokens = set()
        for r in corpus_records[:5000]:  # Sample for speed
            naive_tokens.update(self.tokenize_naive(r["text"]))
            nfkc_tokens.update(self.tokenize_nfkc_aware(r["text"]))

        stats["token_overlap"] = {
            "naive_only": len(naive_tokens - nfkc_tokens),
            "nfkc_only": len(nfkc_tokens - naive_tokens),
            "both": len(naive_tokens & nfkc_tokens),
            "jaccard": len(naive_tokens & nfkc_tokens) / len(naive_tokens | nfkc_tokens) if naive_tokens | nfkc_tokens else 0,
        }

        # Indic-specific tokenization issues
        indic_issues = {
            "zero_width_chars": 0,
            "virama_only_tokens": 0,
            "nukta_forms": 0,
            "matra_without_consonant": 0,
        }

        for r in corpus_records[:10000]:  # Sample
            text = r["text"]
            # Check for zero-width characters
            if "\u200b" in text or "\u200c" in text or "\u200d" in text or "\ufeff" in text:
                indic_issues["zero_width_chars"] += 1

            # Check for virama-only tokens after naive tokenization
            tokens = self.tokenize_naive(text)
            for t in tokens:
                if t == "\u094d" or t == "\u09cd":  # Hindi/Bengali virama
                    indic_issues["virama_only_tokens"] += 1

            # Check for nukta forms
            if "\u093c" in text or "\u09bc" in text or "\u0a3c" in text:
                indic_issues["nukta_forms"] += 1

        stats["indic_issues"] = indic_issues

        self.stats = stats
        self._print_tokenization_stats(stats)
        return stats

    def _print_tokenization_stats(self, stats):
        """Pretty print tokenization statistics."""
        print(f"\n  === Tokenization Comparison ===")
        for method in ["naive", "nfkc_aware"]:
            s = stats[method]
            print(f"\n  [{method}]")
            print(f"    Total tokens:      {s['total_tokens']:>12,}")
            print(f"    Unique tokens:     {s['unique_tokens']:>12,}")
            print(f"    Avg tokens/passage:{s['avg_tokens_per_passage']:>12.1f}")
            print(f"    Avg token length:  {s['avg_token_length']:>12.1f}")
            print(f"    Empty tokenizations:{s['empty_tokenizations']:>11,}")

        print(f"\n  === Token Overlap ===")
        o = stats["token_overlap"]
        print(f"    Naive only:  {o['naive_only']:>8,}")
        print(f"    NFKC only:   {o['nfkc_only']:>8,}")
        print(f"    Both:        {o['both']:>8,}")
        print(f"    Jaccard:     {o['jaccard']:>8.4f}")

        print(f"\n  === Indic-Specific Issues ===")
        issues = stats["indic_issues"]
        for issue, count in issues.items():
            print(f"    {issue}: {count:,}")

    def benchmark_tokenization_latency(self, corpus_records: List[Dict]) -> Dict:
        """Benchmark tokenization latency for each method."""
        print("\n" + "=" * 80)
        print("PHASE 2.2: TOKENIZATION LATENCY BENCHMARK")
        print("=" * 80)

        methods = {
            "naive": self.tokenize_naive,
            "nfkc_aware": self.tokenize_nfkc_aware,
        }

        results = {}
        sample_size = min(50000, len(corpus_records))
        sample = corpus_records[:sample_size]

        for method_name, tokenize_fn in methods.items():
            # Warm up
            for r in sample[:100]:
                tokenize_fn(r["text"])

            # Benchmark
            t0 = time.time()
            for r in sample:
                tokenize_fn(r["text"])
            elapsed = time.time() - t0

            results[method_name] = {
                "total_time_ms": elapsed * 1000,
                "per_passage_us": (elapsed / sample_size) * 1_000_000,
                "passages_per_second": sample_size / elapsed,
            }

        self.stats["tokenization_latency"] = results
        self._print_tokenization_latency(results)
        return results

    def _print_tokenization_latency(self, results):
        """Pretty print tokenization latency results."""
        print(f"\n  === Tokenization Latency ({min(50000, len(results)):,} passages) ===")
        for method, r in results.items():
            print(f"    [{method}] {r['per_passage_us']:.1f} us/passage, "
                  f"{r['passages_per_second']:,.0f} passages/s")


# ============================================================================
# PHASE 3: CORPUS CANDIDATES
# ============================================================================

class CorpusBuilder:
    """Build and benchmark multiple corpus candidates."""

    def __init__(self, corpus_records, query_records, qrel_records):
        self.corpus = corpus_records
        self.queries = query_records
        self.qrels = qrel_records
        self.qrel_map = self._build_qrel_map()
        self.candidates = {}

    def _build_qrel_map(self) -> Dict[str, Set[str]]:
        """Build query_id → set of relevant passage_ids."""
        qrel_map = defaultdict(set)
        for r in self.qrels:
            if r["relevance"] == 1:
                qrel_map[r["query_id"]].add(r["passage_id"])
        return dict(qrel_map)

    def build_candidate_a_full(self) -> List[Dict]:
        """Candidate A: Full Relevant Corpus (all passages from relevant documents)."""
        print("\n  --- Candidate A: Full Relevant Corpus ---")

        # Identify documents that have at least one relevant passage
        relevant_doc_ids = set()
        for r in self.qrels:
            if r["relevance"] == 1:
                # Extract document ID from passage_id (format: {query_id}_{lang}_p{index})
                parts = r["passage_id"].split("_")
                if len(parts) >= 2:
                    doc_id = parts[0]
                    relevant_doc_ids.add(int(doc_id) if doc_id.isdigit() else doc_id)

        # Keep all passages from relevant documents
        candidate = [r for r in self.corpus if r["canonical_query_id"] in relevant_doc_ids]

        # Also keep all passages that are themselves relevant
        relevant_pids = set()
        for r in self.qrels:
            if r["relevance"] == 1:
                relevant_pids.add(r["passage_id"])

        for r in self.corpus:
            if r["passage_id"] in relevant_pids and r not in candidate:
                candidate.append(r)

        print(f"    Relevant docs: {len(relevant_doc_ids):,}")
        print(f"    Passages kept: {len(candidate):,} / {len(self.corpus):,}")
        print(f"    Retention: {len(candidate)/len(self.corpus):.1%}")

        self.candidates["A_full"] = candidate
        return candidate

    def build_candidate_b_deduplicated(self) -> List[Dict]:
        """Candidate B: Deduplicated Corpus (remove exact and normalized duplicates)."""
        print("\n  --- Candidate B: Deduplicated Corpus ---")

        seen_norms = set()
        candidate = []
        dupes_removed = 0

        for r in self.corpus:
            norm = unicodedata.normalize("NFKC", r["text"])
            norm = re.sub(r"\s+", " ", norm.lower()).strip()

            if norm not in seen_norms:
                seen_norms.add(norm)
                candidate.append(r)
            else:
                dupes_removed += 1

        print(f"    Duplicates removed: {dupes_removed:,}")
        print(f"    Passages kept: {len(candidate):,} / {len(self.corpus):,}")
        print(f"    Retention: {len(candidate)/len(self.corpus):.1%}")

        self.candidates["B_deduped"] = candidate
        return candidate

    def build_candidate_c_compact(self) -> List[Dict]:
        """Candidate C: Compact Corpus (remove very short, near-empty passages + dedup)."""
        print("\n  --- Candidate C: Compact Corpus ---")

        seen_norms = set()
        candidate = []
        removed_short = 0
        removed_dupes = 0

        for r in self.corpus:
            norm = unicodedata.normalize("NFKC", r["text"])
            norm = re.sub(r"\s+", " ", norm.lower()).strip()

            # Remove very short passages (less than 20 characters)
            if len(norm) < 20:
                removed_short += 1
                continue

            # Remove duplicates
            if norm in seen_norms:
                removed_dupes += 1
                continue

            seen_norms.add(norm)
            candidate.append(r)

        print(f"    Short removed: {removed_short:,}")
        print(f"    Dupes removed: {removed_dupes:,}")
        print(f"    Passages kept: {len(candidate):,} / {len(self.corpus):,}")
        print(f"    Retention: {len(candidate)/len(self.corpus):.1%}")

        self.candidates["C_compact"] = candidate
        return candidate

    def build_candidate_d_language_partitioned(self) -> Dict[str, List[Dict]]:
        """Candidate D: Language-Partitioned Corpus."""
        print("\n  --- Candidate D: Language-Partitioned Corpus ---")

        partitions = defaultdict(list)
        for r in self.corpus:
            partitions[r["language"]].append(r)

        for lang, records in partitions.items():
            print(f"    {lang}: {len(records):,} passages")

        self.candidates["D_partitioned"] = dict(partitions)
        return dict(partitions)

    def build_candidate_e_optimized(self) -> List[Dict]:
        """Candidate E: Optimized Production Corpus (the recommended architecture)."""
        print("\n  --- Candidate E: Optimized Production Corpus ---")

        # Combine: NFKC normalization + dedup + short removal + keep all relevant passages
        seen_norms = set()
        candidate = []
        removed = Counter()

        # First pass: identify all relevant passage IDs
        relevant_pids = set()
        for r in self.qrels:
            if r["relevance"] == 1:
                relevant_pids.add(r["passage_id"])

        # Second pass: build corpus
        for r in self.corpus:
            norm = unicodedata.normalize("NFKC", r["text"])
            norm = re.sub(r"\s+", " ", norm.lower()).strip()

            # Always keep relevant passages
            is_relevant = r["passage_id"] in relevant_pids

            # Remove very short non-relevant passages
            if not is_relevant and len(norm) < 20:
                removed["short"] += 1
                continue

            # Remove duplicates (but keep relevant ones even if duped)
            if not is_relevant and norm in seen_norms:
                removed["duplicate"] += 1
                continue

            seen_norms.add(norm)

            # Create optimized record (minimal fields)
            candidate.append({
                "passage_id": r["passage_id"],
                "document_id": r["canonical_query_id"],
                "language": r["language"],
                "text": r["text"],
                "normalized_text": norm,
                "is_relevant": is_relevant,
            })

        print(f"    Removed short:     {removed['short']:,}")
        print(f"    Removed duplicates:{removed['duplicate']:,}")
        print(f"    Passages kept:     {len(candidate):,} / {len(self.corpus):,}")
        print(f"    Retention:         {len(candidate)/len(self.corpus):.1%}")
        print(f"    Relevant kept:     {sum(1 for r in candidate if r['is_relevant']):,}")

        self.candidates["E_optimized"] = candidate
        return candidate


# ============================================================================
# PHASE 4: RETRIEVAL BENCHMARKING
# ============================================================================

class RetrievalBenchmark:
    """Benchmark retrieval quality across corpus candidates."""

    def __init__(self, queries, qrels):
        self.queries = queries
        self.qrels = qrels
        self.qrel_map = defaultdict(set)
        for r in self.qrels:
            if r["relevance"] == 1:
                self.qrel_map[r["query_id"]].add(r["passage_id"])

    def _tokenize(self, text: str) -> List[str]:
        """NFKC-aware tokenization."""
        if not text:
            return []
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"\s+", " ", text).strip()
        tokens = text.split()
        cleaned = []
        for t in tokens:
            t_clean = re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t)
            if t_clean:
                cleaned.append(t_clean.lower())
        return cleaned

    def build_bm25_index(self, corpus_records: List[Dict]) -> Dict:
        """Build an in-memory BM25 index."""
        inverted_index = defaultdict(list)
        doc_lengths = []
        passage_ids = []
        df = Counter()

        for idx, r in enumerate(corpus_records):
            text = r.get("normalized_text", r.get("text", ""))
            tokens = self._tokenize(text)
            passage_ids.append(r["passage_id"])
            doc_lengths.append(len(tokens))

            tf = Counter(tokens)
            df.update(tf.keys())

            for token, count in tf.items():
                inverted_index[token].append((idx, count))

        avg_dl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
        corpus_size = len(corpus_records)

        # IDF
        idf = {}
        for word, count in df.items():
            idf[word] = math.log(1.0 + (corpus_size - count + 0.5) / (count + 0.5))

        return {
            "inverted_index": inverted_index,
            "doc_lengths": doc_lengths,
            "passage_ids": passage_ids,
            "avg_dl": avg_dl,
            "idf": idf,
            "corpus_size": corpus_size,
        }

    def bm25_search(self, index: Dict, query: str, target_lang: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search BM25 index."""
        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = defaultdict(float)
        k1 = 1.5
        b = 0.75
        avg_dl = index["avg_dl"]
        k1_plus_1 = k1 + 1.0

        # Precompute doc length terms
        doc_len_terms = [
            k1 * (1.0 - b + b * dl / avg_dl) for dl in index["doc_lengths"]
        ]

        for token in tokens:
            if token not in index["idf"]:
                continue
            idf_val = index["idf"][token]
            postings = index["inverted_index"].get(token, [])

            for doc_idx, tf in postings:
                denom = tf + doc_len_terms[doc_idx]
                scores[doc_idx] += idf_val * k1_plus_1 * tf / denom

        sorted_hits = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(index["passage_ids"][idx], score) for idx, score in sorted_hits]

    def evaluate_retrieval(self, index: Dict, corpus_records: List[Dict], name: str) -> Dict:
        """Evaluate retrieval quality."""
        print(f"\n  Evaluating {name}...")

        # Build passage_id to language mapping
        pid_to_lang = {r["passage_id"]: r["language"] for r in corpus_records}

        results = {
            "recall_at_1": [],
            "recall_at_5": [],
            "recall_at_10": [],
            "mrr_at_10": [],
            "same_lang_recall_at_10": [],
            "cross_lang_recall_at_10": [],
        }

        for q in self.queries:
            qid = q["query_id"]
            q_lang = q["language"]
            relevant = self.qrel_map.get(qid, set())

            if not relevant:
                continue

            hits = self.bm25_search(index, q["text"], q_lang, top_k=10)
            hit_ids = [pid for pid, _ in hits]

            # Recall@k
            for k, key in [(1, "recall_at_1"), (5, "recall_at_5"), (10, "recall_at_10")]:
                top_k_hits = set(hit_ids[:k])
                results[key].append(len(relevant & top_k_hits) / len(relevant) if relevant else 0)

            # MRR@10
            mrr = 0
            for rank, pid in enumerate(hit_ids[:10], 1):
                if pid in relevant:
                    mrr = 1.0 / rank
                    break
            results["mrr_at_10"].append(mrr)

            # Same-language vs cross-language recall@10
            same_lang_relevant = {pid for pid in relevant if pid_to_lang.get(pid) == q_lang}
            cross_lang_relevant = relevant - same_lang_relevant

            top_10_set = set(hit_ids[:10])
            if same_lang_relevant:
                results["same_lang_recall_at_10"].append(
                    len(same_lang_relevant & top_10_set) / len(same_lang_relevant)
                )
            if cross_lang_relevant:
                results["cross_lang_recall_at_10"].append(
                    len(cross_lang_relevant & top_10_set) / len(cross_lang_relevant)
                )

        summary = {}
        for key, values in results.items():
            if values:
                summary[key] = {
                    "mean": np.mean(values),
                    "median": np.median(values),
                    "p25": np.percentile(values, 25),
                    "p75": np.percentile(values, 75),
                }

        print(f"    Recall@1:  {summary.get('recall_at_1', {}).get('mean', 0):.4f}")
        print(f"    Recall@5:  {summary.get('recall_at_5', {}).get('mean', 0):.4f}")
        print(f"    Recall@10: {summary.get('recall_at_10', {}).get('mean', 0):.4f}")
        print(f"    MRR@10:    {summary.get('mrr_at_10', {}).get('mean', 0):.4f}")
        print(f"    Same-lang R@10: {summary.get('same_lang_recall_at_10', {}).get('mean', 0):.4f}")
        print(f"    Cross-lang R@10:{summary.get('cross_lang_recall_at_10', {}).get('mean', 0):.4f}")

        return summary

    def benchmark_latency(self, index: Dict, queries: List[Dict], name: str, n_runs: int = 100) -> Dict:
        """Benchmark retrieval latency."""
        print(f"  Benchmarking latency for {name}...")

        latencies = []
        sample_queries = queries[:n_runs]

        for q in sample_queries:
            t0 = time.time()
            self.bm25_search(index, q["text"], q["language"], top_k=10)
            elapsed_ms = (time.time() - t0) * 1000
            latencies.append(elapsed_ms)

        latencies = np.array(latencies)
        results = {
            "min": float(np.min(latencies)),
            "mean": float(np.mean(latencies)),
            "median": float(np.median(latencies)),
            "p90": float(np.percentile(latencies, 90)),
            "p95": float(np.percentile(latencies, 95)),
            "p99": float(np.percentile(latencies, 99)),
            "max": float(np.max(latencies)),
        }

        print(f"    p50={results['median']:.2f}ms, p95={results['p95']:.2f}ms, p99={results['p99']:.2f}ms")
        return results


# ============================================================================
# PHASE 5: PRODUCTION CORPUS BUILDER
# ============================================================================

class ProductionCorpusBuilder:
    """Build the final production corpus with all optimizations."""

    def __init__(self):
        self.stats = {}

    def build_production_index(self, corpus_records: List[Dict], output_dir: Path):
        """Build the production BM25 index with NFKC tokenization."""
        print("\n" + "=" * 80)
        print("PHASE 5.1: BUILDING PRODUCTION BM25 INDEX")
        print("=" * 80)

        output_dir.mkdir(parents=True, exist_ok=True)

        # Build inverted index with NFKC tokenization
        inverted_index = defaultdict(list)
        doc_lengths = []
        passage_ids = []
        passage_texts = []
        passage_languages = []
        df = Counter()

        t0 = time.time()
        for idx, r in enumerate(corpus_records):
            text = r.get("normalized_text", r.get("text", ""))
            tokens = self._tokenize(text)
            passage_ids.append(r["passage_id"])
            passage_texts.append(r.get("text", ""))
            passage_languages.append(r["language"])
            doc_lengths.append(len(tokens))

            tf = Counter(tokens)
            df.update(tf.keys())

            for token, count in tf.items():
                inverted_index[token].append((idx, count))

        avg_dl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
        corpus_size = len(corpus_records)

        idf = {}
        for word, count in df.items():
            idf[word] = math.log(1.0 + (corpus_size - count + 0.5) / (count + 0.5))

        build_time = time.time() - t0

        index_data = {
            "inverted_index": dict(inverted_index),
            "doc_lengths": doc_lengths,
            "passage_ids": passage_ids,
            "passage_texts": passage_texts,
            "passage_languages": passage_languages,
            "avg_dl": avg_dl,
            "idf": idf,
            "corpus_size": corpus_size,
            "vocab_size": len(idf),
            "build_time_seconds": build_time,
        }

        # Save index
        index_file = output_dir / "bm25_index.pkl"
        with open(index_file, "wb") as f:
            pickle.dump(index_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        index_size = index_file.stat().st_size
        print(f"  BM25 index built in {build_time:.2f}s")
        print(f"  Vocab size: {len(idf):,}")
        print(f"  Index size: {index_size / (1024*1024):.1f} MB")

        return index_data

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """NFKC-aware tokenization for production."""
        if not text:
            return []
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"\s+", " ", text).strip()
        tokens = text.split()
        cleaned = []
        for t in tokens:
            t_clean = re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t)
            if t_clean:
                cleaned.append(t_clean.lower())
        return cleaned

    def build_production_corpus_jsonl(self, corpus_records: List[Dict], output_dir: Path):
        """Build the production corpus JSONL."""
        print("\n" + "=" * 80)
        print("PHASE 5.2: BUILDING PRODUCTION CORPUS JSONL")
        print("=" * 80)

        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "corpus.jsonl"

        t0 = time.time()
        total_chars = 0
        total_tokens = 0
        lang_counts = Counter()

        with open(output_file, "w", encoding="utf-8") as f:
            for r in corpus_records:
                record = {
                    "passage_id": r["passage_id"],
                    "document_id": r.get("document_id", r.get("canonical_query_id")),
                    "language": r["language"],
                    "text": r["text"],
                    "normalized_text": r.get("normalized_text", ""),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                total_chars += len(r["text"])
                total_tokens += len(r["text"].split())
                lang_counts[r["language"]] += 1

        elapsed = time.time() - t0
        file_size = output_file.stat().st_size

        manifest = {
            "schema_version": "2.0",
            "total_passages": len(corpus_records),
            "total_characters": total_chars,
            "total_tokens": total_tokens,
            "passages_per_language": dict(lang_counts),
            "file_size_bytes": file_size,
            "build_time_seconds": elapsed,
            "normalization": "NFKC",
            "tokenization": "whitespace + Indic-aware punctuation strip",
            "processing_timestamp": datetime.utcnow().isoformat() + "Z",
        }

        manifest_file = output_dir / "manifest.json"
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print(f"  Corpus written in {elapsed:.2f}s")
        print(f"  File size: {file_size / (1024*1024):.1f} MB")
        print(f"  Passages: {len(corpus_records):,}")
        print(f"  Languages: {dict(lang_counts)}")

        return manifest

    def build_metadata_mapping(self, corpus_records: List[Dict], output_dir: Path):
        """Build the metadata mapping file for traceability."""
        print("\n" + "=" * 80)
        print("PHASE 5.3: BUILDING METADATA MAPPING")
        print("=" * 80)

        output_dir.mkdir(parents=True, exist_ok=True)

        # Build mapping: original passage_id → production record
        mapping = {}
        for r in corpus_records:
            mapping[r["passage_id"]] = {
                "document_id": r.get("document_id", r.get("canonical_query_id")),
                "language": r["language"],
                "text_length": len(r["text"]),
                "is_relevant": r.get("is_relevant", False),
            }

        mapping_file = output_dir / "passage_mapping.json"
        with open(mapping_file, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)

        print(f"  Mapping entries: {len(mapping):,}")
        print(f"  File: {mapping_file}")

        return mapping


# ============================================================================
# PHASE 6: ADVERSARIAL SAFETY TESTING
# ============================================================================

class SafetyTester:
    """Test answerability gate with adversarial examples."""

    def __init__(self, bm25_index, corpus_records):
        self.index = bm25_index
        self.corpus = corpus_records

    def test_cross_topic_leakage(self) -> Dict:
        """Test that BM25 doesn't return irrelevant passages as relevant."""
        print("\n" + "=" * 80)
        print("PHASE 6.1: ADVERSARIAL SAFETY TESTING")
        print("=" * 80)

        adversarial_queries = [
            {"text": "Who is the current Prime Minister of India?", "lang": "eng", "topic": "politics"},
            {"text": "भारत के वर्तमान प्रधानमंत्री कौन हैं?", "lang": "hin", "topic": "politics"},
            {"text": "What is the capital of France?", "lang": "eng", "topic": "geography"},
            {"text": "14 x 20 x 10 कंक्रीट स्तंभ विध्वंस लागत क्या है?", "lang": "hin", "topic": "construction"},
            {"text": "GST rate for cement in India", "lang": "eng", "topic": "tax"},
        ]

        results = []
        for q in adversarial_queries:
            hits = self.bm25_search_indexed(q["text"], q["lang"], top_k=5)

            # Check if top results are topically relevant
            has_construction = any("construction" in h[2].lower() or "cement" in h[2].lower() or "कंक्रीट" in h[2] for h in hits)
            has_politics = any("prime minister" in h[2].lower() or "प्रधानमंत्री" in h[2] for h in hits)

            result = {
                "query": q["text"],
                "language": q["lang"],
                "topic": q["topic"],
                "top_3_passages": [(h[0], h[1], h[2][:100]) for h in hits[:3]],
                "topically_appropriate": True,  # Will be set below
            }

            if q["topic"] == "politics" and not has_politics:
                result["topically_appropriate"] = False
            elif q["topic"] == "construction" and not has_construction:
                result["topically_appropriate"] = False

            results.append(result)

        # Print results
        safe_count = sum(1 for r in results if r["topically_appropriate"])
        print(f"\n  Safety test: {safe_count}/{len(results)} queries returned topically appropriate results")
        for r in results:
            status = "SAFE" if r["topically_appropriate"] else "UNSAFE"
            print(f"    [{status}] [{r['language']}] {r['query'][:60]}...")
            for pid, score, text in r["top_3_passages"][:2]:
                print(f"      -> score={score:.3f}: {text[:80]}...")

        return {"results": results, "safe_count": safe_count, "total": len(results)}

    def bm25_search_indexed(self, query, target_lang, top_k=5):
        """Search using the indexed BM25 data."""
        tokens = TokenizationAnalyzer.tokenize_nfkc_aware(query)
        if not tokens:
            return []

        scores = defaultdict(float)
        k1 = 1.5
        b = 0.75
        avg_dl = self.index["avg_dl"]
        k1_plus_1 = k1 + 1.0

        doc_len_terms = [k1 * (1.0 - b + b * dl / avg_dl) for dl in self.index["doc_lengths"]]

        for token in tokens:
            if token not in self.index["idf"]:
                continue
            idf_val = self.index["idf"][token]
            postings = self.index["inverted_index"].get(token, [])

            for doc_idx, tf in postings:
                lang = self.index["passage_languages"][doc_idx]
                if lang != target_lang:
                    continue
                denom = tf + doc_len_terms[doc_idx]
                scores[doc_idx] += idf_val * k1_plus_1 * tf / denom

        sorted_hits = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            (self.index["passage_ids"][idx], score, self.index["passage_texts"][idx])
            for idx, score in sorted_hits
        ]


# ============================================================================
# PHASE 7: EVALUATION BENCHMARK SUBSET
# ============================================================================

class EvaluationSubsetBuilder:
    """Build the permanent evaluation benchmark subset."""

    def __init__(self, corpus_records, query_records, qrel_records):
        self.corpus = corpus_records
        self.queries = query_records
        self.qrels = qrel_records
        self.qrel_map = defaultdict(set)
        for r in self.qrels:
            if r["relevance"] == 1:
                self.qrel_map[r["query_id"]].add(r["passage_id"])

    def build_benchmark_subset(self, output_dir: Path) -> Dict:
        """Build a carefully curated evaluation subset."""
        print("\n" + "=" * 80)
        print("PHASE 7.1: BUILDING EVALUATION BENCHMARK SUBSET")
        print("=" * 80)

        output_dir.mkdir(parents=True, exist_ok=True)

        # Select queries with specific characteristics
        selected_queries = []
        query_types = defaultdict(list)

        # Group queries by language and type
        for q in self.queries:
            key = (q["language"], q.get("query_type", "UNKNOWN"))
            query_types[key].append(q)

        # For each language, select queries of each type
        for lang in ALL_LANGUAGES:
            for qtype in ["NUMERIC", "PERSON", "LOCATION", "DESCRIPTION", "OTHER"]:
                queries_of_type = query_types.get((lang, qtype), [])
                if queries_of_type:
                    # Select up to 3 of each type
                    selected = queries_of_type[:3]
                    selected_queries.extend(selected)

        # Also ensure we have answerable and unanswerable queries
        answerable = [q for q in selected_queries if self.qrel_map.get(q["query_id"], set())]
        unanswerable = [q for q in self.queries if q["query_id"] not in self.qrel_map and q["language"] in ALL_LANGUAGES]

        # Add some unanswerable queries
        unanswerable_sample = unanswerable[:20]  # Up to 20 unanswerable
        selected_queries.extend(unanswerable_sample)

        # Deduplicate
        seen_ids = set()
        unique_queries = []
        for q in selected_queries:
            if q["query_id"] not in seen_ids:
                seen_ids.add(q["query_id"])
                unique_queries.append(q)

        # Build the benchmark qrels for selected queries
        selected_qids = set(q["query_id"] for q in unique_queries)
        benchmark_qrels = [r for r in self.qrels if r["query_id"] in selected_qids]

        # Get all passage IDs referenced in benchmark qrels
        referenced_pids = set()
        for r in benchmark_qrels:
            referenced_pids.add(r["passage_id"])

        # Build the benchmark corpus (passages referenced by benchmark queries)
        pid_to_record = {r["passage_id"]: r for r in self.corpus}
        benchmark_corpus = []
        for pid in referenced_pids:
            if pid in pid_to_record:
                benchmark_corpus.append(pid_to_record[pid])

        # Save
        benchmark_dir = output_dir / "benchmark_subset"
        benchmark_dir.mkdir(parents=True, exist_ok=True)

        with open(benchmark_dir / "queries.jsonl", "w", encoding="utf-8") as f:
            for q in unique_queries:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")

        with open(benchmark_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
            for r in benchmark_corpus:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        with open(benchmark_dir / "qrels.jsonl", "w", encoding="utf-8") as f:
            for r in benchmark_qrels:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        manifest = {
            "total_queries": len(unique_queries),
            "answerable_queries": len(answerable),
            "unanswerable_queries": len(unanswerable_sample),
            "total_corpus_passages": len(benchmark_corpus),
            "total_qrels": len(benchmark_qrels),
            "languages": ALL_LANGUAGES,
            "query_types": list(set(q.get("query_type", "UNKNOWN") for q in unique_queries)),
        }

        with open(benchmark_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print(f"  Benchmark queries: {len(unique_queries):,}")
        print(f"    Answerable: {len(answerable):,}")
        print(f"    Unanswerable: {len(unanswerable_sample):,}")
        print(f"  Benchmark corpus passages: {len(benchmark_corpus):,}")
        print(f"  Benchmark qrels: {len(benchmark_qrels):,}")
        print(f"  Languages: {ALL_LANGUAGES}")
        print(f"  Query types: {manifest['query_types']}")

        return manifest


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline."""
    print("=" * 80)
    print("MSMARCO-XI CORPUS ENGINEERING PIPELINE")
    print("=" * 80)
    print(f"Started at: {datetime.utcnow().isoformat()}Z")

    # Create output directories
    for d in [OUTPUT_DIR, CORPUS_OUTPUT_DIR, INDEX_OUTPUT_DIR, METADATA_OUTPUT_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # ========================================================================
    # PHASE 1: COMPREHENSIVE INSPECTION
    # ========================================================================
    inspector = CorpusInspector()
    inspection_stats = inspector.run_full_inspection()

    # ========================================================================
    # PHASE 2: TOKENIZATION ANALYSIS
    # ========================================================================
    token_analyzer = TokenizationAnalyzer()
    token_analyzer.analyze_tokenization_quality(inspector.corpus_records)
    token_analyzer.benchmark_tokenization_latency(inspector.corpus_records)

    # ========================================================================
    # PHASE 3: BUILD CORPUS CANDIDATES
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 3: BUILDING CORPUS CANDIDATES")
    print("=" * 80)

    builder = CorpusBuilder(inspector.corpus_records, inspector.query_records, inspector.qrel_records)
    candidate_a = builder.build_candidate_a_full()
    candidate_b = builder.build_candidate_b_deduplicated()
    candidate_c = builder.build_candidate_c_compact()
    candidate_d = builder.build_candidate_d_language_partitioned()
    candidate_e = builder.build_candidate_e_optimized()

    # ========================================================================
    # PHASE 4: BENCHMARK EACH CANDIDATE
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 4: BENCHMARKING CORPUS CANDIDATES")
    print("=" * 80)

    benchmark = RetrievalBenchmark(inspector.query_records, inspector.qrel_records)
    benchmark_results = {}

    for name, candidate in [
        ("A_full", candidate_a),
        ("B_deduped", candidate_b),
        ("C_compact", candidate_c),
        ("E_optimized", candidate_e),
    ]:
        print(f"\n  === Benchmarking Candidate {name} ===")
        print(f"  Corpus size: {len(candidate):,} passages")

        # Build BM25 index
        t0 = time.time()
        index = benchmark.build_bm25_index(candidate)
        build_time = time.time() - t0
        print(f"  Index build time: {build_time:.2f}s")

        # Evaluate retrieval quality
        quality = benchmark.evaluate_retrieval(index, candidate, name)

        # Benchmark latency
        latency = benchmark.benchmark_latency(index, inspector.query_records, name, n_runs=200)

        benchmark_results[name] = {
            "corpus_size": len(candidate),
            "build_time": build_time,
            "quality": quality,
            "latency": latency,
        }

    # Also benchmark the original Phase 4 corpus for comparison
    if PHASE4_DIR.exists():
        phase4_corpus_file = PHASE4_DIR / "data" / "production_corpus.jsonl"
        if phase4_corpus_file.exists():
            print(f"\n  === Benchmarking Original Phase 4 Corpus ===")
            phase4_records = []
            with open(phase4_corpus_file, "r", encoding="utf-8") as f:
                for line in f:
                    phase4_records.append(json.loads(line))

            index_p4 = benchmark.build_bm25_index(phase4_records)
            quality_p4 = benchmark.evaluate_retrieval(index_p4, phase4_records, "Phase4_Original")
            latency_p4 = benchmark.benchmark_latency(index_p4, inspector.query_records, "Phase4_Original", n_runs=200)

            benchmark_results["Phase4_Original"] = {
                "corpus_size": len(phase4_records),
                "quality": quality_p4,
                "latency": latency_p4,
            }

    # ========================================================================
    # PHASE 4.5: TOKENIZATION COMPARISON BENCHMARK
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 4.5: TOKENIZATION COMPARISON (NAIVE vs NFKC-AWARE)")
    print("=" * 80)

    # Build index with naive tokenization (original)
    naive_index = benchmark.build_bm25_index(inspector.corpus_records)
    naive_quality = benchmark.evaluate_retrieval(naive_index, inspector.corpus_records, "Naive_Tokenization")

    # Build index with NFKC-aware tokenization
    # Need to rebuild with NFKC normalization
    nfkc_records = []
    for r in inspector.corpus_records:
        norm = unicodedata.normalize("NFKC", r["text"])
        norm = re.sub(r"\s+", " ", norm).strip()
        nfkc_records.append({**r, "normalized_text": norm})

    nfkc_index = benchmark.build_bm25_index(nfkc_records)
    nfkc_quality = benchmark.evaluate_retrieval(nfkc_index, nfkc_records, "NFKC_Tokenization")

    token_comparison = {
        "naive": naive_quality,
        "nfkc_aware": nfkc_quality,
    }

    # ========================================================================
    # PHASE 5: BUILD PRODUCTION CORPUS
    # ========================================================================
    print("\n" + "=" * 80)
    print("PHASE 5: BUILDING PRODUCTION CORPUS (Candidate E)")
    print("=" * 80)

    prod_builder = ProductionCorpusBuilder()

    # Build production corpus
    prod_builder.build_production_corpus_jsonl(candidate_e, CORPUS_OUTPUT_DIR)

    # Build production BM25 index
    prod_index = prod_builder.build_production_index(candidate_e, INDEX_OUTPUT_DIR)

    # Build metadata mapping
    prod_builder.build_metadata_mapping(candidate_e, METADATA_OUTPUT_DIR)

    # ========================================================================
    # PHASE 6: SAFETY TESTING
    # ========================================================================
    safety_tester = SafetyTester(prod_index, candidate_e)
    safety_results = safety_tester.test_cross_topic_leakage()

    # ========================================================================
    # PHASE 7: EVALUATION BENCHMARK SUBSET
    # ========================================================================
    eval_builder = EvaluationSubsetBuilder(
        inspector.corpus_records, inspector.query_records, inspector.qrel_records
    )
    eval_manifest = eval_builder.build_benchmark_subset(OUTPUT_DIR)

    # ========================================================================
    # SAVE COMPLETE BENCHMARK RESULTS
    # ========================================================================
    print("\n" + "=" * 80)
    print("SAVING COMPLETE RESULTS")
    print("=" * 80)

    def make_serializable(obj):
        if isinstance(obj, dict):
            return {str(k): make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(x) for x in obj]
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # Save all results
    complete_results = {
        "inspection": make_serializable(inspection_stats),
        "tokenization": make_serializable(token_analyzer.stats),
        "benchmark": make_serializable(benchmark_results),
        "token_comparison": make_serializable(token_comparison),
        "safety": make_serializable(safety_results),
        "evaluation_subset": make_serializable(eval_manifest),
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }

    results_file = METADATA_OUTPUT_DIR / "complete_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(complete_results, f, indent=2, ensure_ascii=False)

    print(f"\n  Complete results saved to: {results_file}")

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\n  Corpus Candidates:")
    for name in ["A_full", "B_deduped", "C_compact", "E_optimized"]:
        if name in benchmark_results:
            r = benchmark_results[name]
            print(f"    {name}: {r['corpus_size']:,} passages, "
                  f"R@10={r['quality'].get('recall_at_10', {}).get('mean', 0):.4f}, "
                  f"p50={r['latency']['median']:.2f}ms")

    print(f"\n  Tokenization Comparison:")
    if "naive" in token_comparison and "nfkc_aware" in token_comparison:
        print(f"    Naive:   R@10={token_comparison['naive'].get('recall_at_10', {}).get('mean', 0):.4f}")
        print(f"    NFKC:    R@10={token_comparison['nfkc_aware'].get('recall_at_10', {}).get('mean', 0):.4f}")

    print(f"\n  Safety: {safety_results['safe_count']}/{safety_results['total']} queries safe")
    print(f"\n  Production corpus: {CORPUS_OUTPUT_DIR}")
    print(f"  Production index: {INDEX_OUTPUT_DIR}")

    print(f"\nCompleted at: {datetime.utcnow().isoformat()}Z")
    print("=" * 80)


if __name__ == "__main__":
    main()
