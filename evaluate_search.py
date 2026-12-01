"""Compare rankers on twelve fixed known-item queries and time TF-IDF retrieval."""

import csv
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from corpus import load_reviews
from engine import SearchIndex


ROOT = Path(__file__).resolve().parent
TOPK = 5
ROUNDS = 21


def measure_latency(index, queries):
    methods = ('tfidf', 'inverted')
    times = {method: [] for method in methods}
    for method in methods:
        for item in queries:
            index.rank(item['query'], topk=TOPK, method=method)
    for trial in range(ROUNDS):
        # Alternate which implementation gets the first timed batch.
        for method in (methods if trial % 2 == 0 else methods[::-1]):
            start = perf_counter_ns()
            for item in queries:
                index.rank(item['query'], topk=TOPK, method=method)
            elapsed = perf_counter_ns() - start
            times[method].append(elapsed / 1e6 / len(queries))
    return {method: round(median(values), 4) for method, values in times.items()}


def main():
    reviews = load_reviews()
    texts = [review.text for review in reviews]
    with (ROOT / 'data' / 'search_queries.tsv').open(encoding='utf-8', newline='') as source:
        queries = list(csv.DictReader(source, delimiter='\t'))
    doc_ids = {review.doc_id for review in reviews}
    if not queries or any(item['target_doc_id'] not in doc_ids for item in queries):
        raise ValueError('검색 평가용 목표 문서를 데이터에서 찾을 수 없습니다.')

    scores_by_method = {}
    ranks_by_query = [dict(item, rankings={}) for item in queries]
    for tf in ('raw', 'log', 'double'):
        index = SearchIndex(texts, tf=tf)
        methods = ('tfidf', 'bm25') if tf == 'raw' else ('tfidf',)
        for method in methods:
            name = tf if method == 'tfidf' else method
            target_ranks = []
            for item in ranks_by_query:
                matches = index.rank(item['query'], topk=TOPK, method=method)
                if tf == 'raw' and method == 'tfidf':
                    inverted = index.rank(item['query'], topk=TOPK, method='inverted')
                    if ([row for row, _ in matches] != [row for row, _ in inverted]
                            or not np.allclose([s for _, s in matches], [s for _, s in inverted],
                                               rtol=0, atol=1e-12)):
                        raise AssertionError(f"역색인과 전체 스캔 결과 불일치: {item['query']}")
                ids = [reviews[row].doc_id for row, _ in matches]
                rank = ids.index(item['target_doc_id']) + 1 if item['target_doc_id'] in ids else None
                item['rankings'][name] = {'target_rank': rank, 'top5_ids': ids}
                target_ranks.append(rank)
            hits = sum(rank is not None for rank in target_ranks)
            scores_by_method[name] = {
                'hits': hits,
                'hit_at_5': hits / len(queries),
                'mrr_at_5': sum(1 / rank for rank in target_ranks if rank) / len(queries),
            }
        if tf == 'raw':
            latency = measure_latency(index, queries)

    report = {
        'queries': len(queries), 'documents': len(reviews), 'topk': TOPK,
        'metrics': scores_by_method, 'raw_tfidf_inverted_top5_agreement': len(queries),
        'timing': {
            'python': platform.python_version(), 'platform': platform.system(),
            'architecture': platform.machine(), 'numpy': np.__version__, 'rounds': ROUNDS,
            'median_batch_ms_per_query': latency,
        },
        'per_query': ranks_by_query,
    }
    out = ROOT / 'results' / 'retrieval.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for method, score in scores_by_method.items():
        print(f"{method:7} Hit@5={score['hit_at_5']:.4f}  MRR@5={score['mrr_at_5']:.4f}")
    print('Raw TF-IDF vs inverted: all top-5 IDs and scores match.')
    print('Median ms/query:', latency)


if __name__ == '__main__':
    main()
