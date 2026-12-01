"""Search the bundled product reviews from the command line."""

import argparse
from textwrap import shorten

from corpus import load_reviews
from engine import SearchIndex


def main() -> None:
    parser = argparse.ArgumentParser(description='영어 제품 리뷰 본문을 검색합니다.')
    parser.add_argument('--query', required=True, help='영어 검색어 (예: "battery life")')
    parser.add_argument('--topk', type=int, default=5, help='최대 결과 개수 (기본 5)')
    parser.add_argument('--method', choices=('tfidf', 'inverted', 'bm25'), default='tfidf')
    args = parser.parse_args()
    if args.topk < 1:
        parser.error('--topk는 1 이상이어야 합니다.')

    reviews = load_reviews()
    index = SearchIndex([review.text for review in reviews])
    matches = index.rank(args.query, topk=args.topk, method=args.method)
    if not matches:
        print('일치하는 리뷰가 없습니다.')
        return
    for rank, (row, score) in enumerate(matches, start=1):
        review = reviews[row]
        snippet = shorten(review.text, width=110, placeholder='…')
        print(f'{rank}. [{score:.4f}] {review.doc_id}  {snippet}')


if __name__ == '__main__':
    main()
