"""Check review meanings in the top five results of paired raw TF-IDF queries."""

import csv
import json
from pathlib import Path

from corpus import load_reviews
from engine import SearchIndex, tokenize


ROOT = Path(__file__).resolve().parent
TOPK = 5
# The sense and the narrower information need are held fixed for each pair.
CASES = (
    ("light", "light weight", "weight", "weight"),
    ("light", "light sensor", "optical", "sensor"),
    ("free", "hands free", "hands_free", "hands_free"),
    ("free", "free shipping", "zero_cost", "free_shipping"),
)
POLICY = {
    "model": "모든 질의에 같은 951개 문서와 Raw TF-IDF 코사인 색인을 사용한다. 문맥어만 추가한다.",
    "scope": "두 단어의 뜻이 실제로 섞이는 사례를 골랐다. 말뭉치 전체 성능의 표본 추정치는 아니다.",
    "review": "Codex가 원문을 읽고 작성한 문장별 문맥 판정이다. 독립된 사람 평가자의 판정은 없다.",
    "coverage": "각 표제어가 토큰으로 등장하는 모든 문서와 여섯 질의의 Top-5 합집합을 판정했다.",
    "sense": "weight=기기의 가벼움, optical=물리적인 빛(발광·감지), hands_free=기기를 손에 들지 않고 사용, zero_cost=비용 없음.",
    "intent": "sensor=광센서에 대한 설명, free_shipping=배송비 무료. weight와 hands_free는 해당 의미 자체가 요구사항이다.",
    "scoring": "동일 의도 기준으로 전후를 비교한다. 분자는 해당 의미 또는 구체적 의도가 문장으로 확인되는 결과 수이고 분모는 항상 다섯 자리다.",
    "edge_cases": "표제어가 없는 결과도 같은 기준으로 읽는다. 둘 이상의 뜻이 명확하면 모두 표시하고 각 지표에서 문서당 한 번만 센다. 뜻을 결정할 수 없으면 uncertain, 관련 근거가 없으면 none으로 두고 둘 다 분모에 포함한다.",
}


def load_judgments():
    with (ROOT / "data" / "sense_judgments.tsv").open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t")
        judgments = {}
        for row in rows:
            key = row["term"], row["doc_id"]
            if key in judgments:
                raise ValueError(f"Duplicate judgment: {key}")
            judgments[key] = {
                "senses": row["senses"].split("|"),
                "intents": row["intents"].split("|"),
                "reason_ko": row["reason_ko"],
            }
    return judgments


def count_matches(ranking, field, label):
    ranks = [entry["rank"] for entry in ranking if label in entry[field]]
    return {"matches": len(ranks), "denominator": TOPK, "precision_at_5": len(ranks) / TOPK,
            "relevant_ranks": ranks}


def main():
    reviews = load_reviews()
    index = SearchIndex([review.text for review in reviews])
    judgments = load_judgments()
    tokens = [set(tokenize(review.text)) for review in reviews]
    terms = sorted({term for term, _, _, _ in CASES})
    occurrences = {
        term: [r.doc_id for r, words in zip(reviews, tokens) if term in words] for term in terms
    }
    required = {(term, doc_id) for term, ids in occurrences.items() for doc_id in ids}
    rankings, comparisons = {}, []
    for term, expanded, sense, intent in CASES:
        comparison = {"term": term, "context_query": expanded, "sense": sense, "intent": intent}
        for stage, query in (("before", term), ("after", expanded)):
            if query not in rankings:
                ranking = []
                for rank, (row, score) in enumerate(index.rank(query, topk=TOPK), 1):
                    review = reviews[row]
                    key = term, review.doc_id
                    if key not in judgments:
                        raise ValueError(f"Read this new result and provide a judgment: {key}")
                    required.add(key)
                    ranking.append({
                        "rank": rank, "doc_id": review.doc_id, "score": score,
                        "text": review.text, "contains_term": term in tokens[row],
                        **judgments[key],
                    })
                rankings[query] = ranking
            comparison[stage] = {
                "query": query,
                "sense": count_matches(rankings[query], "senses", sense),
                "intent": count_matches(rankings[query], "intents", intent),
            }
        comparisons.append(comparison)
        print(f"{term} -> {expanded}: "
              f"sense {comparison['before']['sense']['matches']}/{TOPK} -> "
              f"{comparison['after']['sense']['matches']}/{TOPK}; "
              f"intent ranks {comparison['before']['intent']['relevant_ranks']} -> "
              f"{comparison['after']['intent']['relevant_ranks']}")
    if set(judgments) != required:
        raise ValueError(f"Review the judgment pool: {sorted(set(judgments) ^ required)}")
    report = {"policy": POLICY, "topk": TOPK, "documents": len(reviews),
              "term_occurrences": occurrences, "comparisons": comparisons, "rankings": rankings}
    output = ROOT / "results" / "sense_analysis.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
