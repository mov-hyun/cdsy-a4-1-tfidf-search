"""Build reviews.tsv from the pinned UCI Sentiment Labelled Sentences ZIP."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile


ZIP_SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
MEMBER = "sentiment labelled sentences/amazon_cells_labelled.txt"
MEMBER_SHA256 = "47003fc0a0d4840b00e96e715b6189bad09e7443a3da41c4cbe12ffc79f86ae3"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "reviews.tsv"
LABELS = {"0": "negative", "1": "positive"}

# Original, one-based line numbers in the verified file. Reasons describe the
# concern without copying information from an excluded sentence into the TSV.
REVIEW_EXCLUSIONS = {
    1: "작성자가 언급한 사용 국가",
    25: "가족의 구매·사용 경험",
    32: "작성자가 밝힌 신체적 민감성",
    68: "작성자가 밝힌 안경 착용 여부",
    72: "작성자 개인 차량의 구체적인 차종",
    111: "배우자와 통화한 경험",
    146: "작성자가 밝힌 친족과의 관계",
    177: "배우자 소유 기기와 사용 경험",
    280: "작성자 가족의 사용 경험",
    354: "통화 품질을 평가한 구체적 도시",
    376: "작성자가 경험한 통증",
    453: "작성자와 동료의 사용 경험",
    501: "특정 도시에서의 통근",
    505: "작성자가 밝힌 안경 착용 여부",
    558: "가족·지인의 구매·사용 경험",
    612: "특정 인물의 활동명",
    613: "장시간 착용 후 통증 유무",
    629: "작성자가 경험한 신체 상처",
    632: "작성자 본인의 다른 게시물 추적 단서",
    712: "배우자 소유 기기와 사용 경험",
    742: "작성자가 평가한 사용 지역",
    758: "자녀의 사용 경험",
    834: "가족의 소유 기기",
    874: "가족의 사용 경험",
    887: "작성자가 언급한 신체 불편감",
    915: "배우자 소유 기기와 사용 경험",
    947: "가족 대상 구매 및 특정 기념일",
    964: "작성자의 구체적인 근무 환경",
    967: "작성자와 가까운 사람의 사용 경험",
    992: "제품 사용 시 통증",
}


def duplicate_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("'", "").replace("’", "")
    return tuple(re.findall(r"[^\W_]+", text))


def prepare(archive_path, output_path, audit=False):
    if sha256(archive_path.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("UCI ZIP SHA-256 mismatch")
    with ZipFile(archive_path) as archive:
        source = archive.read(MEMBER)
    if sha256(source).hexdigest() != MEMBER_SHA256:
        raise ValueError("Amazon member SHA-256 mismatch")

    rows, seen, exclusions = [], {}, Counter()
    for line_id, line in enumerate(source.decode("utf-8").splitlines(), start=1):
        doc_id = f"amazon-{line_id:04d}"
        text, sep, raw_label = line.rpartition("\t")
        if line.strip() and (not sep or raw_label not in LABELS):
            raise ValueError(f"Malformed source row: {doc_id}")
        text = text.strip()
        key = duplicate_key(text)
        if not text:
            reason, kind = "빈 행 또는 빈 본문", "empty"
        elif line_id in REVIEW_EXCLUSIONS:
            reason, kind = REVIEW_EXCLUSIONS[line_id], "review"
        elif key in seen:
            first_id, first_label = seen[key]
            if raw_label != first_label:
                raise ValueError(f"Conflicting duplicate labels: {first_id}, {doc_id}")
            reason, kind = f"표기 정규화 후 {first_id} 행과 동일", "duplicate"
        else:
            seen[key] = doc_id, raw_label
            rows.append((doc_id, LABELS[raw_label], text))
            continue
        exclusions[kind] += 1
        if audit:
            print(f"{doc_id}\t{reason}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("doc_id", "label", "text"))
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows: {dict(Counter(row[1] for row in rows))}")
    print(f"Excluded {sum(exclusions.values())} rows: {dict(exclusions)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official UCI dataset ZIP")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", action="store_true", help="Print excluded IDs and reasons")
    args = parser.parse_args()
    prepare(args.archive, args.output, args.audit)
