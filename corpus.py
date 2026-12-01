"""Read the bundled, reviewed subset of UCI product-review sentences."""

import csv
from dataclasses import dataclass
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent / 'data' / 'reviews.tsv'


@dataclass(frozen=True)
class Review:
    doc_id: str
    label: str
    text: str


def load_reviews() -> list[Review]:
    with DATA_PATH.open(encoding='utf-8', newline='') as source:
        return [Review(**row) for row in csv.DictReader(source, delimiter='\t')]
