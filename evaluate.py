"""Validate the NumPy vectorizer and evaluate three TF definitions on one fixed split."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from corpus import load_reviews
from engine import Tfidf, tokenize

matplotlib.use("Agg")
from matplotlib import pyplot as plt


RESULTS = Path(__file__).resolve().parent / "results"
LABELS = ["negative", "positive"]
MODES = ("raw", "log", "double")
SEED = 42
TOLERANCE = 1e-6
MODEL_PARAMS = {"solver": "liblinear", "C": 1.0, "max_iter": 1000, "random_state": SEED}


def storage_summary(n_docs, n_terms, nonzero, dense_bytes):
    """Estimate the NumPy buffers using SearchIndex's row, TF-IDF and BM25 layout."""
    cells = n_docs * n_terms
    mean_terms = nonzero / n_docs
    row_bytes = np.dtype(np.intp).itemsize
    weight_bytes = np.dtype(np.float64).itemsize
    bytes_per_posting = row_bytes + 2 * weight_bytes
    posting_bytes = nonzero * bytes_per_posting
    scaled_docs = 1_000_000
    scaled_dense = scaled_docs * n_terms * weight_bytes
    scaled_postings = scaled_docs * mean_terms
    scaled_posting_bytes = scaled_postings * bytes_per_posting
    return [
        "",
        "[raw TF-IDF 희소도와 배열 크기]",
        f"실측 행렬 = {n_docs:,}행 × {n_terms:,}열 = {cells:,}셀",
        f"0이 아닌 값 = {nonzero:,}개 ({nonzero / cells:.6%}), "
        f"0 = {cells - nonzero:,}개 ({(cells - nonzero) / cells:.6%})",
        f"문서당 서로 다른 전처리 단어 수 = 평균 {mean_terms:.6f}개",
        f"밀집 float64 데이터 실측(배치별 ndarray.nbytes 합) = {dense_bytes:,} B "
        f"({dense_bytes / 2**20:.3f} MiB)",
        f"역색인 항목당 배열 데이터 = 문서 행 번호 {row_bytes} B + TF-IDF {weight_bytes} B "
        f"+ BM25 {weight_bytes} B = {bytes_per_posting} B",
        f"역색인 배열 크기 추정 = {nonzero:,}개 × {bytes_per_posting} B = {posting_bytes:,} B "
        f"({posting_bytes / 2**10:.3f} KiB)",
        "",
        f"[{scaled_docs:,}문서 추정]",
        f"어휘 {n_terms:,}개와 위 문서당 평균 고유어 수, 배열 자료형이 유지된다고 가정함.",
        f"밀집 배열 = {scaled_dense:,} B ({scaled_dense / 2**30:.3f} GiB)",
        f"역색인 배열 = 약 {scaled_postings:,.0f}항목 × {bytes_per_posting} B "
        f"≈ {scaled_posting_bytes / 2**20:.3f} MiB",
        f"현재 SearchIndex는 밀집 배열과 역색인을 함께 보관함. 두 값의 합은 "
        f"약 {(scaled_dense + scaled_posting_bytes) / 2**30:.3f} GiB.",
        "이 계산에서는 원문, 어휘 사전, IDF 벡터, Python 객체와 ndarray 헤더, "
        "구축 중의 빈도 행렬과 기타 임시 메모리를 제외함.",
    ]


def validate_vectors(texts):
    """Compare the entire corpus, independently fitting and aligning both vocabularies."""
    lines = [
        f"검증 문서 수 = {len(texts)}",
        "비교 대상 = 직접 구현한 NumPy TF-IDF, sklearn.feature_extraction.text.TfidfVectorizer",
        f"라이브러리 = NumPy {np.__version__}, scikit-learn {sklearn.__version__}",
        "공통 설정 = engine.tokenize, unigram, float64, use_idf=True, smooth_idf=True, norm=l2",
        "sklearn = tokenizer=tokenize, preprocessor=None, lowercase=False, token_pattern=None",
        "각 구현에서 전체 말뭉치의 어휘를 독립적으로 학습하고, 단어를 대조해 같은 열 순서로 정렬함.",
        "평균 절대오차는 값이 0인 셀을 포함한 전체 문서×어휘 행렬을 기준으로 계산함.",
        f"판정 기준 = 행렬 및 IDF의 최대 절대오차가 각각 {TOLERANCE:.0e} 이하",
    ]
    passed = True
    nonzero, dense_bytes = 0, 0
    for mode in ("raw", "log"):
        ours = Tfidf(tf=mode).fit(texts)
        reference = TfidfVectorizer(
            tokenizer=tokenize,
            preprocessor=None,
            lowercase=False,
            token_pattern=None,
            dtype=np.float64,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=(mode == "log"),
        ).fit(texts)
        terms = reference.get_feature_names_out()
        if ours.vocabulary_.keys() != set(terms):
            raise ValueError(f"{mode} TF: 직접 구현과 sklearn의 어휘 집합이 다릅니다.")
        order = [ours.vocabulary_[term] for term in terms]
        idf_error = np.abs(ours.idf_[order] - reference.idf_)
        max_error, total_error = 0.0, 0.0
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            expected = reference.transform(batch).toarray()
            actual = ours.transform(batch)
            if mode == "raw":
                nonzero += np.count_nonzero(actual)
                dense_bytes += actual.nbytes
            absolute_error = np.abs(actual[:, order] - expected)
            max_error = float(np.maximum(max_error, absolute_error.max()))
            total_error += float(absolute_error.sum())
        mean_error = total_error / (len(texts) * len(terms))
        ok = max_error <= TOLERANCE and float(idf_error.max()) <= TOLERANCE
        passed = passed and ok
        lines.extend([
            "",
            f"[{mode} TF] sublinear_tf={mode == 'log'}",
            f"행렬 크기 = {len(texts)} × {len(terms)}",
            f"최대 절대오차 = {max_error:.12e}",
            f"평균 절대오차 = {mean_error:.12e}",
            f"IDF 최대 절대오차 = {idf_error.max():.12e}",
            f"판정 = {'PASS' if ok else 'FAIL'}",
        ])
    lines.extend(storage_summary(len(texts), len(terms), nonzero, dense_bytes))
    return "\n".join(lines) + "\n", passed


def explain_error(review, prediction, score, row, model, vectorizer, terms):
    """Record signed word contributions to the positive-class decision score."""
    active = np.flatnonzero(row)
    coefs = model.coef_[0]
    contributions = row[active] * coefs[active]
    intercept = float(model.intercept_[0])
    if not np.isclose(intercept + contributions.sum(), score, rtol=1e-9, atol=1e-10):
        raise ValueError(f"{review.doc_id}: 단어 기여도 합과 모델 점수가 다릅니다.")

    ordered = sorted(
        (
            {"term": terms[i], "tfidf": float(row[i]), "coefficient": float(coefs[i]),
             "contribution": float(contribution)}
            for i, contribution in zip(active, contributions)
        ),
        key=lambda item: (-item["contribution"], item["term"]),
    )
    unknown = Counter(t for t in tokenize(review.text) if t not in vectorizer.vocabulary_)
    return {
        "doc_id": review.doc_id,
        "text": review.text,
        "actual": review.label,
        "predicted": prediction,
        "decision_score": float(score),
        "intercept": intercept,
        "sum_word_contributions": float(contributions.sum()),
        "top_positive": [item for item in ordered if item["contribution"] > 0][:5],
        "top_negative": [item for item in reversed(ordered) if item["contribution"] < 0][:5],
        "out_of_vocabulary": dict(unknown.most_common()),
    }


def token_counts(text):
    return tuple(sorted(Counter(tokenize(text)).items()))


def find_train_matches(train, test):
    """Find test reviews with an identical bag of preprocessed words in training."""
    training_ids = defaultdict(list)
    for review in train:
        training_ids[token_counts(review.text)].append(review.doc_id)
    matches = {}
    for review in test:
        ids = training_ids.get(token_counts(review.text))
        if ids:
            matches[review.doc_id] = ids
    return matches


def classification_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", labels=LABELS, zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
        "incorrect": int(np.count_nonzero(np.array(actual) != predicted)),
    }


def classify(reviews):
    labels = [review.label for review in reviews]
    if set(labels) != set(LABELS):
        raise ValueError(f"이진 분류에는 {LABELS} 두 레이블이 모두 필요합니다.")
    train_idx, test_idx = train_test_split(
        np.arange(len(reviews)), test_size=0.2, stratify=labels, random_state=SEED
    )
    train = [reviews[i] for i in train_idx]
    test = [reviews[i] for i in test_idx]
    train_texts = [review.text for review in train]
    test_texts = [review.text for review in test]
    y_train = [review.label for review in train]
    y_test = [review.label for review in test]
    rows = [{"doc_id": review.doc_id, "actual": review.label} for review in test]
    matches = find_train_matches(train, test)
    kept = [i for i, review in enumerate(test) if review.doc_id not in matches]
    report = {
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "split": {
            "test_fraction": 0.2, "stratified": True, "random_state": SEED,
            "train_size": len(train), "test_size": len(test),
            "train_label_counts": dict(Counter(y_train)), "test_label_counts": dict(Counter(y_test)),
        },
        "classifier": {"name": "LogisticRegression", "params": MODEL_PARAMS},
        "confusion_labels": LABELS,
        "runs": {},
        "test_predictions": rows,
        "raw_misclassifications": [],
        "token_overlap_sensitivity": {
            "rule": "Remove test rows whose token Counter matches a training row. Reuse the original predictions.",
            "excluded_test_to_train_ids": matches,
            "remaining_test_size": len(kept),
            "runs": {},
        },
    }
    for mode in MODES:
        vectorizer = Tfidf(tf=mode)
        x_train = vectorizer.fit_transform(train_texts)
        x_test = vectorizer.transform(test_texts)
        model = LogisticRegression(**MODEL_PARAMS).fit(x_train, y_train)
        # Use sklearn's sparse scoring path to avoid Accelerate matmul warnings on macOS.
        model.sparsify()
        predictions = model.predict(x_test)
        report["runs"][mode] = {
            "vocabulary_size": len(vectorizer.vocabulary_),
            **classification_metrics(y_test, predictions),
        }
        if kept:
            report["token_overlap_sensitivity"]["runs"][mode] = classification_metrics(
                [y_test[i] for i in kept], predictions[kept]
            )
        for i, prediction in enumerate(predictions.tolist()):
            rows[i][mode] = prediction
        if mode == "raw":
            terms = sorted(vectorizer.vocabulary_, key=vectorizer.vocabulary_.get)
            scores = model.decision_function(x_test)
            model.densify()
            for i in np.flatnonzero(predictions != y_test):
                report["raw_misclassifications"].append(
                    explain_error(
                        test[i], predictions[i], scores[i], x_test[i],
                        model, vectorizer, terms,
                    )
                )
    return report


def plot_matrices(report, path):
    matrices = [np.array(report["runs"][mode]["confusion_matrix"]) for mode in MODES]
    vmax = max(int(matrix.max()) for matrix in matrices)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), layout="constrained")
    for ax, mode, matrix in zip(axes, MODES, matrices):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set(title=f"{mode.capitalize()} TF", xlabel="Predicted class", ylabel="Actual class")
        ax.set_xticks([0, 1], labels=LABELS)
        ax.set_yticks([0, 1], labels=LABELS)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=15,
                    color="white" if count > vmax * 0.55 else "black")
    fig.suptitle(f"Logistic regression on the held-out test set (n={report['split']['test_size']})")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    reviews = load_reviews()
    RESULTS.mkdir(exist_ok=True)
    validation, passed = validate_vectors([review.text for review in reviews])
    (RESULTS / "validation.txt").write_text(validation, encoding="utf-8")
    print(validation)
    if not passed:
        raise SystemExit("TF-IDF 오차가 허용치를 초과했습니다.")
    report = classify(reviews)
    (RESULTS / "classification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_matrices(report, RESULTS / "confusion_matrix.png")
    for mode, metrics in report["runs"].items():
        print(f"{mode:6} accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
