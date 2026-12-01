# NumPy로 만드는 TF-IDF 문서 검색기

영어 제품 리뷰 951개에서 원하는 내용을 찾고, 같은 리뷰의 긍정·부정을 분류한다. `battery life`를 검색하면 배터리가 오래간다는 칭찬과 금방 닳는다는 불평이 함께 나온다. 두 문장 모두 검색에는 적합하지만 감정은 정반대다. 이 차이를 검색 순위와 분류 오류로 살펴봤다.

## 1. 구현 요약

### 실행 방법

Python 3.10 이상을 사용한다. 실험 환경은 Python 3.12.16이다. 정제한 데이터가 저장소에 포함되어 있어 패키지 설치 후에는 오프라인으로 실행할 수 있다.

```sh
git clone https://github.com/mov-hyun/cdsy-a4-1-tfidf-search.git
cd cdsy-a4-1-tfidf-search
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --query "battery life" --topk 5
```

```text
1. [0.8881] amazon-0373  Battery life is also great!
2. [0.8166] amazon-0815  Battery has no life.
3. [0.6984] amazon-0266  Battery life is real good.
4. [0.6034] amazon-0577  The battery life is highly unacceptable.
5. [0.5749] amazon-0813  Battery charge-life is quite long.
```

```sh
python main.py --query "battery life" --method inverted
python main.py --query "battery life" --method bm25
python evaluate.py                 # sklearn 수치 대조, 분류 지표, 혼동 행렬 생성
python evaluate_search.py          # TF 변형·BM25 검색 평가, 역색인 일치·시간 측정
python -m unittest discover -s tests -v
```

### 데이터와 전처리

UCI *Sentiment Labelled Sentences*의 Amazon 휴대전화·액세서리 리뷰에서 원본 한 행을 한 문서로 삼았다. 긍정 500개와 부정 500개에서 개인·건강·위치·가족 관련 단서가 있는 30행과 중복 19행을 제외했다. 검색과 분류에 사용한 951행은 **긍정 473개, 부정 478개**다. 문서 ID는 원본 행 번호여서 검색 결과를 원자료까지 추적할 수 있다. 데이터 라이선스는 CC BY 4.0이다. [UCI 원자료](https://doi.org/10.24432/C57604) · [선별 기준·출처·재현 방법](data/README.md)

| 단계 | 선택한 기준과 이유 |
|---|---|
| 정제 | HTML 엔티티를 복원하고 태그·URL을 제거한다. 소문자로 통일하고 악센트를 정규화해 대소문자나 표기 차이가 별도 단어를 만들지 않게 했다. |
| 토큰화 | 영어 알파벳과 숫자가 연속된 부분(`[a-z0-9]+`)을 한 토큰으로 삼는다. 구두점·하이픈은 경계로 쓰고, `x2` 같은 제품 코드는 보존한다. 영어에서는 공백과 구두점이 단어 경계의 단서다. 한국어에 옮기면 ‘배터리가’와 ‘배터리는’이 분리되므로 조사와 어미를 구분하는 형태소 분석을 검토해야 한다. |
| 불용어 | 관사·대명사·조동사 등 직접 정의한 기능어를 제거한다. `isn't`는 `is not`으로 풀고 `not`을 남긴다. `no`, `never`, `without`도 보존한다. `but` 제거가 감정 판별에 미친 사례는 3절에 있다. |
| 동의어·어형 | 의미를 임의로 합치면 제품 용어나 평가 대상까지 섞일 수 있어 동의어 치환과 어간 추출은 적용하지 않았다. 따라서 `audio`와 `sound`, `charger`와 `chargers`는 서로 다른 열을 쓴다. |

문서와 질의에는 같은 토큰화 함수를 적용한다. 감정 레이블과 문서 ID는 벡터에 넣지 않는다. [전처리·벡터화·검색 구현](engine.py)

### TF-IDF, 코사인 유사도, 분류

문서 $d$에서 단어 $t$가 나온 횟수를 $f_{t,d}$, 전체 문서 수를 $N$, 해당 단어가 한 번이라도 나온 문서 수를 $df_t$라 한다. 기본 TF는 $f_{t,d}$다. IDF는 여러 문서에 흔하게 나오는 단어의 가중치를 낮춘다. 자연로그와 평활화를 사용했다.

$$
\mathrm{idf}_t=1+\ln\left(\frac{1+N}{1+df_t}\right),\qquad
w_{t,d}=\mathrm{tf}_{t,d}\,\mathrm{idf}_t,\qquad
x_d=\frac{w_d}{\lVert w_d\rVert_2}
$$

`fit`은 어휘와 IDF를 학습하고, `transform`은 고정된 열에 단어 빈도를 채워 NumPy로 가중치와 L2 정규화를 계산한다. 영벡터는 그대로 둔다. Log TF는 등장한 단어에 $1+\ln f_{t,d}$, Double TF는 $0.5+0.5 f_{t,d}/\max_u f_{u,d}$를 부여한다. 두 방식 모두 미등장 단어의 TF는 0이며, 최댓값은 학습 어휘에 포함된 단어로 계산한다.

- **검색**은 951개 리뷰를 색인한다. 코사인 유사도는 $q\cdot d/(\lVert q\rVert_2\lVert d\rVert_2)$다. 두 벡터가 이미 L2 정규화되어 있으므로 질의어별 곱을 더하면 된다. 위 실행 예의 1위 문서에서 `battery, life, great` 순서로 질의는 `(0.61533, 0.78827, 0)`, 문서는 `(0.54645, 0.70003, 0.45972)`다. 내적은 약 **0.88806**이다. 양의 점수만 반환하고, 동점은 원본 행 순으로 정렬한다. 전체가 미등록어이거나 불용어이면 결과가 0건이다.
- **분류**는 레이블 비율을 유지해 먼저 8:2로 나눈다(`random_state=42`). 학습 760개(부정 382, 긍정 378)로 어휘 1,483개와 IDF를 구하고, 로지스틱 회귀를 학습했다. 시험 191개(부정 96, 긍정 95)는 학습한 변환기와 모델로만 평가했다. 세 TF 실험 모두 같은 분할과 설정을 사용했다(`solver="liblinear", C=1, max_iter=1000, random_state=42`). [분류·검증 코드](evaluate.py)

## 2. 검증과 실험 결과

### NumPy와 scikit-learn 수치 대조

두 구현이 전체 문서에서 각자 어휘를 학습하도록 한 뒤 단어를 기준으로 열을 맞춰 **951 × 1,710 행렬의 모든 원소**를 비교했다. `TfidfVectorizer` 설정은 `tokenizer=tokenize, token_pattern=None, preprocessor=None, lowercase=False, use_idf=True, smooth_idf=True, norm="l2", dtype=float64`이며 unigram을 사용했다. 이 검증에는 전체 데이터를 사용하고, 분류할 때에는 변환기를 학습 세트에서 새로 맞춘다. [검증 로그](results/validation.txt)

| TF | sklearn의 sublinear_tf | 최대 절대오차 | 평균 절대오차 | 허용 오차 1e-6 |
|---|---|---:|---:|---|
| Raw | False | 2.22e-16 | 4.05e-20 | 통과 |
| Log | True | 2.22e-16 | 4.14e-20 | 통과 |

두 경우 IDF 자체의 최대 절대오차는 0이었다. Double TF는 손으로 계산한 작은 행렬과 대조하는 단위 테스트에 포함했다. [단위 테스트](tests/test_engine.py)

### 긍정·부정 분류

| TF | 정확도 | Macro-F1 | 오류 / 시험 문서 |
|---|---:|---:|---:|
| Raw (기본선) | 0.7539 | 0.7493 | 47 / 191 |
| Log | 0.7539 | 0.7500 | 47 / 191 |
| Double | 0.7539 | 0.7500 | 47 / 191 |

정확도는 전체 정답 비율이고, Macro-F1은 긍정과 부정 각각의 F1(정밀도와 재현율의 조화평균)을 같은 비중으로 평균한 값이다. 기본선은 부정 리뷰 96개 중 85개, 긍정 리뷰 95개 중 59개를 맞혔다. 긍정을 부정으로 판단한 경우가 36개로 반대 방향의 11개보다 많다. Log와 Double에서는 긍정 정답이 하나 늘고 부정 정답이 하나 줄었다. 951개 중 전처리 후 같은 단어가 두 번 이상 나오는 리뷰는 91개뿐이다. 나머지 860개는 세 방식의 문서 벡터가 같아 TF 변형이 영향을 줄 여지가 작다. [시험 문서별 예측·분류 지표](results/classification.json)

![실제 레이블이 행, 예측이 열인 세 가지 TF 방식의 혼동 행렬](results/confusion_matrix.png)

### 검색 방식 비교

질의를 만들기 전에 최종 TSV의 6번째 문서부터 80행 간격으로 목표 리뷰 12개를 골랐다. 각 문장을 읽고 사용자가 입력할 법한 영어 질의로 바꾼 뒤 순위를 계산했다. **Hit@5**는 지정한 리뷰가 5위 안에 든 질의 비율이고, **MRR@5**는 그 리뷰의 순위 역수 평균이다(5위 밖은 0). 같은 내용의 다른 문서도 좋은 답일 수 있으므로, 이 지표는 지정 문서를 다시 찾는 능력을 측정한다. [고정 질의·목표 ID](data/search_queries.tsv) · [질의별 상위 5개와 측정값](results/retrieval.json)

| 검색 방식 | 목표 리뷰 발견 | Hit@5 | MRR@5 |
|---|---:|---:|---:|
| Raw TF-IDF | 10 / 12 | 0.8333 | 0.7917 |
| Log TF-IDF | 10 / 12 | 0.8333 | 0.7917 |
| Double TF-IDF | 10 / 12 | 0.8333 | 0.7917 |
| BM25 | 11 / 12 | 0.9167 | 0.8500 |

BM25에서는 $L_d$를 전처리 후 문서 길이, $\bar L$을 평균 길이로 두고 $k_1=1.5$, $b=0.75$를 사용한다. 각 질의어의 기여는 아래와 같고, 반복된 질의어는 등장 횟수만큼 더한다.

$$
\ln\left(1+\frac{N-df_t+0.5}{df_t+0.5}\right)
\frac{f_{t,d}(k_1+1)}{f_{t,d}+k_1(1-b+b L_d/\bar L)}
$$

`returned because of rubber smell`에서 목표 문서 `amazon-0255`는 Raw TF-IDF 2위, BM25 1위였다. `excellent audio quality`의 목표 `amazon-0759`는 TF-IDF에서는 5위 밖, BM25에서는 5위였다. 반면 `expensive product difficult to use`의 목표 `amazon-0091`은 비싸고 쓰기 어렵다는 뜻을 `costs as much`, `greater ease`로 표현한다. 네 방식 모두 상위 5개에서 놓쳤다. 공통 단어인 `product`만으로는 가격과 사용성을 표현하는 단어의 차이를 메우기 어렵다.

### 전체 스캔과 역색인

전체 스캔은 고유한 유효 질의어 $m$개의 열을 모든 $N$개 문서에서 읽는다. 점수 계산량은 $O(Nm)$이다. 역색인은 **단어 → 그 단어가 등장한 문서 행 번호와 가중치 목록**을 저장해 $O(\sum_{t\in q}df_t)$개의 항목을 읽는다. 일치 문서가 $C$개일 때 두 구현 모두 상위 $k$개 추출에는 최대 $O(C\log k)$가 추가된다($k\ge 2$). 수식 비교를 위해 이 구현은 밀집 행렬과 역색인을 모두 메모리에 보유한다.

12개 질의 모두 두 방식의 상위 5개 ID와 점수가 일치했다(점수 허용오차 1e-12). macOS arm64에서 색인 구축을 제외하고, 예열 후 12개 질의를 한 묶음으로 21회 측정했다. 질의당 평균 시간의 중앙값은 전체 스캔 약 **0.027ms**, 역색인 약 **0.024ms**였다. 이 규모에서는 차이가 작고 실행 환경에 따라 바뀐다. [측정 코드](evaluate_search.py) · [실행 환경과 시간 중앙값](results/retrieval.json)

## 3. 한계와 개선 방향

### 오분류를 실제 단어 기여도로 읽기

로지스틱 회귀는 절편에 각 단어의 `TF-IDF × 학습 계수`를 더한다. 합이 양수이면 긍정, 음수이면 부정이다. 아래 값은 기본선이 틀린 시험 문서에서 계산했다. [47개 오분류의 원문·점수·미등록 단어](results/classification.json)

| 문서와 원문 일부 | 실제 → 예측 | 어떤 단서가 작용했나 |
|---|---|---|
| `amazon-0420` · “breaks really easy” | 부정 → 긍정 | 쉽게 **부러진다**는 불평인데 `easy`가 +0.553, `breaks`가 −0.084였다. `easy`가 어떤 동작을 수식하는지 벡터에 담기지 않는다. |
| `amazon-0575` · “no trouble accessing the Internet” | 긍정 → 부정 | `no`와 `trouble`이 각각 −0.133, −0.143을 더했다. 부정어를 보존해도 ‘문제없다’라는 두 단어의 결합을 학습할 수 없다. |
| `amazon-0668` · “Looks good in the picture, but … a huge disappointment” | 부정 → 긍정 | `good`의 +0.726이 `disappointment`의 −0.403보다 컸다. `but`를 제거했고, 뒤 절이 최종 평가라는 순서 정보도 사라졌다. |
| `amazon-0441` · “Very Displeased.” | 부정 → 긍정 | 핵심 감정어 `displeased`가 훈련 어휘에 없었다. 남은 `very`의 기여도 +1.114만 반영됐다. |
| `amazon-0303` · “Someone shouldve invented this sooner.” | 긍정 → 부정 | 더 일찍 나왔으면 좋았을 제품이라는 간접 칭찬이다. 전처리 후 네 단어 모두 미등록이어서 벡터가 0이 되었고 절편 −0.255가 예측을 결정했다. |
| `amazon-0024` · “three days without charging” | 긍정 → 부정 | 사흘 동안 충전하지 않아도 됐다는 배터리 칭찬이다. `without`(+0.111), `days`(−0.183), `charging`(−0.077)이 따로 반영되어 사용 기간이 길수록 좋다는 관계를 놓쳤다. |

### 무엇을 더 학습해야 할까

- **어순과 부정의 범위** — `phone charges battery`와 `battery charges phone`은 같은 단어를 한 번씩 써서 같은 벡터가 된다. 다음 실험에서는 `no trouble`, `breaks easily` 같은 인접 단어쌍을 추가하고, `but` 보존 여부를 학습 데이터 안의 검증 세트에서 비교할 수 있다.
- **어휘와 일반화** — 활용형·동의어가 달라지면 검색 후보에서 빠지고, 훈련에서 본 적 없는 감정어는 분류에 기여할 수 없다. 문자 n-gram은 철자·어형 변화를, 문장 임베딩은 같은 뜻을 다른 단어로 표현한 경우를 다루는 후속 비교 대상으로 삼을 수 있다.
- **평가 범위** — 표기 중복을 제거한 뒤에도 불용어를 지우면 시험 리뷰 2개가 학습 리뷰와 같은 단어 빈도를 갖는다. 예를 들어 “Works for me.”와 “(It works!)”는 모두 `works` 하나만 남는다. 재학습 없이 두 시험 문서를 빼면 Raw 정확도는 0.7513(142/189), Macro-F1은 0.7457이다. 원 데이터에는 작성자·제품 ID가 없고 감정이 뚜렷한 리뷰를 선별했으므로, 다른 제품군·중립 리뷰에서의 성능은 별도 평가가 필요하다. 검색도 앞으로는 실제 이용자 질의에 여러 관련 문서를 표시해 평가 범위를 넓힐 수 있다.
