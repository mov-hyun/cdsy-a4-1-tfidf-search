# Amazon 제품 리뷰 문장 951개

`reviews.tsv`는 UCI의 *Sentiment Labelled Sentences* 중 휴대전화와 액세서리에 대한 영어 Amazon 리뷰 문장을 정제한 파일이다. 원 연구진은 감정이 뚜렷한 문장을 골라 긍정과 부정으로 표시했다. 한 행은 리뷰에서 발췌한 한 문장이다. 원자료에 작성자 ID, 제품 ID, 리뷰 ID가 없어 작성자·제품·리뷰 단위의 분리는 검증할 수 없다. [UCI 데이터 설명 및 배포](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)

## 출처와 이용 조건

- 원 데이터는 Dimitrios Kotzias (2015), *Sentiment Labelled Sentences* [Dataset], UCI Machine Learning Repository이다. UCI가 명시한 라이선스는 CC BY 4.0이다. [데이터 DOI](https://doi.org/10.24432/C57604) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- 원 연구는 Dimitrios Kotzias, Misha Denil, Nando de Freitas, Padhraic Smyth (2015), “From Group to Individual Labels Using Deep Features”, KDD '15, 597–606이다. [논문 DOI](https://doi.org/10.1145/2783258.2783380)
- 2026년 12월 1일 공식 ZIP에서 `sentiment labelled sentences/amazon_cells_labelled.txt`를 추출했다. 이번 가공본은 행을 선별하고 원본 행 번호로 문서 ID를 부여했으며 숫자 감정 코드를 영문 라벨로 바꿨다. 최종 파일의 영어 문장과 감정값은 각 원본 행과 대조했다. [공식 ZIP](https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip)

## 선정과 검토

| 단계 | 긍정 | 부정 | 합계 |
| --- | ---: | ---: | ---: |
| Amazon 원본 | 500 | 500 | 1,000 |
| 내용 검토 후 | 484 | 486 | 970 |
| 중복 제거 후 | 473 | 478 | 951 |

원문 1,000행을 문맥 단위로 검토했다. 빈 행과 빈 본문은 0건이었다. 특정 인물의 활동명, 통증·상처, 안경 착용, 가족·동료의 경험, 이용 지역·근무 환경, 개인 차량 차종, 같은 작성자의 다른 게시물을 찾을 단서 등이 담긴 30행을 제외했다. 제품명·제조사명·모델 번호는 본문에 보존했다. 최종본에서 이메일, 북미 전화번호, 웹 주소·계정 핸들 형식도 검사해 일치 항목이 0건임을 확인했다. 30행의 개별 사유는 [정제 스크립트](../scripts/prepare_data.py)의 `REVIEW_EXCLUSIONS`에서 확인할 수 있다.

학습·시험 분할에 앞서 970행 전체에서 동일 문장을 한 번만 남겼다. 원문까지 일치하는 중복이 10행, 대소문자·문장부호 등을 통일한 뒤 추가로 확인된 중복이 9행이었다. 비교할 때는 유니코드 NFKC와 소문자 변환, 아포스트로피 제거를 거쳐 글자·숫자로 이루어진 단어의 순서를 대조했다. 각 그룹에서 원본 행 번호가 가장 작은 문장을 유지했다. 비교용 변환은 저장되는 리뷰 문장에 적용하지 않았다.

## 파일 형식과 재현

UTF-8 탭 구분 파일의 열은 `doc_id`, `label`, `text` 순서이다. `amazon-0002`는 원본 2번째 행을 뜻한다. `positive`와 `negative`는 원본 코드 1과 0에 각각 대응한다. 본문에 따옴표가 있을 수 있어 Python에서는 `csv.DictReader(file, delimiter="\t")`로 읽는다.

프로젝트 루트에서 다음 명령을 실행하면 Python 표준 라이브러리로 같은 파일이 생성된다. `--audit`는 제외한 모든 문서 ID와 사유를 출력하며, 중복을 제외한 행에는 유지한 문서 ID도 표시한다.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o /tmp/uci-sentiment-331.zip
python3 scripts/prepare_data.py /tmp/uci-sentiment-331.zip --audit
```

| 파일 | SHA-256 |
| --- | --- |
| UCI 배포 ZIP | `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343` |
| ZIP 안의 Amazon 텍스트 | `47003fc0a0d4840b00e96e715b6189bad09e7443a3da41c4cbe12ffc79f86ae3` |
| 제출용 reviews.tsv | `7d595bb419af224225c17bef620944ebfe4290cfdf8601adb28220a1450ac5c4` |
