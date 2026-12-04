# MIRACL 한국어: 단어 겹침(TF-IDF / BM25)으로 상위 3개 문서 찾기

## 1. 과제 주제

질문 하나와 그 질문의 **판정된 후보 문서**(정답 + 오답)가 주어졌을 때,
질문과 문서의 **단어 겹침** 점수로 후보 문서의 순위를 매기고 **상위 3개**를 고릅니다.

- 입력: 질문 1개 + 후보 문서 여러 개
- 출력: 관련도가 높은 상위 3개 문서
- 방법: TF-IDF(코사인 유사도), BM25(직접 구현)
- 평가: 판정된 후보 내 **Recall@3**
  - 질문마다 "정답 문서 중 상위 3개에 포함된 비율"을 구하고, 모든 질문에 대해 평균

어휘와 IDF는 **train으로만** 만들고, dev 후보 문서는 그 어휘와 IDF를 **고정한 채** 색인합니다
(dev에는 `fit` 없이 `transform`만 사용).

## 2. 데이터

### 출처

- **MIRACL** (Multilingual Information Retrieval Across a Continuum of Languages)
- Hugging Face: https://huggingface.co/datasets/miracl/miracl
- 라이선스: Apache 2.0
- 사용 언어: 한국어 (`ko`)

### 한국어 데이터 규모

| split | 질문 수 | 판정 수 (정답 + 오답 문서) | 비고 |
|---|---|---|---|
| train | 868 | 12,767 | 어휘·IDF 구축에 사용 |
| dev | 213 | 3,057 | 평가에 사용 |
| testA | 263 | - | 정답 비공개 |
| testB | 1,417 | - | 정답 비공개, 채점 불가 확인 |

각 질문은 다음 항목을 가집니다.

- `query_id`, `query`: 질문 번호와 질문 문장
- `positive_passages`: 사람이 "답이 된다"고 판정한 문서 목록
- `negative_passages`: 사람이 "답이 아니다"라고 판정한 문서 목록
- 각 문서: `docid`, `title`, `text`

### 다운로드 방법

따로 받을 필요가 없습니다. 코드를 처음 실행하면 아래 한 줄이 자동으로 받아 옵니다.

```python
datasets.load_dataset('miracl/miracl', 'ko', trust_remote_code=True)
```

- 처음 실행할 때 한국어 위키백과 코퍼스(약 148만 문단)도 함께 받아서 몇 분 걸릴 수 있습니다.
- 받은 데이터는 캐시 폴더(Windows 기준 `C:\Users\<사용자>\.cache\huggingface`)에 저장되고, 두 번째 실행부터는 다시 받지 않습니다.
- Hugging Face 로그인(토큰)은 필요 없습니다.

## 3. 설치

Anaconda Prompt에서 실행합니다.

```bash
conda create -n dawit python=3.11
conda activate dawit
cd /d <이 폴더 경로>
pip install -r requirements.txt
```

`requirements.txt` 내용:

```
datasets<4.0
scikit-learn
numpy
```

> `datasets` 4.0 이상은 MIRACL의 로딩 스크립트(`miracl.py`)를 지원하지 않아 불러오기가 실패합니다.
> 반드시 4.0 미만을 설치하세요.

## 4. 실행

```bash
conda activate dawit
cd /d <이 폴더 경로>
python miracl.py
```

### 실행하면 하는 일

1. **데이터 불러오기**: MIRACL 한국어 train / dev / testA / testB
2. **학습(어휘·IDF 구축)**: train의 정답·오답 문서 12,767개로 `TfidfVectorizer`를 `fit`
3. **전처리**: train 전체에서 빈도가 2 이하인 단어를 어휘에서 제거
4. **검색**: dev 질문마다 후보 문서를 `transform`으로 색인하고 TF-IDF, BM25 점수로 상위 3개 선택
5. **평가**: dev의 Recall@3 출력 (testB는 정답이 없어 채점 불가 안내)
6. **저장**: `vocab.json`, `model.json`
7. **불러오기 + 새 입력 처리**: `model.json`을 다시 읽어 새 질문에 대해 상위 3개 출력

### 생성되는 파일

| 파일 | 내용 |
|---|---|
| `vocab.json` | 단어 → `{"id": 토큰 ID, "freq": train 빈도}` |
| `model.json` | 검색에 필요한 값 전부: 어휘, train IDF, train 평균 문서 길이, BM25 파라미터 `k1`, `b` |

### 새 질문으로 검색해 보기

`miracl.py` 맨 아래의 `new_query`와 `new_docs`를 바꾸고 다시 실행하면 됩니다.

```python
new_query = "대한민국의 수도는 어디인가?"
new_docs = [
    "서울특별시는 대한민국의 수도이자 최대 도시이다.",
    "부산광역시는 대한민국 제2의 도시이며 항구 도시이다.",
    ...
]
search(new_query, new_docs)
```

## 5. 방법

### 토큰화

scikit-learn `TfidfVectorizer` 기본 규칙을 사용합니다.

- 글자·숫자가 아닌 문자(띄어쓰기, 쉼표, 마침표 등)를 경계로 자름
- 두 글자 이상인 조각만 사용, 영어는 소문자로 변환

문장 → 토큰 → ID 예시:

```
문장: 서울은 대한민국의 수도이다.
토큰: ['서울은', '대한민국의', '수도이다']
ID  : [단어장 번호, 단어장 번호, 단어장에 없으면 무시]
```

### 전처리: 저빈도 단어 제거

train 어휘를 확인한 결과 `000명과`, `000명당`처럼 숫자나 조사가 붙은 조각이 많았고,
빈도가 1~2인 단어가 전체의 약 75%였습니다. 이를 제거했습니다.

| | 단어 수 | 빈도 평균 |
|---|---|---|
| 제거 전 | 185,856 | 4.09 |
| 제거 후 (빈도 3 이상) | 45,863 | 12.85 |

### 모델

- **TF-IDF**: train 어휘·IDF로 질문과 문서를 벡터로 바꾸고 코사인 유사도로 점수 계산
- **BM25 (추가 기능)**: 직접 구현
  - IDF: train에서 계산한 값을 그대로 사용 (과제 조건: IDF 고정)
  - 평균 문서 길이: train 문서로 계산
  - `k1 = 1.5`, `b = 0.75`

**BM25를 추가한 이유**: TF-IDF는 같은 단어가 여러 번 나오거나 문서가 길면 점수가 과하게 오릅니다.
BM25는 단어 반복에 따른 점수 증가를 제한하고 문서 길이를 보정합니다.
라이브러리(`rank_bm25`)는 IDF를 후보 문서로 다시 계산하기 때문에, 과제 조건을 지키려고 공식을 직접 구현했습니다.

## 6. 주요 결과

dev 213개 질문, 판정된 후보 내 Recall@3:

| 모델 | Recall@3 |
|---|---|
| TF-IDF | 0.3342 |
| **BM25** | **0.3476** |

- BM25가 TF-IDF보다 0.0134 높았습니다. 질문 3개 정도에서 정답을 하나씩 더 찾은 수준의 소폭 향상입니다.
- 질문당 후보가 평균 약 14개(3,057 ÷ 213)라, 무작위로 3개를 고르면 대략 0.2 안팎이 예상됩니다.
- testB는 정답(판정)이 공개되지 않아 채점할 수 없었습니다.

### 한계

- 띄어쓰기 기준 토큰화라 `합성생물학을`과 `합성생물학에`가 서로 다른 단어로 처리되어, 질문과 정답 문서의 단어가 잘 겹치지 않습니다.
- 오답 후보도 같은 주제의 비슷한 문서라 단어 겹침만으로는 구분이 어렵습니다.
- 형태소 분석이나 글자 n-gram 토큰화, 의미 기반 임베딩 검색으로 개선할 수 있습니다.

## 7. 파일 구성

```
DBSP-Week13-2/
├── miracl.py          # 전체 코드 (학습, 검색, 평가, 저장/불러오기, 새 입력 처리)
├── requirements.txt   # 설치할 패키지 목록
├── README.md          # 이 문서
├── vocab.json         # 실행 후 생성: 어휘 + 빈도
└── model.json         # 실행 후 생성: 어휘, IDF, 평균 문서 길이, k1, b
```

## 참고

- MIRACL 데이터셋: https://huggingface.co/datasets/miracl/miracl
- Zhang et al., "MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages", TACL 2023
