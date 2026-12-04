import datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import json
import numpy as np

lang='ko'  # or any of the 16 languages
miracl = datasets.load_dataset('miracl/miracl', lang, trust_remote_code=True)

print(miracl)
sample = miracl['train'][1]
print(sample)


train_text = []
for i in miracl['train']:
    for p in i['positive_passages']:
       train_text.append(p['text'])
    for n in i['negative_passages']:
       train_text.append(n['text'])

#print("train_text-----------------------------------------------",train_text)

vec = TfidfVectorizer()
vec.fit(train_text)

print("모은 글 수:", len(train_text))
print("단어장 크기:", len(vec.vocabulary_))
#print(vec)

words = vec.get_feature_names_out()
print(words)
print(len(words))
for i in range(100):
    print(i, words[i])


analyzer = vec.build_analyzer()       # vec과 같은 방식으로 자르는 도구

# 빈도세기 
counter = Counter()
for text in train_text:
    tokens = analyzer(text)         
    counter.update(tokens)        

print("가장 많이 나온 단어 10개:")
for word, freq in counter.most_common(10):
    print(word, freq)

'''
# 단어장 
vocab= {}
for i in range(len(words)):
    word = words[i]                                         
    vocab[word] = {"id": i, "freq": counter[word]} 

#파일 저장
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

#빈도 평균 
freqs = list(counter.values())
total = sum(freqs)                    # 전체 토큰 수 (모든 빈도를 더한 값)
num_words = len(freqs)                # 서로 다른 단어 수
average = total / num_words           # 평균 = 합계 ÷ 개수

print("전체 토큰 수:", total)
print("서로 다른 단어 수:", num_words)
print("빈도 평균:", round(average, 2))
print("가장 큰 빈도:", max(freqs))
print("가장 작은 빈도:", min(freqs))
'''

kept_words = []                       # 남길 단어 목록
for word in counter:
    if counter[word] > 2:             # 빈도가 3 이상이면
        kept_words.append(word)       # 남긴다

kept_words.sort()                     # 가나다순 정렬

print("지우기 전 단어 수:", len(counter))
print("지운 후 단어 수:", len(kept_words))

vec = TfidfVectorizer(vocabulary=kept_words)
vec.fit(train_text)
words = vec.get_feature_names_out()   

# 단어장 
vocab= {}
for i in range(len(words)):
    word = words[i]                                         
    vocab[word] = {"id": i, "freq": counter[word]} 

#파일 저장
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)


#빈도 평균 
freqs = []
for word in kept_words:
    freqs.append(counter[word])
total = sum(freqs)                    # 전체 토큰 수 (모든 빈도를 더한 값)
num_words = len(freqs)                # 서로 다른 단어 수
average = total / num_words           # 평균 = 합계 ÷ 개수

print("전체 토큰 수:", total)
print("서로 다른 단어 수:", num_words)
print("빈도 평균:", round(average, 2))
print("가장 큰 빈도:", max(freqs))
print("가장 작은 빈도:", min(freqs))



data = miracl['dev'][0]
query = data['query']


docs = []
labels = []
for p in data['positive_passages']:
    docs.append(p['text'])
    labels.append('정답')
for n in data['negative_passages']:
    docs.append(n['text'])
    labels.append('오답')

doc_vectors = vec.transform(docs)
query_vector = vec.transform([query])

scores = (doc_vectors @ query_vector.T).toarray().ravel()

order = scores.argsort()[::-1]   
top3 = order[:3]                

print("질문:", query)
for rank in range(3):
    i = top3[rank]
    print(rank + 1, "등", labels[i], round(scores[i], 3), docs[i][:30])


hit = 0
for i in top3:
    if labels[i] == '정답':
        hit += 1
num_positive = labels.count('정답')
print("Recall@3:", hit / num_positive)


recalls = []                         

for data in miracl['dev']:
    query = data['query']


    docs = []
    labels = []
    for p in data['positive_passages']:
        docs.append(p['text'])
        labels.append('정답')
    for n in data['negative_passages']:
        docs.append(n['text'])
        labels.append('오답')

    num_positive = labels.count('정답')
    if num_positive == 0:             # 정답이 없는 질문은 채점할 수 없으니 건너뜀
        continue

  
    doc_vectors = vec.transform(docs)
    query_vector = vec.transform([query])

   
    scores = (doc_vectors @ query_vector.T).toarray().ravel()

    
    top3 = scores.argsort()[::-1][:3]

   
    hit = 0
    for i in top3:
        if labels[i] == '정답':
            hit += 1
    recalls.append(hit / num_positive)

print("채점한 질문 수:", len(recalls))
print("평균 Recall@3:", round(sum(recalls) / len(recalls), 4))


###bm25

cv = CountVectorizer(vocabulary=vec.vocabulary_)   # 같은 단어장으로 "개수"만 세는 도구
idf = vec.idf_                                     # train으로 계산된 IDF (고정)

train_counts = cv.transform(train_text)            # train 문서마다 단어 개수
avgdl = train_counts.sum() / len(train_text)       # train 문서의 평균 길이 (단어 수)

k1 = 1.5    # 같은 단어가 반복될 때 점수가 얼마나 더 오를지
b = 0.75    # 문서 길이를 얼마나 보정할지

print("train 문서 평균 길이:", round(avgdl, 1))


# ===== BM25 점수 계산 함수 =====
def bm25_scores(query, docs):
    query_ids = cv.transform([query]).indices      
    doc_counts = cv.transform(docs).toarray()   

    scores = []
    for d in range(len(docs)):
        dl = doc_counts[d].sum()               
        score = 0
        for t in query_ids:         
            tf = doc_counts[d][t]              
            if tf == 0:
                continue                          
            score += idf[t] * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
        scores.append(score)
    return np.array(scores)


# ===== 평가 함수: 어떤 묶음(split)이든 같은 방식으로 채점 =====
def evaluate(split):
    tfidf_recalls = []
    bm25_recalls = []
    random_recalls = []

    for data in miracl[split]:
        query = data['query']

        docs = []
        labels = []
        for p in data['positive_passages']:
            docs.append(p['text'])
            labels.append('정답')
        for n in data['negative_passages']:
            docs.append(n['text'])
            labels.append('오답')

        num_positive = labels.count('정답')
        if num_positive == 0:
            continue

        # TF-IDF 점수
        doc_vectors = vec.transform(docs)
        query_vector = vec.transform([query])
        tfidf = (doc_vectors @ query_vector.T).toarray().ravel()

        # BM25 점수
        bm25 = bm25_scores(query, docs)

        # 각각 상위 3개 → Recall@3
        for scores, recalls in [(tfidf, tfidf_recalls), (bm25, bm25_recalls)]:
            top3 = scores.argsort()[::-1][:3]
            hit = 0
            for i in top3:
                if labels[i] == '정답':
                    hit += 1
            recalls.append(hit / num_positive)

        random_recalls.append(min(3, len(docs)) / len(docs))

    print("=====", split, "=====")
    print("전체 질문 수:", len(miracl[split]))
    print("채점한 질문 수:", len(bm25_recalls))
    if len(bm25_recalls) == 0:
       
        return
    print("무작위 Recall@3:", round(sum(random_recalls) / len(random_recalls), 4))
    print("TF-IDF Recall@3:", round(sum(tfidf_recalls) / len(tfidf_recalls), 4))
    print("BM25   Recall@3:", round(sum(bm25_recalls) / len(bm25_recalls), 4))


evaluate('dev')
evaluate('testB')


for data in miracl['train']:  
  query_id = data['query_id']
  query = data['query']
  positive_passages = data['positive_passages']
  negative_passages = data['negative_passages']
  
  for entry in positive_passages: # OR 'negative_passages'
    docid = entry['docid']
    title = entry['title']
    text = entry['text']


# ===== 문장 → 토큰 → ID 예시 3개 =====
analyzer = vec.build_analyzer()       # vec과 같은 방식으로 자르는 도구

examples = [
    miracl['dev'][0]['query'],        # 예시 1: dev 첫 번째 질문
    miracl['dev'][1]['query'],        # 예시 2: dev 두 번째 질문
    train_text[0][:60],               # 예시 3: train 첫 번째 문서 (앞 60글자만)
]

for k in range(3):
    sentence = examples[k]
    tokens = analyzer(sentence)       # 문장 → 토큰

    ids = []                          # 토큰 → ID
    for t in tokens:
        if t in vec.vocabulary_:
            ids.append(int(vec.vocabulary_[t]))
        else:
            ids.append('없음')        # 단어장에 없는 토큰

    print("예시", k + 1)
    print("  문장:", sentence)
    print("  토큰:", tokens)
    print("  ID  :", ids)