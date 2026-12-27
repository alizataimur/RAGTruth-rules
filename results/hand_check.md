# Hand check

Ten responses drawn with `df.sample(n=10, random_state=2027)`.

| # | response id | items |
|---|---|---|
| 1 | 10935 | HAL=yes, model=llama-2-7b-chat, newnum=True, nov=high, rlen=short, slen=short, task=Data2txt, temp=0.925 |
| 2 | 9213 | HAL=no, model=llama-2-7b-chat, newnum=False, nov=high, rlen=short, slen=med, task=Data2txt, temp=1.0 |
| 3 | 8347 | HAL=no, model=gpt-3.5-turbo-0613, newnum=True, nov=low, rlen=long, slen=short, task=Data2txt |
| 4 | 15028 | HAL=yes, model=llama-2-13b-chat, newnum=True, nov=high, rlen=long, slen=med, task=QA, temp=0.7 |
| 5 | 4848 | HAL=no, model=gpt-4-0613, newnum=True, nov=mid, rlen=med, slen=med, task=Summary |
| 6 | 16202 | HAL=no, model=mistral-7B-instruct, newnum=False, nov=high, rlen=short, slen=short, task=QA, temp=0.775 |
| 7 | 9286 | HAL=yes, model=llama-2-13b-chat, newnum=True, nov=low, rlen=long, slen=long, task=Data2txt, temp=0.7 |
| 8 | 14480 | HAL=no, model=mistral-7B-instruct, newnum=False, nov=low, rlen=med, slen=long, task=QA, temp=0.85 |
| 9 | 6083 | HAL=yes, model=llama-2-70b-chat, newnum=False, nov=high, rlen=med, slen=med, task=Data2txt, temp=0.7 |
| 10 | 11512 | HAL=yes, model=llama-2-13b-chat, newnum=True, nov=low, rlen=med, slen=short, task=Data2txt, temp=0.775 |

A = {newnum=True}, Y = {HAL=yes}, N = 10

- count(A) = 6, count(Y) = 5, count(A ∪ Y) = 4
- sup(A ∪ Y) = 4/10 = 0.4000
- conf(A → Y) = count(A ∪ Y)/count(A) = 4/6 = 0.6667
- lift(A → Y) = conf / sup(Y) = 0.6667 / (5/10) = 1.3333

mlxtend: sup = 0.4000, conf = 0.6667, lift = 1.3333 — **match**