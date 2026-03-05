import os
import random
import itertools
from collections import defaultdict

MOD = 100003

def load_docs(folder):
    data = {}
    for name in ["D1.txt","D2.txt","D3.txt","D4.txt"]:
        with open(os.path.join(folder,name),"r",encoding="utf8") as f:
            data[name] = f.read().lower()
    return data

def chargrams(text,k):
    return {text[i:i+k] for i in range(len(text)-k+1)}

def wordgrams(text,k):
    w = text.split()
    return {" ".join(w[i:i+k]) for i in range(len(w)-k+1)}

def jaccard(a,b):
    return len(a & b) / len(a | b)

def encode(x):
    return abs(hash(x))

def hash_fun(a,b,x):
    return (a*x + b) % MOD

def build_sig(items,size):
    sig = [float("inf")] * size
    A = [random.randint(1,MOD-1) for _ in range(size)]
    B = [random.randint(0,MOD-1) for _ in range(size)]

    for g in items:
        v = encode(g)
        for i in range(size):
            hv = hash_fun(A[i],B[i],v)
            if hv < sig[i]:
                sig[i] = hv
    return sig

def compare_sig(a,b):
    same = sum(1 for i in range(len(a)) if a[i]==b[i])
    return same/len(a)

def prob_lsh(s,b,r):
    return 1 - (1 - s**b)**r

docs = load_docs("minhash")

print("Documents loaded")
for d in docs:
    print(d,len(docs[d]))

char2 = {d:chargrams(t,2) for d,t in docs.items()}
char3 = {d:chargrams(t,3) for d,t in docs.items()}
word2 = {d:wordgrams(t,2) for d,t in docs.items()}

for d in char2:
    print("\nCharacter 2-grams for",d)
    print(list(char2[d])[:20])
    print("Total:",len(char2[d]))

for d in char3:
    print("\nCharacter 3-grams for",d)
    print(list(char3[d])[:20])
    print("Total:",len(char3[d]))

for d in word2:
    print("\nWord 2-grams for",d)
    print(list(word2[d])[:20])
    print("Total:",len(word2[d]))

doc_pairs = [
("D1.txt","D2.txt"),
("D1.txt","D3.txt"),
("D1.txt","D4.txt"),
("D2.txt","D3.txt"),
("D2.txt","D4.txt"),
("D3.txt","D4.txt")
]

print("\nCharacter 2-gram Similarity")
for a,b in doc_pairs:
    print(a,b,jaccard(char2[a],char2[b]))

print("\nCharacter 3-gram Similarity")
for a,b in doc_pairs:
    print(a,b,jaccard(char3[a],char3[b]))

print("\nWord 2-gram Similarity")
for a,b in doc_pairs:
    print(a,b,jaccard(word2[a],word2[b]))

print("\nMinHash Approximate Similarity (D1 vs D2)")

for t in [20,60,150,300,600]:
    s1 = build_sig(char3["D1.txt"],t)
    s2 = build_sig(char3["D2.txt"],t)
    print("t =",t," similarity =",compare_sig(s1,s2))

print("\nLSH probabilities")

for a,b in doc_pairs:
    sim = jaccard(char3[a],char3[b])
    print(a,b,prob_lsh(sim,20,8))

users = defaultdict(set)

with open("ratings.csv","r",encoding="utf8") as f:
    next(f)
    for line in f:
        u,m,_,_ = line.strip().split(",")
        users[int(u)].add(int(m))

print("\nUsers:",len(users))

user_list = list(users.keys())[:200]
pairs = list(itertools.combinations(user_list,2))

print("Total pairs:",len(pairs))

exact = {}

for u,v in pairs:
    exact[(u,v)] = jaccard(users[u],users[v])

def make_hash(n):
    a = [random.randint(1,MOD-1) for _ in range(n)]
    b = [random.randint(0,MOD-1) for _ in range(n)]
    return a,b

def movie_sig(movies,a,b,n):
    sig = [float("inf")] * n
    for mv in movies:
        for i in range(n):
            hv = (a[i]*mv + b[i]) % MOD
            if hv < sig[i]:
                sig[i] = hv
    return sig

runs = 5

for t in [50,100,200]:

    fp_total = 0
    fn_total = 0

    for r in range(runs):

        print("Running t =",t," run =",r+1)

        a,b = make_hash(t)

        sigs = {}

        for u in user_list:
            sigs[u] = movie_sig(users[u],a,b,t)

        fp = 0
        fn = 0

        for u,v in pairs:

            approx = compare_sig(sigs[u],sigs[v])
            real = exact[(u,v)]

            if approx >= 0.5 and real < 0.5:
                fp += 1

            if approx < 0.5 and real >= 0.5:
                fn += 1

        fp_total += fp
        fn_total += fn

    print("t =",t,"Avg FP =",fp_total/runs,"Avg FN =",fn_total/runs)

def LSH(sig,b,r):

    buckets = defaultdict(list)

    for u,s in sig.items():

        for band in range(b):

            start = band*r
            end = start+r

            key = tuple(s[start:end])

            buckets[(band,key)].append(u)

    return buckets

def candidates(bucket):

    out = set()

    for group in bucket.values():

        if len(group)>1:

            for p in itertools.combinations(group,2):
                out.add(tuple(sorted(p)))

    return out

b = 20
r = 5

buckets = LSH(sigs,b,r)
cand = candidates(buckets)

print("\nCandidate pairs:",len(cand))

fp = 0
fn = 0

for p in cand:
    if exact[p] < 0.6:
        fp += 1

for p,v in exact.items():
    if v >= 0.6 and p not in cand:
        fn += 1

print("False Positives:",fp)
print("False Negatives:",fn)