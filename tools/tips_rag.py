import os, glob, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TipsRAG:
    def __init__(self, tips_dir="tips"):
        self.docs = []
        self.paths = []
        for p in glob.glob(os.path.join(tips_dir, "*.md")):
            with open(p, "r", encoding="utf-8") as f:
                self.docs.append(f.read())
                self.paths.append(os.path.basename(p))
        if self.docs:
            self.vect = TfidfVectorizer(stop_words="english").fit(self.docs)
            self.mat = self.vect.transform(self.docs)
        else:
            self.vect = None
            self.mat = None

    def retrieve(self, query, k=3):
        if not self.docs:
            return []
        qv = self.vect.transform([query])
        sims = cosine_similarity(qv, self.mat)[0]
        idxs = sims.argsort()[::-1][:k]
        out = []
        for i in idxs:
            out.append({"file": self.paths[i], "score": float(sims[i]), "snippet": _first_lines(self.docs[i])})
        return out

def _first_lines(text, n=6):
    lines = [re.sub(r"\s+", " ", ln.strip()) for ln in text.strip().splitlines() if ln.strip()]
    return " ".join(lines[:n])
