"""Retrieval over the small set of reference notes in data/reference/.

Notes are split on '## ' headings; each section is one passage. TF-IDF is enough for
a few dozen passages and needs no API, which keeps the project free and offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import REFERENCE_DIR
from .tools import strip_accents

# Common French function words: without this list, a question like "c'est quoi la
# meilleure équipe de foot ?" matches course notes on "c", "est", "quoi", "la"...
FRENCH_STOPWORDS = sorted(set("""
a à au aux avec ce ces c cest c'est dans de des du elle en et est être il ils je j
la le les leur lui ma mais me même mes moi mon ne nos notre nous on ou où par pas
pour qu que qui quoi sa se ses son sur ta te tes toi ton tu un une vos votre vous
y d l n s t qu'est quel quelle quels quelles comment pourquoi quand faut fait plus
est-ce ça ca cela cette cet sont été avoir ont
""".split()))


@dataclass
class Passage:
    source: str
    title: str
    text: str


@dataclass
class Hit:
    passage: Passage
    score: float


def load_passages(directory: Path = REFERENCE_DIR) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(Path(directory).glob("*.md")):
        title, lines = None, []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if title and lines:
                    passages.append(Passage(path.name, title, " ".join(lines).strip()))
                title, lines = line[3:].strip(), []
            elif line.startswith("# "):
                continue
            elif line.strip():
                lines.append(line.strip())
        if title and lines:
            passages.append(Passage(path.name, title, " ".join(lines).strip()))
    return passages


class Retriever:
    def __init__(self, passages: list[Passage] | None = None):
        self.passages = passages if passages is not None else load_passages()
        self.vectorizer = TfidfVectorizer(
            strip_accents="unicode", lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
            stop_words=sorted({strip_accents(w) for w in FRENCH_STOPWORDS}), token_pattern=r"(?u)\b\w+\b",
        )
        docs = [f"{p.title} {p.title} {p.text}" for p in self.passages]
        self.matrix = self.vectorizer.fit_transform(docs)

    def search(self, query: str, k: int = 2) -> list[Hit]:
        if not query.strip():
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        order = scores.argsort()[::-1][:k]
        return [Hit(self.passages[i], float(scores[i])) for i in order if scores[i] > 0]
