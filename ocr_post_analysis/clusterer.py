"""
clusterer.py — Cluster similar words into groups of likely OCR variants.
"""

from dataclasses import dataclass, field

from . import config
from .similarity import SimilarityPair


@dataclass
class WordCluster:
    words: set[str]
    pairs: list[SimilarityPair] = field(default_factory=list)


class ClusterEngine:
    """Build word clusters from similarity pairs using greedy single-linkage."""

    def __init__(self, cfg=None):
        self.cfg = cfg or config

    def cluster(self, pairs: list[SimilarityPair]) -> list[WordCluster]:
        """Group words connected by similarity edges into clusters."""
        adj: dict[str, set[str]] = {}
        for p in pairs:
            adj.setdefault(p.word_a, set()).add(p.word_b)
            adj.setdefault(p.word_b, set()).add(p.word_a)

        visited: set[str] = set()
        clusters: list[WordCluster] = []

        for word in adj:
            if word in visited:
                continue
            # BFS to collect the connected component
            component: set[str] = set()
            stack = [word]
            while stack:
                w = stack.pop()
                if w in visited:
                    continue
                visited.add(w)
                component.add(w)
                for neighbor in adj.get(w, set()):
                    if neighbor not in visited:
                        stack.append(neighbor)

            if len(component) >= self.cfg.CLUSTER_MIN_SIZE:
                cluster_pairs = [
                    p for p in pairs
                    if p.word_a in component and p.word_b in component
                ]
                clusters.append(WordCluster(words=component, pairs=cluster_pairs))

        return clusters

    def build_correction_map(
        self,
        clusters: list[WordCluster],
        vocab,
    ) -> dict[str, str]:
        """For each cluster, map low-frequency variants → highest-frequency canonical.

        Only maps if the variant is meaningfully less frequent than the canonical.
        """
        mapping: dict[str, str] = {}
        for cl in clusters:
            sorted_words = sorted(
                cl.words,
                key=lambda w: (vocab.get(w).frequency if vocab.get(w) else 0),
                reverse=True,
            )
            if not sorted_words:
                continue
            canonical = sorted_words[0]
            canonical_freq = vocab.get(canonical).frequency if vocab.get(canonical) else 1

            for w in sorted_words[1:]:
                entry = vocab.get(w)
                if entry and entry.frequency < canonical_freq:
                    ratio = entry.frequency / max(canonical_freq, 1)
                    if ratio <= 0.5:
                        mapping[w] = canonical
        return mapping
