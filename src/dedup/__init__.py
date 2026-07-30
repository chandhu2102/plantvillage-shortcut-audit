"""Near-duplicate detection: perceptual hashing, embedding similarity, auditing."""

from src.dedup.audit import (
    PairScore,
    ThresholdChoice,
    agreement_with_leaf_map,
    duplicate_pairs,
    leaf_map_pairs,
    score_pairs,
    select_thresholds,
)
from src.dedup.hashing import candidate_pairs, hamming, phash_many
from src.dedup.similarity import cosine_pairs, similarity_quantiles

__all__ = [
    "PairScore",
    "ThresholdChoice",
    "agreement_with_leaf_map",
    "candidate_pairs",
    "cosine_pairs",
    "duplicate_pairs",
    "hamming",
    "leaf_map_pairs",
    "phash_many",
    "score_pairs",
    "select_thresholds",
    "similarity_quantiles",
]
