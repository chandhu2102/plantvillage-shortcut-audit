"""Near-duplicate detection: perceptual hashing, embedding similarity, auditing."""

from src.dedup.audit import (
    PairScore,
    ThresholdChoice,
    agreement_with_leaf_map,
    duplicate_pairs,
    leaf_map_pair_codes,
    leaf_map_pairs,
    score_pair_codes,
    select_thresholds,
)
from src.dedup.hashing import candidate_pairs, hamming, phash_many
from src.dedup.pairs import TooManyPairsError, decode, encode, to_string_pairs, union
from src.dedup.similarity import cosine_pairs, similarity_quantiles

__all__ = [
    "PairScore",
    "ThresholdChoice",
    "TooManyPairsError",
    "agreement_with_leaf_map",
    "candidate_pairs",
    "cosine_pairs",
    "decode",
    "duplicate_pairs",
    "encode",
    "hamming",
    "leaf_map_pair_codes",
    "leaf_map_pairs",
    "phash_many",
    "score_pair_codes",
    "select_thresholds",
    "similarity_quantiles",
    "to_string_pairs",
    "union",
]
