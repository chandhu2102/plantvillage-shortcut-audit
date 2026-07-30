"""Frozen-backbone embeddings, cached to disk and reused across experiments."""

from src.features.embeddings import EmbeddingCache, embed_index, load_backbone

__all__ = ["EmbeddingCache", "embed_index", "load_backbone"]
