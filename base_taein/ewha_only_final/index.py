"""Offline index construction for ewha.pdf (no LLM calls; embeddings only).

    python index.py            # build index/ (embeddings are cached by content)

Outputs (index/):
    tree.json       document tree (본칙 > 장 > 조, 부칙, 별표) + structural edges
    node_vecs.npz   Solar passage embeddings of the 253 retrieval nodes
"""
import hashlib
import json
import os
import sys

import numpy as np

import config
import llm
from retrieve import _unit
from tree import build_tree, leaves, path_of, structural_edges

P = lambda name: os.path.join(config.INDEX_DIR, name)  # noqa: E731


def build():
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    tree = build_tree()
    edges = structural_edges(tree)
    with open(P("tree.json"), "w", encoding="utf-8") as f:
        json.dump({"nodes": tree, "edges": edges}, f, ensure_ascii=False, indent=1)
    units = leaves(tree)
    print(f"tree: {len(units)} retrieval nodes, {len(edges)} structural edges")

    passages = [f"{path_of(tree, n['id'])}\n{n['text']}" for n in units]
    digest = hashlib.md5("\n\0".join(passages).encode()).hexdigest()[:10]
    if os.path.exists(P("node_vecs.npz")) and str(np.load(P("node_vecs.npz"))["digest"]) == digest:
        print("node embeddings: cached")
        return
    vecs = _unit(llm.embed(passages, config.EMBED_PASSAGE_MODEL))
    np.savez(P("node_vecs.npz"), vecs=vecs, ids=np.array([n["id"] for n in units]),
             digest=digest)
    print(f"node embeddings: {vecs.shape}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
