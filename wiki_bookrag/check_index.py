"""Is the index complete?  (e.g. after the PC was updated/restarted during build_index.py)

    py check_index.py --index index/filtered --kb wiki_kb_filtered
    py check_index.py --index index/full --kg none

Per domain it checks: all files exist and load, vecs/title_vecs/BM25/graph sizes match tree.json,
no all-zero vectors (a half-filled vecs.npy), no *.part leftovers, and (with --kb) the document
count against the manifest. If something is INCOMPLETE, run the same build_index.py command again:
finished steps are skipped and unfinished ones resume.
"""
import argparse
import json
import os
import sys

import numpy as np

import config


def check_domain(path, n_manifest, kg):
    """-> (list of problems, list of info strings)"""
    problems, info = [], []
    names = ["tree.json", "lex.npz", "lex_vocab.json", "vecs.npy"] + (
        ["graph.json", "title_vecs.npy"] if kg == "meta" else [])
    for n in names:
        if not os.path.exists(os.path.join(path, n)):
            problems.append(f"missing {n}")
    if "missing tree.json" in problems:
        return problems, info
    try:
        with open(os.path.join(path, "tree.json"), encoding="utf-8") as f:
            tree = json.load(f)
    except (OSError, ValueError) as exc:
        return problems + [f"tree.json unreadable ({type(exc).__name__}) - delete this domain folder and rebuild"], info
    n_docs, n_chunks = len(tree["docs"]), len(tree["chunks"])
    info.append(f"{n_docs} docs, {n_chunks} chunks")
    if n_manifest is not None and n_docs < n_manifest * 0.98:
        problems.append(f"tree has {n_docs} docs but the manifest has {n_manifest} "
                        "(built from an older/partial KB? rebuild with --rebuild)")

    if os.path.exists(os.path.join(path, "vecs.npy")):
        try:
            v = np.load(os.path.join(path, "vecs.npy"), mmap_mode="r")
            if v.shape[0] != n_chunks:
                problems.append(f"vecs.npy has {v.shape[0]} rows, tree has {n_chunks} chunks")
            else:
                zero = 0
                for s in range(0, len(v), 50000):
                    zero += int((np.abs(np.asarray(v[s:s + 50000], dtype=np.float32)).max(axis=1) == 0).sum())
                if zero:
                    problems.append(f"vecs.npy has {zero} all-zero rows (half-written)")
                info.append(f"vecs {v.shape[0]}x{v.shape[1]}")
            del v
        except Exception as exc:                                     # noqa: BLE001
            problems.append(f"vecs.npy unreadable ({type(exc).__name__})")
    if os.path.exists(os.path.join(path, "lex.npz")):
        try:
            from scipy import sparse
            x = sparse.load_npz(os.path.join(path, "lex.npz"))
            if x.shape[1] != n_chunks:
                problems.append(f"lex.npz covers {x.shape[1]} chunks, tree has {n_chunks}")
        except Exception as exc:                                     # noqa: BLE001
            problems.append(f"lex.npz unreadable ({type(exc).__name__})")
    if kg == "meta":
        try:
            with open(os.path.join(path, "graph.json"), encoding="utf-8") as f:
                g = json.load(f)
            t = np.load(os.path.join(path, "title_vecs.npy"))
            if len(g["titles"]) != n_docs or t.shape[0] != n_docs:
                problems.append(f"graph/title_vecs sizes ({len(g['titles'])}/{t.shape[0]}) != {n_docs} docs")
        except (OSError, ValueError, KeyError):
            if not any(p.startswith(("missing graph", "missing title")) for p in problems):
                problems.append("graph.json / title_vecs.npy unreadable")
    leftovers = [f for f in os.listdir(path) if f.endswith(".part") or f.endswith("_missing.npy")]
    if leftovers:
        problems.append(f"unfinished temp files: {leftovers}")
    if os.path.isdir(os.path.join(path, "emb")) and not problems:
        info.append("emb/ leftover (harmless)")
    return problems, info


def check(root, kb=None, kg="meta", domains=None, out=print):
    counts = {}
    if kb:
        import wiki_tree
        canon = {d.lower(): d for d in config.DOMAINS}
        for name, recs in wiki_tree.read_manifest(kb).items():
            k = canon.get(str(name).strip().lower(), name)
            counts[k] = counts.get(k, 0) + len(recs)
    ok = True
    for d in (domains or config.DOMAINS):
        path = os.path.join(root, d.lower())
        if kb and d not in counts:
            out(f"{d:11s} -        not in the manifest (nothing to build)")
            continue
        if not os.path.isdir(path):
            out(f"{d:11s} MISSING  folder not found -> run build_index.py")
            ok = False
            continue
        problems, info = check_domain(path, counts.get(d), kg)
        out(f"{d:11s} {'OK      ' if not problems else 'INCOMPLETE'} " + ", ".join(info))
        for p in problems:
            out(f"            - {p}")
        ok = ok and not problems
    out("\nALL COMPLETE" if ok else "\nNOT COMPLETE: run the same build_index.py command again (it resumes).")
    return ok


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=config.INDEX_ROOT)
    ap.add_argument("--kb", default=None, help="KB folder (also compares document counts with the manifest)")
    ap.add_argument("--kg", choices=["none", "meta"], default="meta")
    ap.add_argument("--domains", nargs="+", default=None)
    args = ap.parse_args()
    sys.exit(0 if check(args.index, args.kb, args.kg, args.domains) else 1)


if __name__ == "__main__":
    main()
