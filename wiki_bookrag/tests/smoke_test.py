"""Offline end-to-end test: synthetic KB in collect_wiki_v2.py format + fake Solar API.

    python tests/smoke_test.py            # from the project folder
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import config                      # noqa: E402
import llm                         # noqa: E402
import lexical                     # noqa: E402
import wiki_tree                   # noqa: E402

DIM = 256
TOPICS = {
    "Law": {"Contract law": ["offer", "acceptance", "consideration", "promissory estoppel"],
            "Tort law": ["negligence", "duty of care", "strict liability", "nuisance"],
            "Property law": ["easement", "adverse possession", "fee simple"]},
    "Psychology": {"Cognitive dissonance": ["festinger", "attitude", "belief", "discomfort"],
                   "Operant conditioning": ["skinner", "reinforcement", "punishment"],
                   "Attachment theory": ["bowlby", "ainsworth", "strange situation"]},
    "Business": {"Marketing mix": ["product", "price", "place", "promotion"],
                 "Balance sheet": ["assets", "liabilities", "equity"],
                 "Supply chain": ["logistics", "inventory", "procurement"]},
    "Philosophy": {"Utilitarianism": ["bentham", "mill", "greatest happiness"],
                   "Categorical imperative": ["kant", "duty", "universal law"],
                   "Existentialism": ["sartre", "absurd", "authenticity"]},
    "History": {"French Revolution": ["bastille", "estates general", "terror"],
                "Roman Empire": ["augustus", "senate", "legion"],
                "Industrial Revolution": ["steam engine", "factory", "textile"]},
}


def embed_text(t):
    v = np.zeros(DIM, np.float32)
    for tok in lexical.tokenize(t):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def fake_embed(texts, model, batch_size=32):
    return [embed_text(t).tolist() for t in texts]


def fake_chat(messages, budget=None, max_tokens=4096, json_mode=False):
    if budget is not None:
        budget.take()
    system, user = messages[0]["content"], messages[-1]["content"]
    if system.startswith("You are the retrieval planner"):
        low = re.split(r"\n\([a-j]\)", user.lower())[0]          # stem only
        dom, ents, best = "Other", [], 0
        for d, arts in TOPICS.items():
            for art, kws in arts.items():
                hits = sum(k in low for k in kws) + (art.lower() in low)
                if hits > best:
                    dom, ents, best = d, [art], hits
        return json.dumps({"domains": [dom], "entities": ents,
                           "search_query": " ".join(ents) or "general", "sub_questions": []})
    ctx = user.split("Question:")[0]
    opts = dict(re.findall(r"^\(([A-J])\)\s*(.*)$", user.split("Question:")[1], re.M))
    ctx_tokens = lexical.tokenize(ctx)
    best = max(opts, key=lambda k: sum(ctx_tokens.count(t) for t in lexical.tokenize(opts[k])))
    return f"overlap reasoning\n[ANSWER]: ({best})"


def make_kb(kb):
    os.makedirs(os.path.join(kb, "raw"))
    manifest, pid = [], 1000
    para = ("{kw} is discussed here in the context of {art}. Scholars debate how {kw} relates to "
            "the wider field, and many textbooks cover {kw} in detail. ")
    for dom, arts in TOPICS.items():
        for ai, (art, kws) in enumerate(arts.items()):
            pid += 1
            body = f"{art} is a central topic in {dom.lower()}.\n" + "\n".join(
                para.format(kw=k, art=art) * 2 for k in kws[:2])
            for si, k in enumerate(kws):
                body += f"\n\n== Section about {k} ==\n" + para.format(kw=k, art=art) * (3 + si * 6)
                body += f"\n=== Details of {k} ===\nShort detail on {k}."
            body += "\n\n== See also ==\nUnrelated list\n\n== References ==\nSome reference\n"
            fname = f"{dom}__{pid}__{art.replace(' ', '_')}.json"
            json.dump({"query": {"pages": [{"pageid": pid, "title": art, "extract": body,
                                            "fullurl": f"https://en.wikipedia.org/wiki/{art}"}]}},
                      open(os.path.join(kb, "raw", fname), "w", encoding="utf-8"))
            sources = ["seed"] if ai == 0 else []
            sources.append(f"outline:Outline of {dom.lower()} / Core")
            if ai == 2:
                sources.append(f"outline:Outline of {dom.lower()} / Core > List of {dom.lower()} cases")
            manifest.append({"domain": dom, "requested_title": art, "source": sources[0],
                             "sources": sources, "title": art, "pageid": pid,
                             "url": f"https://en.wikipedia.org/wiki/{art}", "n_chars": len(body),
                             "raw_file": f"raw/{fname}"})
    with open(os.path.join(kb, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r) + "\n")


def test_chunker():
    text = ("Intro paragraph about X.\n\n== A ==\nTiny.\n=== A1 ===\nAlso tiny.\n\n"
            "== B ==\n" + ("Long sentence here. " * 200) + "\n\n== References ==\nnope")
    chunks = wiki_tree.make_chunks(text)
    assert all(len(t) <= config.CHUNK_MAX_CHARS for _, t in chunks), [len(t) for _, t in chunks]
    joined = "\n".join(t for _, t in chunks)
    assert "nope" not in joined and "[A > A1]" in joined, joined[:300]
    assert chunks[0][0] == "Introduction"
    assert wiki_tree.make_chunks("") == []
    print("chunker ok:", [(h, len(t)) for h, t in chunks])


def test_bm25():
    Xt, vocab = lexical.build(["tort negligence duty", "contract offer acceptance", "tort nuisance"])
    ix = lexical.LexIndex(Xt, vocab)
    s = ix.scores("negligence in tort")
    assert s.argmax() == 0 and s[1] == 0 and s[2] > 0, s
    assert ix.scores("zzz").sum() == 0
    print("bm25 ok")


def test_reuse(tmp, kb, idx):
    """filtered <-> full: identical chunks are copied, only the difference is embedded."""
    import build_index
    calls = []

    def counting_embed(texts, model, batch_size=32):
        calls.append(len(texts))
        return fake_embed(texts, model, batch_size)

    llm.embed = counting_embed
    # filtered KB = first 2 articles of every domain (raw files copied, manifest subset)
    kb_f = os.path.join(tmp, "kb_f")
    os.makedirs(os.path.join(kb_f, "raw"))
    seen, recs = {}, [json.loads(l) for l in open(os.path.join(kb, "manifest.jsonl"), encoding="utf-8")]
    with open(os.path.join(kb_f, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            seen[r["domain"]] = seen.get(r["domain"], 0) + 1
            if seen[r["domain"]] <= 2:
                shutil.copy(os.path.join(kb, r["raw_file"]), os.path.join(kb_f, r["raw_file"]))
                f.write(json.dumps(r) + "\n")
    idx_f = os.path.join(tmp, "index_f")
    sys.argv = ["build_index.py", "--kb", kb_f, "--out", idx_f, "--reuse-from", idx, "--shard-size", "7"]
    build_index.main()
    assert sum(calls) == 0, f"filtered build embedded {sum(calls)} texts, expected 0"
    for d in config.DOMAINS:
        tf = json.load(open(os.path.join(idx_f, d.lower(), "tree.json")))
        tr = json.load(open(os.path.join(idx, d.lower(), "tree.json")))
        row = {c["id"]: i for i, c in enumerate(tr["chunks"])}
        vf = np.load(os.path.join(idx_f, d.lower(), "vecs.npy"))
        vr = np.load(os.path.join(idx, d.lower(), "vecs.npy"))
        assert vf.shape[0] == len(tf["chunks"]) and len(tf["docs"]) == 2
        assert all(np.array_equal(vf[i], vr[row[c["id"]]]) for i, c in enumerate(tf["chunks"]))
        tvf = np.load(os.path.join(idx_f, d.lower(), "title_vecs.npy"))
        assert tvf.shape[0] == 2
    # reverse direction: rebuild "full" from the filtered index -> only the missing part is embedded
    idx_g, calls[:] = os.path.join(tmp, "index_g"), []
    sys.argv = ["build_index.py", "--kb", kb, "--out", idx_g, "--reuse-from", idx_f, "--shard-size", "7"]
    build_index.main()
    n_full = sum(len(json.load(open(os.path.join(idx, d.lower(), "tree.json")))["chunks"]) for d in config.DOMAINS)
    n_filt = sum(len(json.load(open(os.path.join(idx_f, d.lower(), "tree.json")))["chunks"]) for d in config.DOMAINS)
    n_titles_missing = 5 * (3 - 2)
    assert sum(calls) == (n_full - n_filt) + n_titles_missing, (sum(calls), n_full, n_filt)
    for d in config.DOMAINS:
        a = np.load(os.path.join(idx_g, d.lower(), "vecs.npy"))
        b = np.load(os.path.join(idx, d.lower(), "vecs.npy"))
        ta = json.load(open(os.path.join(idx_g, d.lower(), "tree.json")))["chunks"]
        tb = json.load(open(os.path.join(idx, d.lower(), "tree.json")))["chunks"]
        assert [c["id"] for c in ta] == [c["id"] for c in tb]
        assert np.array_equal(a, b), d                    # copied + newly embedded == embedded from scratch
    assert not any(f.endswith((".part", "_missing.npy")) for _, _, fs in os.walk(tmp) for f in fs)
    llm.embed = fake_embed
    print(f"reuse ok: filtered embedded 0 texts; full-from-filtered embedded {sum(calls)} "
          f"(chunks {n_full - n_filt} + titles {n_titles_missing})")


def main():
    llm.embed, llm.chat = fake_embed, fake_chat
    test_chunker()
    test_bm25()
    tmp = tempfile.mkdtemp()
    try:
        kb, idx = os.path.join(tmp, "kb"), os.path.join(tmp, "index")
        make_kb(kb)
        config.EMBED_SHARD = 7                                  # force several shards (resume path)
        import build_index
        sys.argv = ["build_index.py", "--kb", kb, "--out", idx, "--shard-size", "7", "--stats"]
        build_index.main()
        sys.argv = ["build_index.py", "--kb", kb, "--out", idx, "--shard-size", "7", "--workers", "2"]
        build_index.main()
        sys.argv += ["--domains", "Law"]
        build_index.main()                                      # re-run: everything cached
        for d in config.DOMAINS:
            for f in ("tree.json", "vecs.npy", "lex.npz", "graph.json", "title_vecs.npy"):
                assert os.path.exists(os.path.join(idx, d.lower(), f)), (d, f)
        vecs = np.load(os.path.join(idx, "law", "vecs.npy"))
        n = len(json.load(open(os.path.join(idx, "law", "tree.json")))["chunks"])
        assert vecs.shape == (n, DIM) and vecs.dtype == np.float16, vecs.shape

        import check_index
        assert check_index.check(idx, kb, out=lambda *_: None), "complete index reported incomplete"
        broken = os.path.join(tmp, "broken")
        shutil.copytree(idx, broken)
        os.remove(os.path.join(broken, "history", "title_vecs.npy"))                 # killed before the graph step
        open(os.path.join(broken, "law", "vecs.npy.part"), "w").close()               # killed while writing
        with open(os.path.join(broken, "business", "tree.json"), "r+") as f:           # killed while writing json
            f.truncate(50)
        msgs = []
        assert not check_index.check(broken, kb, out=msgs.append)
        text = "\n".join(msgs)
        assert "missing title_vecs.npy" in text and "unfinished temp files" in text and "unreadable" in text, text
        shutil.rmtree(broken)
        print("check_index ok")
        test_reuse(tmp, kb, idx)

        # ---- retrieval -------------------------------------------------------------
        from llm import CallBudget
        from retrieve import WikiRetriever, answer, split_question
        for kg in ("meta", "none"):
            r = WikiRetriever(idx, kg_mode=kg)
            q = ("QUESTION 1) Which doctrine, an exception to the consideration requirement, bars a "
                 "promisor from going back on a promise that the promisee relied on?\n(A) Adverse possession\n(B) Promissory estoppel\n"
                 "(C) Strict liability\n(D) Fee simple")
            stem, opts = split_question(q)
            assert len(opts) == 4 and stem.startswith("Which doctrine"), (stem, opts)
            b = CallBudget()
            raw, trace = answer(r, q, list("ABCD"), b)
            assert b.used == 2, b.used
            assert trace["plan"]["domains"] == ["Law"], trace["plan"]
            assert trace["domains_used"] == ["Law"]
            assert all(n["domain"] == "Law" for n in trace["nodes"]), trace["nodes"]
            assert any(n["id"].startswith("1001-") for n in trace["nodes"]), trace["nodes"]   # Contract law
            assert "[ANSWER]: (B)" in raw, raw
            print(f"retrieval ok (kg={kg}):", [(n['id'], n['graph'], n['text']) for n in trace["nodes"][:3]])
            if kg == "meta":
                assert max(n["graph"] for n in trace["nodes"]) > 0
            # inline options ("... (A) x (B) y (C) z") and "QUESTION15)Stem" without a space
            st2, op2 = split_question("QUESTION15)Where is Ewha?  (A) Gangnam (B) Seodaemun (C) Jongno (D) Songpa")
            assert st2 == "Where is Ewha?" and op2 == ["Gangnam", "Seodaemun", "Jongno", "Songpa"], (st2, op2)
            st3, op3 = split_question("QUESTION3)Which one?\n (A) alpha\n (B) beta\n (C) gamma")
            assert st3 == "Which one?" and op3 == ["alpha", "beta", "gamma"], (st3, op3)
            # Other / unknown domain -> closed-book (classifier call + answer call), no retrieval
            b = CallBudget()
            _, trO = answer(r, "QUESTION 9) Odd question with no keywords\n(A) x\n(B) y", list("AB"), b)
            assert b.used == 2 and trO["route"] == "closed-no-domain", (b.used, trO)
            _c0 = __import__("config")
            _c0.OTHER_POLICY = "all"
            b = CallBudget()
            _, trO2 = answer(r, "QUESTION 9) Odd question with no keywords\n(A) x\n(B) y", list("AB"), b)
            assert "route" not in trO2 and set(trO2["domains_used"]) == set(_c0.DOMAINS), trO2
            _c0.OTHER_POLICY = "closed"
            _c0.RAG_DOMAINS = ["Psychology"]                       # question is Law -> closed-book by policy
            b = CallBudget()
            _, trP = answer(r, q, list("ABCD"), b)
            assert trP["route"] == "closed-domain-policy" and b.used == 2, trP
            _c0.RAG_DOMAINS = None
            # length gate: long prompt -> closed-book, 1 call, no retrieval
            import config as _c
            _c.RAG_MAX_PROMPT_CHARS = 50
            b = CallBudget()
            _, trL = answer(r, q, list("ABCD"), b)
            assert b.used == 1 and trL.get("gated") == "length", (b.used, trL)
            _c.RAG_MAX_PROMPT_CHARS = 0
            # domain-mode all, llm_only
            b = CallBudget()
            _, tr = answer(r, q, list("ABCD"), b, domain_mode="all")
            assert set(tr["domains_used"]) == set(config.DOMAINS)
            b = CallBudget()
            answer(r, q, list("ABCD"), b, mode="llm_only")
            assert b.used == 1

        # ---- full run.py over a CSV ----------------------------------------------------------
        import pandas as pd
        qs = [("QUESTION 1) What did Skinner study?\n(A) Reinforcement\n(B) Easements\n(C) Inventory\n(D) Sartre", "(A)", "psychology"),
              ("QUESTION 2) Which philosopher proposed the categorical imperative, duty and universal law?\n(A) Bentham\n(B) Kant\n(C) Augustus\n(D) Bowlby", "(B)", "philosophy"),
              ("QUESTION 3) Odd question with no keywords\n(A) x\n(B) y", "(A)", "other")]
        csv_in = os.path.join(tmp, "in.csv")
        pd.DataFrame({"prompts": [q for q, _, _ in qs], "answers": [a for _, a, _ in qs],
                      "source": [s for _, _, s in qs]}).to_csv(csv_in, index=False)
        csv_out = os.path.join(tmp, "out.csv")
        import run
        sys.argv = ["run.py", "--input", csv_in, "--output", csv_out, "--index-root", idx,
                    "--log", os.path.join(tmp, "log.jsonl"), "--workers", "2"]
        run.main()
        out = pd.read_csv(csv_out)
        assert list(out.columns) == ["question_id", "responses"] and len(out) == 3
        assert out["responses"].str.fullmatch(r"\[ANSWER\]: \([A-J]\)").all(), out
        print(out.to_string())
        print("\nALL TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
