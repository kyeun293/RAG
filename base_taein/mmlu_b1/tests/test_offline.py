"""Offline checks with a fake Upstage client (no API key, no network).

    python tests/test_offline.py

Covers: HTML text extraction, Wikipedia de-duplication, per-document chunking,
resumable index build, two-index top-k merge, the runner (prompt, call settings,
one LLM call per question, output format, order) and eval.py compatibility.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
B1 = os.path.dirname(HERE)
sys.path.insert(0, B1)

import numpy as np    # noqa: E402
import pandas as pd   # noqa: E402

import config         # noqa: E402
import extract        # noqa: E402
import build_index    # noqa: E402
import run as b1run   # noqa: E402

REPO = os.path.dirname(os.path.dirname(B1))


# ------------------------------------------------------------------ fake client
def fake_vec(text, dim=64):
    v = np.zeros(dim, dtype=np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    return (v + 1e-3).tolist()


class FakeClient:
    def __init__(self):
        self.chat_calls, self.embed_calls, self.fail_next_embed = [], 0, 0
        self.embeddings = types.SimpleNamespace(create=self._embed)
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._chat))

    def _embed(self, model, input, encoding_format):
        self.embed_calls += 1
        if self.fail_next_embed:
            self.fail_next_embed -= 1
            raise RuntimeError("simulated crash")
        assert model in (config.EMBED_PASSAGE_MODEL, config.EMBED_QUERY_MODEL)
        assert len(input) <= config.EMBED_BATCH
        data = [types.SimpleNamespace(index=i, embedding=fake_vec(t)) for i, t in enumerate(input)]
        return types.SimpleNamespace(data=list(reversed(data)))   # out of order on purpose

    def _chat(self, **kw):
        self.chat_calls.append(kw)
        content = "Reasoning...\n[ANSWER]: (B)"
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=content))])


FAKE = FakeClient()
config.base_llm.get_client = lambda: FAKE


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("ok  -", msg)


def test_html():
    html = ("<html><head><title>x</title><style>p{}</style></head><body><div data-type='page'>"
            "<h1>1.1 Title</h1><p>This is known as <span>case law</span>. A <em>term</em>.</p>"
            "<script>var a=1;</script><ul><li>one</li><li>two</li></ul>"
            "<math alttext='x^2'><mi>x</mi></math></div></body></html>")
    t = extract.html_to_text(html, lambda s: s.find(attrs={"data-type": "page"}))
    check(t == "1.1 Title\nThis is known as case law. A term.\none\ntwo\nx^2",
          f"html_to_text keeps inline words together, drops script/style: {t!r}")


def test_wiki_dedup(tmp):
    wiki = os.path.join(tmp, "wiki")
    os.makedirs(os.path.join(wiki, "raw"))

    def page(fname, pageid, revid, text):
        with open(os.path.join(wiki, "raw", fname), "w") as f:
            json.dump({"query": {"pages": [{"pageid": pageid, "title": fname, "extract": text,
                                            "revisions": [{"revid": revid}]}]}}, f)
        return {"domain": fname.split("__")[0], "title": fname, "pageid": pageid, "revid": revid,
                "url": "u", "retrieved_at": "t", "raw_file": f"raw/{fname}"}
    a = page("Law__A.json", 1, 10, "Alpha text.")
    b = page("History__A.json", 1, 12, "Alpha text newer.")
    c = page("Law__C.json", 3, 5, "Gamma text.")
    page("OUTLINE__Law.json", 99, 1, "")                          # not in manifest
    rows = [a, b, c, dict(c, retrieved_at="t2")]                   # repeated row
    with open(os.path.join(wiki, "manifest.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    report = {"repeated_manifest_rows": 0, "duplicate_pageids": 0, "same_revid": 0,
              "different_revid": 0, "dropped_copies": [], "manifest_mismatch": [], "empty_extract": []}
    docs = extract.extract_wiki(wiki, report)
    check(len(docs) == 2 and report["repeated_manifest_rows"] == 1, "repeated manifest row read once")
    d1 = [d for d in docs if d["pageid"] == 1][0]
    check(d1["revid"] == 12 and d1["domains"] == ["History", "Law"] and d1["text"] == "Alpha text newer.",
          "duplicate pageid keeps highest revid and all domains")
    check(report["dropped_copies"][0]["dropped"] == "raw/Law__A.json", "dropped copy recorded")
    check(all("OUTLINE" not in d["file"] for d in docs), "OUTLINE files skipped")


def write_docs(path, docs):
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")


def test_chunks(tmp):
    text_a = " ".join(f"alpha{i}" for i in range(300))     # ~2.4k chars
    text_b = "beta " * 30
    p = os.path.join(tmp, "docs_c.jsonl")
    write_docs(p, [{"doc_id": "A", "text": text_a}, {"doc_id": "B", "text": text_b.strip()}])
    chunks, docs = build_index.make_chunks(p, 500, 100)
    a = [c for c in chunks if c[0] == "A"]
    check(all(len(c[2]) <= 500 for c in chunks), "chunks are at most 500 chars")
    check([c[1] for c in a] == [i * 400 for i in range(len(a))], "chunk starts every 400 chars (overlap 100)")
    check(a[-1][1] + 500 >= len(text_a) and chunks[len(a)][0] == "B" and chunks[len(a)][1] == 0,
          "no chunk crosses a document boundary")
    check(a == [("A", i * 400, t) for i, t in enumerate(config.chunk_fixed(text_a, 500, 100))],
          "identical to base_taein chunk_fixed per document")


def build(tmp, kb, docs, argv_extra=()):
    p = os.path.join(tmp, f"docs_{kb}.jsonl")
    write_docs(p, docs)
    out = os.path.join(tmp, "index", kb)
    sys.argv = ["build_index.py", "--kb", kb, "--docs", p, "--index-dir", out, *argv_extra]
    build_index.main()
    return out


def test_index_and_run(tmp):
    old = build_index.SHARD_SIZE
    build_index.SHARD_SIZE = 64                               # several shards in a small test
    tb_docs = [{"doc_id": f"T{i}", "kb": "textbooks", "text": f"textbook topic{i} " * 1000} for i in range(6)]
    tb_docs.append({"doc_id": "T-tort", "kb": "textbooks",
                    "text": "negligence duty breach causation damages tort " * 40})
    wk_docs = [{"doc_id": f"wiki:{i}", "kb": "wiki", "text": f"wikipedia article subject{i} " * 100}
               for i in range(5)]
    # crash in the middle of the textbook build, then resume
    FAKE.fail_next_embed = 0
    chunks, _ = build_index.make_chunks(write_docs(os.path.join(tmp, "x.jsonl"), tb_docs) or
                                        os.path.join(tmp, "x.jsonl"), 500, 100)
    n_shards = (len(chunks) + 63) // 64
    check(n_shards >= 3, f"test index has {n_shards} shards")
    FAKE.embed_calls = 0
    FAKE.fail_next_embed = 0
    orig = build_index.embed_batch
    calls = {"n": 0}

    def crashing(texts, model, max_attempts=10):
        calls["n"] += 1
        if calls["n"] == 5:                                   # inside shard 3
            raise RuntimeError("simulated crash")
        return orig(texts, model, max_attempts)
    build_index.embed_batch = crashing
    try:
        build(tmp, "textbooks", tb_docs, ["--workers", "1"])
        raise AssertionError("expected crash")
    except RuntimeError:
        pass
    build_index.embed_batch = orig
    shard_dir = os.path.join(tmp, "index", "textbooks", "shards")
    saved = sorted(os.listdir(shard_dir))
    missing = [s for s in range(n_shards) if f"{s:05d}.npy" not in saved]
    check(missing == [2] and "00000.npy" in saved, f"completed shards kept after crash: {saved}")
    before = FAKE.embed_calls
    tb = build(tmp, "textbooks", tb_docs, ["--workers", "2"])
    need = sum((len(chunks[s * 64:(s + 1) * 64]) + 31) // 32 for s in missing)
    check(FAKE.embed_calls - before == need, "resume embeds only the missing shard")
    meta = json.load(open(os.path.join(tb, "build_meta.json")))
    vecs = np.load(os.path.join(tb, "vectors.npy"))
    expect = build_index.normalize([fake_vec(c[2]) for c in chunks])
    check(meta["status"] == "complete" and vecs.shape == (len(chunks), 64)
          and np.allclose(vecs, expect, atol=1e-6), "vectors.npy rows match chunks in order")
    check(not os.path.exists(shard_dir), "shards removed after concatenation")
    wk = build(tmp, "wiki", wk_docs)
    build_index.SHARD_SIZE = old

    from b1_retriever import B1Retriever
    r = B1Retriever(["textbooks", "wiki"], {"textbooks": tb, "wiki": wk})
    hits = r.search("Which tort element: negligence duty breach causation?", k=5)
    check(len(hits) == 5 and hits[0]["doc_id"] == "T-tort", "top hit is the relevant textbook chunk")
    check(all(hits[i]["score"] >= hits[i + 1]["score"] for i in range(4)), "merged hits sorted by score")
    hits_w = r.search("wikipedia article subject3", k=5)
    check(hits_w[0]["kb"] == "wiki", "wiki chunk wins for a wiki-like query (global top-k)")

    # runner on the 13 MMLU practice questions of test_samples.csv
    ts = pd.read_csv(os.path.join(REPO, "test_samples.csv"))
    mmlu = ts[~ts["prompts"].str.contains(r"[가-힣]", regex=True)].reset_index(drop=True)
    check(len(mmlu) == 13, "13 English (MMLU-Pro) practice questions")
    inp = os.path.join(tmp, "mmlu13.csv")
    mmlu.to_csv(inp, index=False)
    out = os.path.join(tmp, "results", "b1_tw.csv")
    log = os.path.join(tmp, "logs", "b1_tw.jsonl")
    FAKE.chat_calls.clear()
    sys.argv = ["run.py", "--kb", "both", "--input", inp, "--output", out, "--log", log,
                "--workers", "4", "--textbooks-index", tb, "--wiki-index", wk]
    b1run.main()
    res = pd.read_csv(out)
    check(list(res.columns) == ["question_id", "responses"] and len(res) == 13, "output has 2 columns, 13 rows")
    check(res["question_id"].tolist() == [f"row-{i:04d}" for i in range(1, 14)], "row ids in input order")
    check(all(len(re.findall(r"\[ANSWER\]:\s*\(([A-J])\)", x)) == 1 for x in res["responses"]),
          "exactly one [ANSWER]: (X) per response")
    check(len(FAKE.chat_calls) == 13, "one LLM call per question")
    kw = FAKE.chat_calls[0]
    check(kw["model"] == "solar-mini4-260922" and kw["temperature"] == 0 and kw["max_tokens"] == 4096
          and kw["reasoning_effort"] == "none", "chat settings = base_taein (mini4, T=0, 4096, none)")
    sys_msg, user_msg = kw["messages"][0]["content"], kw["messages"][1]["content"]
    check(sys_msg == config.SYSTEM_B1 and sys_msg.endswith(config.PASSAGE_SENTENCE), "system prompt")
    check(re.match(r"^Context:\n\[1\] .+\n\n\[2\] ", user_msg, re.S) and "\n\n[5] " in user_msg
          and "\n\n[6] " not in user_msg and re.search(r"\n\nQuestion:\nQUESTION\d+\).*\n\nValid options: A, B",
                                                        user_msg, re.S), "user message format")
    recs = [json.loads(l) for l in open(log)]
    check([r["question_id"] for r in recs] == res["question_id"].tolist()
          and all(len(r["retrieved"]) == 5 and r["llm_calls"] == 1 for r in recs), "log in order with 5 hits")
    check(os.path.exists(log.replace(".jsonl", ".meta.json")), "run meta written")
    ev = subprocess.run([sys.executable, os.path.join(REPO, "eval.py"), out, inp],
                        capture_output=True, text=True)
    acc = float(re.search(r"acc: ([\d.]+)%", ev.stdout).group(1))
    exp = (mmlu["answers"].str.strip() == "(B)").mean() * 100
    check(abs(acc - exp) < 1e-9 and "failed" not in ev.stdout, f"official eval.py parses all rows ({acc:.1f}%)")

    # resume: nothing re-asked
    FAKE.chat_calls.clear()
    sys.argv += ["--resume"]
    b1run.main()
    check(len(FAKE.chat_calls) == 0, "--resume skips finished questions")


def test_prompt_matches_yeeun():
    try:
        src = subprocess.run(["git", "-C", REPO, "show",
                              "origin/yeeun:base_taein/openstax_BookRAG/retrieve.py"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        print("skip - yeeun branch not available")
        return
    m = re.search(r'LLM_ONLY_SYSTEM = """(.*?)"""', src, re.S)
    check(m and m.group(1) == config.LLM_ONLY_SYSTEM, "LLM_ONLY_SYSTEM identical to yeeun branch")
    m2 = re.search(r'ANSWER_SYSTEM = """.*?\n(Retrieved textbook passages .*?expert knowledge\.)', src, re.S)
    check(m2 and m2.group(1).replace("Retrieved textbook passages", "Retrieved passages")
          == config.PASSAGE_SENTENCE, "passage sentence = yeeun ANSWER_SYSTEM minus 'textbook'")


if __name__ == "__main__":
    test_html()
    test_prompt_matches_yeeun()
    with tempfile.TemporaryDirectory() as tmp:
        test_wiki_dedup(tmp)
        test_chunks(tmp)
        test_index_and_run(tmp)
    print("all offline checks passed")
