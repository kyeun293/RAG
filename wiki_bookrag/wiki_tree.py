"""Document tree for the Wikipedia KB written by collect_wiki_v2.py.

Input  (per KB folder):  manifest.jsonl  +  raw/<domain>__<pageid>__<title>.json
        raw = the untouched MediaWiki response; the text is query.pages[0].extract
        (plain text, headings written as "== Heading ==", "=== Sub ===").

Tree (BookRAG's document tree T, adapted):

    domain
    └── article (doc)                      title, pageid, url, sources (outline/category labels)
        └── chunk  (retrieval unit)        heading path ("Remedies > Damages") + text

Sections are packed into chunks of ~CHUNK_TARGET_CHARS: tiny sections are merged with
their neighbours (the merged heading is kept inline as "[Heading]"), long sections are
split at paragraph / sentence boundaries. Non-content sections (References, See also...)
are dropped.
"""
import json
import os
import re

import config

HEADING_RE = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.M)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


# -----------------------------------------------------------------------------
# manifest / raw files
# -----------------------------------------------------------------------------
def read_manifest(kb_dir):
    """{domain: [record, ...]} (one record per (domain, pageid), file order)."""
    path = os.path.join(kb_dir, "manifest.jsonl")
    seen, by_domain = set(), {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["domain"], rec.get("pageid"))
            if key in seen:
                continue
            seen.add(key)
            by_domain.setdefault(rec["domain"], []).append(rec)
    return by_domain


def load_extract(kb_dir, rec):
    """Plain-text article body of a manifest record ('' if the raw file is unusable)."""
    path = os.path.join(kb_dir, rec["raw_file"])
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return (data["query"]["pages"][0].get("extract") or "")
    except (OSError, ValueError, KeyError, IndexError):
        return ""


# -----------------------------------------------------------------------------
# sections -> chunks
# -----------------------------------------------------------------------------
def split_sections(extract):
    """[(heading_path, text)]; the lead (before the first heading) has path []."""
    sections, stack, last, cur_path = [], [], 0, []
    for m in HEADING_RE.finditer(extract):
        sections.append((cur_path, extract[last:m.start()].strip()))
        level, title = len(m.group(1)), m.group(2).strip()
        stack = [(lv, t) for lv, t in stack if lv < level]
        stack.append((level, title))
        cur_path = [t for _, t in stack]
        last = m.end()
    sections.append((cur_path, extract[last:].strip()))
    return [(p, t) for p, t in sections if t]


def _split_long(par, max_chars):
    out, cur = [], ""
    for sent in SENT_RE.split(par):
        while len(sent) > max_chars:                       # no sentence boundary: hard cut
            if cur:
                out.append(cur)
                cur = ""
            out.append(sent[:max_chars])
            sent = sent[max_chars:]
        if cur and len(cur) + 1 + len(sent) > max_chars:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}" if cur else sent
    if cur:
        out.append(cur)
    return out


def split_text(text, max_chars):
    """Split at paragraph boundaries into pieces <= max_chars."""
    out, cur = [], ""
    for par in (p.strip() for p in re.split(r"\n+", text)):
        if not par:
            continue
        if len(par) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_split_long(par, max_chars))
        elif cur and len(cur) + 1 + len(par) > max_chars:
            out.append(cur)
            cur = par
        else:
            cur = f"{cur}\n{par}" if cur else par
    if cur:
        out.append(cur)
    return out


def _label(path):
    return " > ".join(path) if path else "Introduction"


def make_chunks(extract, target=config.CHUNK_TARGET_CHARS, max_chars=config.CHUNK_MAX_CHARS,
                min_chars=config.CHUNK_MIN_CHARS):
    """-> [(heading_label, text)] for one article."""
    sections = [(p, t) for p, t in split_sections(extract)
                if not (p and p[0].strip().lower() in config.DROP_SECTIONS)]
    pieces = [(p, part) for p, t in sections for part in split_text(t, max_chars)]
    chunks, cur, cur_path, last_path = [], "", [], None
    for path, part in pieces:
        if not cur:
            cur, cur_path, last_path = part, path, path
            continue
        add = part if path == last_path else f"[{_label(path)}]\n{part}"
        joined = len(cur) + 1 + len(add)
        if joined <= target or (len(cur) < min_chars and joined <= max_chars):
            cur = f"{cur}\n{add}"
        else:
            chunks.append((_label(cur_path), cur))
            cur, cur_path = part, path
        last_path = path
    if cur:
        if chunks and len(cur) < min_chars and len(chunks[-1][1]) + 1 + len(cur) <= max_chars:
            h, t = chunks[-1]
            chunks[-1] = (h, f"{t}\n{cur}")
        else:
            chunks.append((_label(cur_path), cur))
    return chunks


def build_domain_tree(kb_dir, domain, records, max_docs=None, log=print):
    """-> {"docs": [...], "chunks": [...]}  (chunk["doc"] indexes into docs)."""
    docs, chunks, missing, empty = [], [], 0, 0
    for rec in records:
        if max_docs and len(docs) >= max_docs:
            break
        extract = load_extract(kb_dir, rec)
        if not extract:
            missing += 1
            continue
        parts = make_chunks(extract)
        if not parts:
            empty += 1
            continue
        d = len(docs)
        docs.append({"pageid": rec.get("pageid"), "title": rec["title"], "url": rec.get("url"),
                     "sources": rec.get("sources") or [rec.get("source", "")],
                     "n_chars": len(extract), "n_chunks": len(parts)})
        for k, (heading, text) in enumerate(parts):
            chunks.append({"id": f"{rec.get('pageid')}-{k:03d}", "doc": d, "k": k,
                           "h": heading, "t": text})
    log(f"[{domain}] {len(docs)} docs -> {len(chunks)} chunks "
        f"(unreadable raw files: {missing}, no content: {empty})")
    return {"domain": domain, "docs": docs, "chunks": chunks}


def breadcrumb(tree, chunk):
    return f"{tree['domain']} > {tree['docs'][chunk['doc']]['title']} > {chunk['h']}"


def passage_text(tree, chunk):
    """Text that is embedded / shown: breadcrumb + body."""
    return f"{breadcrumb(tree, chunk)}\n{chunk['t']}"
