"""BookIndex part 1: the document tree T over OpenStax textbooks.

BookRAG builds T from layout blocks + an LLM that assigns heading levels.
OpenStax publishes the structure explicitly (table of contents + semantic HTML),
so the tree is read directly (no layout parser, no LLM, deterministic):

    root
    └── book  (domain tag: law / psychology / business / philosophy / history)
        └── unit / chapter            (TOC levels, any depth)
            └── section page          ("1.1 What Is Philosophy?", "Key Terms", ...)
                └── chunk              <- retrieval unit: a <section> (h3) of the page,
                                          packed/split to <= CHUNK_MAX_CHARS

Exercise / bibliography pages (config.SKIP_PAGE_RE) are dropped.
"""
import glob
import json
import os
import re

from bs4 import BeautifulSoup, NavigableString, Tag

import config

_SKIP = re.compile(config.SKIP_PAGE_RE, re.I)
_WS = re.compile(r"\s+")


def clean_title(html):
    t = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
    return _WS.sub(" ", t).strip()


def _text(el):
    """Readable text of one HTML block (lists, tables, glossary, math)."""
    for m in el.find_all("math"):
        alt = m.get("alttext")
        m.replace_with(f" {alt} " if alt else " " + m.get_text(" ", strip=True) + " ")
    if el.name in ("ul", "ol"):
        items = [_WS.sub(" ", li.get_text(" ", strip=True)) for li in el.find_all("li", recursive=False)]
        return "\n".join(f"- {x}" for x in items if x)
    if el.name == "table" or el.find("table"):
        rows = []
        cap = el.find("caption")
        if cap:
            rows.append(_WS.sub(" ", cap.get_text(" ", strip=True)))
        for tr in el.find_all("tr"):
            cells = [_WS.sub(" ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)
    if el.name == "dl":
        out = []
        for dt in el.find_all("dt"):
            dd = dt.find_next_sibling("dd")
            out.append(f"{dt.get_text(' ', strip=True)}: {dd.get_text(' ', strip=True) if dd else ''}")
        return "\n".join(out)
    return _WS.sub(" ", el.get_text(" ", strip=True))


def _section_title(sec):
    h = sec.find(["h2", "h3", "h4", "h5", "h6"], recursive=False)
    if h is None:
        h = sec.find(attrs={"data-type": "title"}, recursive=False)
    return _WS.sub(" ", h.get_text(" ", strip=True)) if h else ""


def page_blocks(html):
    """[(heading_path, text)] in document order for one page."""
    soup = BeautifulSoup(html, "lxml")
    body = soup.body or soup
    for t in body.find_all(["script", "style", "img", "iframe", "video", "audio"]):
        t.decompose()
    for t in body.find_all(attrs={"data-type": ["footnote-refs", "footnote-ref"]}):
        t.decompose()
    for t in body.find_all(attrs={"data-type": ["exercise", "injected-exercise"]}):
        t.decompose()
    root = body.find(attrs={"data-type": "page"}) or body
    out = []

    def walk(el, path):
        for child in el.children:
            if isinstance(child, NavigableString):
                s = _WS.sub(" ", str(child)).strip()
                if s:
                    out.append((path, s))
                continue
            if not isinstance(child, Tag):
                continue
            if child.name in ("h1", "h2", "h3", "h4", "h5", "h6") or child.get("data-type") in (
                    "document-title", "title"):
                continue
            if child.name == "section":
                walk(child, path + [_section_title(child)])
            elif child.name == "div" and child.find("section", recursive=False):
                walk(child, path)
            else:
                s = _text(child)
                if s:
                    out.append((path, s))

    walk(root, [])
    return out


_NOISE = [re.compile(p, re.I) for p in (
    r"\(?\b(image )?credit[s]?\s*:[^)\n]*\)?", r"https?://\S+", r"\bAccess multimedia content\b",
    r"\bCC BY(-SA|-NC)*( \d\.\d)?\b")]


def _denoise(text):
    for p in _NOISE:
        text = p.sub(" ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _chunks(blocks):
    """Pack blocks of the same top-level <section> into chunks <= CHUNK_MAX_CHARS."""
    groups = []                      # [(top_title, [(path, text)])]
    blocks = [(p, _denoise(t)) for p, t in blocks]
    blocks = [(p, t) for p, t in blocks if len(t) > 2]
    for path, text in blocks:
        top = path[0] if path else ""
        if not groups or groups[-1][0] != top:
            groups.append((top, []))
        groups[-1][1].append((path, text))
    chunks = []
    for top, items in groups:
        cur, size, last_sub = [], 0, None
        for path, text in items:
            sub = " > ".join(p for p in path[1:] if p)
            line = (f"[{sub}] " if sub and sub != last_sub else "") + text
            last_sub = sub
            if cur and size + len(line) > config.CHUNK_MAX_CHARS:
                chunks.append([top, "\n".join(cur)])
                cur, size = [], 0
            # a single huge block (long table) is hard-split
            while len(line) > config.CHUNK_MAX_CHARS * 1.5:
                chunks.append([top, line[:config.CHUNK_MAX_CHARS]])
                line = line[config.CHUNK_MAX_CHARS:]
            cur.append(line)
            size += len(line) + 1
        if cur:
            chunks.append([top, "\n".join(cur)])
    merged = []                      # merge tiny chunks into the next one
    carry = None
    for top, text in chunks:
        if carry:
            top, text = carry[0] or top, carry[1] + "\n" + text
            carry = None
        if len(text) < config.CHUNK_MIN_CHARS:
            carry = (top, text)
            continue
        merged.append((top, text))
    if carry:
        if merged:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n" + carry[1])
        else:
            merged.append(carry)
    return merged


def _node(nid, kind, title, parent=None, text="", **meta):
    return {"id": nid, "kind": kind, "title": title, "text": text.strip(),
            "parent": parent, "children": [], **meta}


def build_tree(raw_dir=config.RAW_DIR, log=print):
    nodes = {"root": _node("root", "root", "OpenStax textbooks")}

    def add(n):
        nodes[n["id"]] = n
        nodes[n["parent"]]["children"].append(n["id"])

    for path in sorted(glob.glob(os.path.join(raw_dir, "*.json"))):
        book = json.load(open(path, encoding="utf-8"))
        slug, domain = book["slug"], book["domain"]
        bid = f"b:{slug}"
        add(_node(bid, "book", book["title"], parent="root", book=slug, domain=domain))
        n_chunks = n_skipped = 0

        def visit(t, parent, depth):
            nonlocal n_chunks, n_skipped
            title = clean_title(t["title"])
            if "contents" in t:
                cid = f"{parent}/c{len(nodes[parent]['children'])}"
                add(_node(cid, "chapter", title, parent=parent, book=slug, domain=domain,
                          depth=depth))
                for c in t["contents"]:
                    visit(c, cid, depth + 1)
                return
            pid = t["id"].split("@")[0]
            bare = re.sub(r"^[\d.]+\s*", "", title)
            if _SKIP.match(bare) or pid not in book["pages"]:
                n_skipped += 1
                return
            sid = f"{slug}:{pid}"
            add(_node(sid, "section", title, parent=parent, book=slug, domain=domain,
                      slug=t.get("slug")))
            for k, (top, text) in enumerate(_chunks(page_blocks(book["pages"][pid]))):
                add(_node(f"{sid}#{k}", "chunk", top or title, parent=sid, text=text,
                          book=slug, domain=domain))
                n_chunks += 1

        for c in book["tree"]["contents"]:
            visit(c, bid, 1)
        log(f"{book['title']}: {n_chunks} chunks ({n_skipped} pages skipped)")
    return nodes


def leaves(nodes):
    return [n for n in nodes.values() if n["kind"] == "chunk"]


def path_of(nodes, nid, short=False):
    """Breadcrumb, e.g. 'Psychology 2e > 6 Learning > 6.2 Classical Conditioning > Extinction'."""
    parts = []
    while nid and nid != "root":
        n = nodes[nid]
        if not (short and n["kind"] == "chapter" and n.get("depth", 1) > 1
                and nodes[n["parent"]]["kind"] == "chapter"):
            parts.append(n["title"])
        nid = n["parent"]
    out = list(reversed(parts))
    if len(out) >= 2 and out[-1] == out[-2]:
        out.pop()
    return " > ".join(out)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    t = build_tree()
    ls = leaves(t)
    sizes = sorted(len(n["text"]) for n in ls)
    print(f"{len(ls)} chunks, {sum(sizes) / 1e6:.1f}M chars, median {sizes[len(sizes) // 2]}, "
          f"max {sizes[-1]}")
    for n in ls[::max(1, len(ls) // 4)][:4]:
        print(f"\n[{n['id']}] {path_of(t, n['id'])}\n{n['text'][:400]}")
