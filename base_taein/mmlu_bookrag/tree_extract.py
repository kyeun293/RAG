"""Step 1: raw sources -> document tree, written as the leaf sections in reading order.

    python tree_extract.py --kb textbooks
    python tree_extract.py --kb wiki         # reads mmlu_b1/data/docs_wiki.jsonl

Writes data/sections_<kb>.jsonl, one line per section:
    {doc_id, kb, domain | domains, doc_title, seq, path: [heading, ...], text}
and data/tree_report_<kb>.json (per document: heading source, headings found / placed, checks).

The text is the B1 text (mmlu_b1/extract.py rules: same files, same SHA-256 checks, same cover and
running-header removal). Only heading positions are added, so for every document the sections
joined back together must equal the B1 document text exactly; this is checked against
mmlu_b1/data/docs_<kb>.jsonl and the run stops on any difference.

Where the headings come from:
- OpenStax JSON: table of contents (chapters, pages) + <h1>-<h6> inside each page.
- PDF with an outline: the outline (bookmark level, page, title); the heading line is found on the
  page by its title, so a section can start mid-page.
- L05, L08 (no outline): heading lines by font size / bold (bookmark_config.FONT_HEADINGS).
- Manifold / Quarto: each file's TOC label + <h1>-<h6> inside the file. XHTML: <h1>-<h6>.
- Wikipedia: "== Heading ==" lines of the extract (level = number of "=").
"""
import argparse
import collections
import hashlib
import json
import os
import re
import warnings

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

import bookrag_config as cfg
import extract as b1x                       # mmlu_b1/extract.py (not modified)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Heading marks inside the text: \x01B<json path>\x02 sets the base path (book part / page),
# \x01H<level>|<title>\x02 opens a heading below it. Marks are removed from the stored text.
_MARK = re.compile(r"\x01(B|H)([^\x02]*)\x02")
_NORM = re.compile(r"[^a-z0-9]+")
_HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]


def norm(s):
    return _NORM.sub("", s.lower())


def mark_base(path):
    return "\x01B" + json.dumps(path, ensure_ascii=False) + "\x02"


def mark_heading(level, title):
    title = re.sub(r"\s+", " ", title.replace("\x01", "").replace("\x02", "")).strip()
    return f"\x01H{level}|{title}\x02"


def split_marked(text):
    """Marked text -> (plain text, [(path, segment)]); segments joined == plain text."""
    sections, base, stack, pos, plain = [], [], [], 0, []
    cur = []

    def flush():
        seg = "".join(cur)
        if seg:
            sections.append((base + [t for _, t in stack], seg))
        cur.clear()

    for m in _MARK.finditer(text):
        piece = text[pos:m.start()]
        cur.append(piece)
        plain.append(piece)
        pos = m.end()
        flush()
        if m.group(1) == "B":
            base, stack = json.loads(m.group(2)), []
        else:
            level, title = m.group(2).split("|", 1)
            level = int(level)
            while stack and stack[-1][0] >= level:
                stack.pop()
            if title:
                stack.append((level, title))
    cur.append(text[pos:])
    plain.append(text[pos:])
    flush()
    return "".join(plain), sections


# ---------------------------------------------------------------------------- HTML
def mark_html_headings(soup, skip_titles=()):
    """Prefix every <h1>-<h6> with a heading mark (its text as title). Headings whose text equals
    one of skip_titles (the page title already in the base path) get no mark."""
    skip = {norm(t) for t in skip_titles}
    n = 0
    for h in soup.find_all(_HEADINGS):
        title = h.get_text(" ", strip=True)
        if not title or norm(title) in skip:
            continue
        h.insert(0, NavigableString(mark_heading(int(h.name[1]), title)))
        n += 1
    return n


def html_to_text_soup(soup, root=None):
    """Same steps as b1x.html_to_text, on a parsed soup (re-serializing the soup would change
    escaped text inside raw-text elements)."""
    for t in soup.find_all(["script", "style", "noscript", "template", "head"]):
        t.decompose()
    for m in soup.find_all("math"):
        alt = m.get("alttext")
        m.replace_with(f" {alt} " if alt else f" {m.get_text(' ', strip=True)} ")
    node = (root(soup) if root else None) or soup.body or soup
    for br in node.find_all("br"):
        br.replace_with("\n")
    for el in node.find_all(b1x._BLOCK_TAGS):
        el.insert_before("\n")
        el.insert_after("\n")
    return b1x.normalize_text(node.get_text())


def html_marked_text(html, root=None, base=None, skip_titles=()):
    """B1 HTML text with heading marks inserted (marks are not whitespace, so the block / line
    rules give the same text once marks are removed)."""
    soup = BeautifulSoup(html, "lxml")
    n = mark_html_headings(soup, skip_titles)
    text = html_to_text_soup(soup, root)
    # A mark is glued to the text after it: the space or line break that html_to_text put after
    # it (mark-only line, or the heading's own leading space) is not in the B1 text.
    text = re.sub(r"(\x02)[ \n]+", r"\1", text)
    if not _MARK.sub("", text):
        return "", n                          # empty file: B1 skips it when joining
    return (mark_base(base) if base is not None else "") + text, n


# ------------------------------------------------------------------------- OpenStax
def openstax_pages(tree):
    """[(page id, [chapter titles..., page title])] in TOC order."""
    out = []

    def walk(node, path):
        for child in node.get("contents", []):
            title = " ".join(BeautifulSoup(child["title"], "lxml").get_text(" ").split())
            if "contents" in child:
                walk(child, path + [title])
            else:
                out.append((child["id"].split("@")[0], path + [title]))
    walk(tree, [])
    return out


def tree_openstax(openstax_dir, report):
    manifest = json.load(open(os.path.join(openstax_dir, "openstax-manifest.json"), encoding="utf-8"))
    expected = json.load(open(os.path.join(cfg.B1_DIR, "openstax_sha256.json"), encoding="utf-8"))["books"]
    docs = []
    root = lambda s: s.find(attrs={"data-type": "page"})  # noqa: E731
    for book in manifest["books"]:
        path = os.path.join(openstax_dir, "openstax-" + book["file"])
        if b1x.sha256_file(path) != expected[book["slug"]]["sha256"]:
            raise SystemExit(f"SHA-256 mismatch: {path}")
        data = json.load(open(path, encoding="utf-8"))
        parts, n_head = [], 0
        for pid, page_path in openstax_pages(data["tree"]):
            if pid not in data["pages"]:
                continue
            text, n = html_marked_text(data["pages"][pid], root, base=page_path, skip_titles=[page_path[-1]])
            parts.append(text)
            n_head += n
        docs.append({"doc_id": f"openstax:{book['slug']}", "kb": "textbooks", "domain": book["domain"],
                     "doc_title": book["title"], "marked": "\n".join(parts)})
        report.append({"doc_id": docs[-1]["doc_id"], "headings_from": "toc+html", "pages": len(parts),
                       "html_headings": n_head})
    return docs


# ------------------------------------------------------------------------------ PDF
def pdf_kept_lines(path, rel):
    """Per page, the lines kept by mmlu_b1 extract_pdf (same rules, copied because that function
    returns only the joined text; the equality check against B1 text guards the copy).
    Cover pages give an empty list so page indices stay those of the PDF."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    covers = set(b1x.config.COVER_PAGES.get(rel, []))
    pages = []
    for page in pdf:
        raw = page.get_textpage().get_text_range().replace("\r\n", "\n").replace("\r", "\n")
        raw = re.sub("￾\n?", "￾\n", raw)
        pages.append([b1x._SPACES.sub(" ", line).strip() for line in raw.split("\n")])
    pdf.close()

    def edges(lines):
        idx = [j for j, line in enumerate(lines) if line]
        return set(idx[:2] + idx[-2:])

    counts = collections.Counter()
    for i, lines in enumerate(pages):
        if i not in covers:
            for j in edges(lines):
                counts[b1x._norm_edge(lines[j])] += 1
    kept = []
    for i, lines in enumerate(pages):
        if i in covers:
            kept.append([])
            continue
        drop = {j for j in edges(lines)
                if (n := b1x._norm_edge(lines[j])) == "#" or (b1x._is_page_chrome(n) and counts[n] >= 3)}
        kept.append([line for j, line in enumerate(lines) if line and j not in drop])
    return kept


def pdf_outline(path):
    """[(level from 1, page index, title)]; entries without a page or with a blank title
    (H04 has such entries) are skipped and counted."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    out, no_page = [], 0
    for bm in pdf.get_toc():
        if not norm(bm.get_title() or ""):
            no_page += 1
            continue
        dest = bm.get_dest()
        page = dest.get_index() if dest is not None else None
        if page is None:
            no_page += 1
            continue
        out.append((bm.level + 1, page, bm.get_title()))
    pdf.close()
    return out, no_page


def pdf_font_headings(path, rules):
    """Heading lines by font: [(level, page index, title)]. Consecutive heading lines of the same
    level in one block are joined (multi-line titles)."""
    import pymupdf
    chapter_re, skip_re = re.compile(cfg.FONT_CHAPTER_RE), re.compile(cfg.FONT_SKIP_RE)
    out = []
    doc = pymupdf.open(path)
    for pno, page in enumerate(doc):
        for block in page.get_text("dict")["blocks"]:
            prev = None
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                text = "".join(s["text"] for s in spans).strip()
                level = None
                if spans and len(text) < 120 and not skip_re.search(text):
                    size, bold = spans[0]["size"], all(s["flags"] & 16 for s in spans)
                    for lv, lo, hi, need_bold in rules:
                        if lo <= size < hi and (bold or not need_bold) and \
                                all(lo <= s["size"] < hi for s in spans):
                            level = lv
                            break
                if level is not None and chapter_re.match(text):
                    level = 1
                if level is None:
                    prev = None
                    continue
                if prev == level and out and out[-1][1] == pno and not chapter_re.match(out[-1][2]) \
                        and not chapter_re.match(text):
                    out[-1] = (level, pno, out[-1][2] + " " + text)
                else:
                    out.append((level, pno, text))
                prev = level
    doc.close()
    return out


_NUMBERING = re.compile(r"^\s*(?:(?:part|chapter|module|unit)\s+)?(?:[0-9]+(?:\.[0-9]+)*|[IVXLC]+)[.):]?\s+", re.I)


def place_headings(kept, headings):
    """Find each heading's line on its page (in order); returns {(page, line): [marks]} and stats."""
    marks = collections.defaultdict(list)
    last = {}
    placed = fallback = 0
    for level, page, title in headings:
        lines = kept[page] if page < len(kept) else []
        start = last.get(page, 0)
        hit = None
        # outline titles often carry a number the page does not print ("1. Module 1: ...", "I Key ...")
        for key in dict.fromkeys([norm(title)[:25], norm(_NUMBERING.sub("", title))[:25]]):
            if not key or hit is not None:
                continue
            for j in range(start, len(lines)):
                if norm("".join(lines[j:j + 3])).startswith(key):
                    hit = j
                    break
            if hit is None:
                for j in range(start, len(lines)):
                    if key in norm("".join(lines[j:j + 2])):
                        hit = j
                        break
        if hit is None:                       # not found on the page: start of the page
            hit, fallback = start if lines else 0, fallback + 1
        else:
            placed += 1
        last[page] = hit
        marks[(page, hit)].append(mark_heading(level, title))
    return marks, placed, fallback


def tree_pdf(path, rel, entry):
    kept = pdf_kept_lines(path, rel)
    if rel in cfg.FONT_HEADINGS:
        headings, no_page = pdf_font_headings(path, cfg.FONT_HEADINGS[rel]), 0
        entry["headings_from"] = "font"
    else:
        headings, no_page = pdf_outline(path)
        entry["headings_from"] = "outline"
    covers = set(b1x.config.COVER_PAGES.get(rel, []))
    headings = [h for h in headings if h[1] not in covers]
    marks, placed, fallback = place_headings(kept, headings)
    lines, pending = [], ""
    for p, page_lines in enumerate(kept):
        for j, line in enumerate(page_lines):
            lines.append(pending + "".join(marks.get((p, j), [])) + line)
            pending = ""
        if not page_lines and marks.get((p, 0)):      # heading on a page with no kept line:
            pending += "".join(marks[(p, 0)])         # goes before the next kept line
    if pending:
        lines.append(pending)
    text = "\n".join(lines).replace("￾\n", "").replace("￾", "")
    entry.update(headings=len(headings), placed=placed, placed_at_page_start=fallback,
                 outline_entries_skipped=no_page,
                 levels=dict(sorted(collections.Counter(h[0] for h in headings).items())))
    return text


# ---------------------------------------------------------------- additional 21 books
def tree_additional(corpus_dir, report):
    manifest = json.load(open(os.path.join(corpus_dir, "manifest.json"), encoding="utf-8"))
    docs = []
    for book in manifest["books"]:
        if book["id"] in b1x.config.EXCLUDED_BOOKS or book.get("overall") != "complete":
            continue
        base = {"kb": "textbooks", "domain": book["domain"], "doc_title": book["title"]}
        if book["method"] in ("manifold", "quarto"):
            book_dir = os.path.join(corpus_dir, book["path"])
            _, files = b1x._web_files(book_dir)
            parts, n_head = [], 0
            for f in files:
                path = os.path.join(book_dir, f["path"])
                if f.get("sha256") and b1x.sha256_file(path) != f["sha256"]:
                    raise SystemExit(f"SHA-256 mismatch: {path}")
                label = b1x.normalize_text(f["label"])
                if book["method"] == "manifold":
                    body = json.load(open(path, encoding="utf-8"))["data"]["attributes"]["body"]
                    text, n = html_marked_text(body, None, base=[label], skip_titles=[label])
                else:
                    html = open(path, encoding="utf-8").read()
                    text, n = html_marked_text(
                        html, lambda s: s.find("main", id="quarto-document-content"),
                        base=[label], skip_titles=[label, f.get("h1") or ""])
                if text:
                    parts.append(text)
                n_head += n
            docs.append(dict(base, doc_id=book["id"], marked="\n".join(parts)))
            report.append({"doc_id": book["id"], "headings_from": "files+html", "files": len(files),
                           "html_headings": n_head})
            continue
        for f in book["files"]:
            rel = f["path"]
            assert not rel.startswith("restricted_local"), rel
            path = os.path.join(corpus_dir, rel)
            if f.get("sha256") and b1x.sha256_file(path) != f["sha256"]:
                raise SystemExit(f"SHA-256 mismatch: {path}")
            stem = os.path.splitext(os.path.basename(rel))[0]
            doc_id = book["id"] if len(book["files"]) == 1 else stem
            entry = {"doc_id": doc_id, "file": rel}
            if rel.lower().endswith(".pdf"):
                text = tree_pdf(path, rel, entry)
            else:
                text, n = html_marked_text(open(path, encoding="utf-8").read())
                entry.update(headings_from="html", html_headings=n)
            report.append(entry)
            docs.append(dict(base, doc_id=doc_id, marked=text))
    return docs


# ------------------------------------------------------------------------ Wikipedia
_WIKI_H = re.compile(r"^(={2,6})\s*(.*?)\s*\1$")


def tree_wiki(b1_docs_path, report):
    docs = []
    with open(b1_docs_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out = []
            for ln in d["text"].split("\n"):
                m = _WIKI_H.match(ln)
                out.append((mark_heading(len(m.group(1)), m.group(2)) if m else "") + ln)
            docs.append({"doc_id": d["doc_id"], "kb": "wiki", "domains": d["domains"],
                         "doc_title": d["title"], "marked": "\n".join(out)})
    report.append({"headings_from": "wiki == lines", "documents": len(docs)})
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", choices=cfg.KBS, required=True)
    ap.add_argument("--corpus-dir", default=cfg.b1.CORPUS_DIR)
    ap.add_argument("--openstax-dir", default=cfg.b1.OPENSTAX_DIR)
    ap.add_argument("--b1-docs", default=None, help="default: mmlu_b1/data/docs_<kb>.jsonl")
    ap.add_argument("--out-dir", default=cfg.DATA_DIR)
    args = ap.parse_args()

    b1_docs_path = args.b1_docs or os.path.join(cfg.b1.DATA_DIR, f"docs_{args.kb}.jsonl")
    report = []
    if args.kb == "textbooks":
        docs = tree_openstax(args.openstax_dir, report) + tree_additional(args.corpus_dir, report)
    else:
        docs = tree_wiki(b1_docs_path, report)

    b1_text = {}
    with open(b1_docs_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            b1_text[d["doc_id"]] = d["text"]
    assert sorted(b1_text) == sorted(d["doc_id"] for d in docs), "document set differs from B1"

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"sections_{args.kb}.jsonl")
    n_sec, depth = 0, collections.Counter()
    by_id = {e.get("doc_id"): e for e in report}
    with open(out, "w", encoding="utf-8") as f:
        for d in docs:
            plain, sections = split_marked(d.pop("marked"))
            if plain != b1_text[d["doc_id"]]:
                i = next((k for k, (a, b) in enumerate(zip(plain, b1_text[d["doc_id"]])) if a != b),
                         min(len(plain), len(b1_text[d["doc_id"]])))
                raise SystemExit(f"{d['doc_id']}: text differs from B1 at char {i}: "
                                 f"{plain[i - 40:i + 40]!r} vs {b1_text[d['doc_id']][i - 40:i + 40]!r}")
            for seq, (path, seg) in enumerate(sections):
                f.write(json.dumps(dict(d, seq=seq, path=path, text=seg), ensure_ascii=False) + "\n")
                depth[len(path)] += 1
            n_sec += len(sections)
            if d["doc_id"] in by_id:
                by_id[d["doc_id"]]["sections"] = len(sections)
    summary = {"kb": args.kb, "documents": len(docs), "sections": n_sec,
               "path_depth": dict(sorted(depth.items())), "b1_docs": os.path.abspath(b1_docs_path),
               "b1_docs_sha256": hashlib.sha256(open(b1_docs_path, "rb").read()).hexdigest(),
               "text_equals_b1": True, "documents_detail": report}
    with open(os.path.join(args.out_dir, f"tree_report_{args.kb}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"{len(docs)} documents, {n_sec:,} sections (text identical to B1) -> {out}")
    print(f"  path depth: {summary['path_depth']}")
    if args.kb == "textbooks":
        for e in report:
            print("  " + ", ".join(f"{k}={v}" for k, v in e.items()))


if __name__ == "__main__":
    main()
