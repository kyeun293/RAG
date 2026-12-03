"""Step 1: raw sources -> one document per file (book) or Wikipedia article.

    python extract.py --kb textbooks [--corpus-dir ...] [--openstax-dir ...]
    python extract.py --kb wiki [--wiki-dir ...]

Writes data/docs_<kb>.jsonl  ({doc_id, kb, title, domain(s), source, text, ...} per line)
and   data/extract_report_<kb>.json  (hashes, removed header/footer lines, covers,
                                       Wikipedia duplicates) for the run record.

Rules (PROJECT_CONTEXT §7, decided 12/03):
- Body text only. Nothing is deleted except the mandatory exclusions
  (L09, covers of L03/L04/L05/L08) and page chrome that is not body text
  (HTML <script>/<style>/<head>, repeated PDF running headers/page numbers).
- One file (volume) = one document. Web books split into many files
  (Manifold, Quarto) are joined in TOC order. One Wikipedia article = one document.
- Wikipedia: OUTLINE__*.json are not in the manifest and are skipped; repeated
  manifest rows are read once; articles stored under several domains are kept once
  per pageid (highest revid; ties -> first raw_file in sorted order), with all
  domains kept in the metadata and the dropped copies written to the report.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

import config

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "caption", "dd", "details", "div", "dl",
    "dt", "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header",
    "hr", "li", "main", "nav", "ol", "p", "pre", "section", "summary", "table", "tbody",
    "td", "tfoot", "th", "thead", "tr", "ul",
}
_SPACES = re.compile(r"[ \t\f\v  -   　]+")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_text(text):
    """Collapse spaces inside lines, strip lines, drop empty lines."""
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def html_to_text(html, root=None):
    """Visible text of an HTML fragment; block elements become line breaks.

    `root` is a callable soup -> element choosing the body part (default <body>).
    <math> is replaced by its alttext when present (otherwise its text).
    """
    soup = BeautifulSoup(html, "lxml")
    for t in soup.find_all(["script", "style", "noscript", "template", "head"]):
        t.decompose()
    for m in soup.find_all("math"):
        alt = m.get("alttext")
        m.replace_with(f" {alt} " if alt else f" {m.get_text(' ', strip=True)} ")
    node = (root(soup) if root else None) or soup.body or soup
    for br in node.find_all("br"):
        br.replace_with("\n")
    for el in node.find_all(_BLOCK_TAGS):
        el.insert_before("\n")
        el.insert_after("\n")
    return normalize_text(node.get_text())


# ----------------------------------------------------------------- OpenStax JSON
def _openstax_page_order(tree):
    order = []

    def walk(node):
        for child in node.get("contents", []):
            if "contents" in child:
                walk(child)
            else:
                order.append(child["id"].split("@")[0])
    walk(tree)
    return order


def extract_openstax(openstax_dir, report):
    manifest = json.load(open(os.path.join(openstax_dir, "openstax-manifest.json"), encoding="utf-8"))
    expected = json.load(open(os.path.join(config.HERE, "openstax_sha256.json"), encoding="utf-8"))["books"]
    docs = []
    for book in manifest["books"]:
        path = os.path.join(openstax_dir, "openstax-" + book["file"])
        digest = sha256_file(path)
        exp = expected[book["slug"]]
        if digest != exp["sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {path}: {digest} != README {exp['sha256']}")
        data = json.load(open(path, encoding="utf-8"))
        assert data["uuid"] == exp["uuid"] and data["version"] == exp["version"], path
        order = _openstax_page_order(data["tree"])
        missing = [p for p in order if p not in data["pages"]]
        unused = sorted(set(data["pages"]) - set(order))
        root = lambda s: s.find(attrs={"data-type": "page"})  # noqa: E731
        text = "\n".join(html_to_text(data["pages"][p], root) for p in order if p in data["pages"])
        docs.append({"doc_id": f"openstax:{book['slug']}", "kb": "textbooks", "format": "openstax_json",
                     "title": book["title"], "domain": book["domain"],
                     "source": f"openstax.org {book['uuid']}@{book['version']}",
                     "file": os.path.basename(path), "text": text})
        report["files"].append({"doc_id": docs[-1]["doc_id"], "file": os.path.basename(path),
                                "sha256": digest, "sha256_ok": True, "pages": len(order),
                                "pages_missing": missing, "pages_not_in_toc": unused,
                                "chars": len(text)})
    return docs


# ---------------------------------------------------------------------- PDF
_ROMAN = re.compile(r"^(?=[ivxlcdm]{1,7}$)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$", re.I)


def _norm_edge(line):
    tokens = ["#" if (t.isdigit() or _ROMAN.match(t)) else t for t in line.split()]
    return " ".join(tokens)


def _is_page_chrome(norm):
    """Running header/footer shape: a page-number token at the start or end."""
    tokens = norm.split()
    return bool(tokens) and (tokens[0] == "#" or tokens[-1] == "#")


def extract_pdf(path, rel, report, min_repeat=3):
    """Pages joined in order; covers dropped; repeated running headers/page numbers dropped.

    A line is treated as a running header/footer when it is one of the first two or
    last two non-empty lines of a page, has a page-number token (digits or a roman
    numeral) at its start or end, and its number-normalized form occurs at the edge of
    at least `min_repeat` pages. A lone page number at a page edge is always dropped.
    Every removed pattern is written to the report so it can be checked.
    """
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    covers = set(config.COVER_PAGES.get(rel, []))
    pages = []
    for i, page in enumerate(pdf):
        raw = page.get_textpage().get_text_range()
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        # pdfium writes U+FFFE for a hyphen at a line break, with no newline after it.
        # Split there so a running footer glued to it becomes its own line; the word is
        # rejoined after header/footer removal.
        raw = re.sub("\ufffe\n?", "\ufffe\n", raw)
        pages.append([_SPACES.sub(" ", line).strip() for line in raw.split("\n")])
    pdf.close()

    def edges(lines):
        idx = [j for j, line in enumerate(lines) if line]
        return set(idx[:2] + idx[-2:])

    counts = collections.Counter()
    for i, lines in enumerate(pages):
        if i in covers:
            continue
        for j in edges(lines):
            counts[_norm_edge(lines[j])] += 1
    removed = collections.Counter()
    examples = {}
    out_pages = []
    for i, lines in enumerate(pages):
        if i in covers:
            continue
        drop = set()
        for j in edges(lines):
            norm = _norm_edge(lines[j])
            if norm == "#" or (_is_page_chrome(norm) and counts[norm] >= min_repeat):
                drop.add(j)
                removed[norm] += 1
                examples.setdefault(norm, lines[j])
        out_pages.append("\n".join(line for j, line in enumerate(lines) if line and j not in drop))
    text = "\n".join(p for p in out_pages if p)
    text = text.replace("\ufffe\n", "").replace("\ufffe", "")     # rejoin hyphenated words
    cover_text = {str(i + 1): "\n".join(l for l in pages[i] if l)[:300] for i in sorted(covers)}
    report_entry = {"pages": len(pages), "cover_pages_excluded": [i + 1 for i in sorted(covers)],
                    "cover_text_preview": cover_text,
                    "removed_edge_lines": sum(removed.values()),
                    "removed_patterns": [{"pattern": k, "count": v, "example": examples[k]}
                                         for k, v in removed.most_common()]}
    return text, report_entry


# ------------------------------------------------------------ additional 21 books
def _web_files(book_dir):
    index = json.load(open(os.path.join(book_dir, "collection_index.json"), encoding="utf-8"))
    files = [f for f in index["files"] if f.get("order") is not None]
    return index, sorted(files, key=lambda f: f["order"])


def _check_sha(path, expected, entry):
    digest = sha256_file(path)
    entry.setdefault("sha256", {})[os.path.basename(path)] = digest
    if expected and digest != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}: {digest} != manifest {expected}")


def extract_additional(corpus_dir, report):
    manifest = json.load(open(os.path.join(corpus_dir, "manifest.json"), encoding="utf-8"))
    docs = []
    for book in manifest["books"]:
        if book["id"] in config.EXCLUDED_BOOKS or book.get("overall") != "complete":
            report["skipped_books"].append({"id": book["id"], "overall": book.get("overall")})
            continue
        base = {"kb": "textbooks", "domain": book["domain"], "title": book["title"],
                "source": book.get("source_page") or ""}
        if book["method"] in ("manifold", "quarto"):
            book_dir = os.path.join(corpus_dir, book["path"])
            index, files = _web_files(book_dir)
            entry = {"doc_id": f"{book['id']}", "format": book["method"], "files": len(files)}
            parts = []
            for f in files:
                path = os.path.join(book_dir, f["path"])
                _check_sha(path, f.get("sha256"), entry)
                if book["method"] == "manifold":
                    body = json.load(open(path, encoding="utf-8"))["data"]["attributes"]["body"]
                    parts.append(html_to_text(body))
                else:
                    html = open(path, encoding="utf-8").read()
                    parts.append(html_to_text(html, lambda s: s.find("main", id="quarto-document-content")))
            text = "\n".join(p for p in parts if p)
            entry["chars"] = len(text)
            entry["sha256_ok"] = True
            report["files"].append(entry)
            docs.append(dict(base, doc_id=book["id"], format=book["method"],
                             file=book["path"], text=text))
            continue
        for f in book["files"]:
            rel = f["path"]
            assert not rel.startswith("restricted_local"), rel
            path = os.path.join(corpus_dir, rel)
            entry = {"file": rel}
            _check_sha(path, f.get("sha256"), entry)
            stem = os.path.splitext(os.path.basename(rel))[0]
            doc_id = book["id"] if len(book["files"]) == 1 else stem
            if rel.lower().endswith(".pdf"):
                text, info = extract_pdf(path, rel, report)
                entry.update(info, format="pdf")
            elif rel.lower().endswith((".xhtml", ".html")):
                text = html_to_text(open(path, encoding="utf-8").read())
                entry["format"] = "xhtml"
            else:
                raise SystemExit(f"unknown format: {rel}")
            entry.update(doc_id=doc_id, chars=len(text), sha256_ok=True)
            report["files"].append(entry)
            docs.append(dict(base, doc_id=doc_id, format=entry["format"], file=rel, text=text))
    return docs


# ------------------------------------------------------------------ Wikipedia
def extract_wiki(wiki_dir, report):
    with open(os.path.join(wiki_dir, "manifest.jsonl"), encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    by_file = {}
    for line in lines:
        rec = json.loads(line)
        if rec["raw_file"] in by_file:          # repeated row (differs only in retrieved_at)
            report["repeated_manifest_rows"] += 1
            continue
        by_file[rec["raw_file"]] = rec
    by_page = collections.defaultdict(list)
    for raw_file in sorted(by_file):
        by_page[by_file[raw_file]["pageid"]].append(by_file[raw_file])
    report["manifest_rows"] = len(lines)
    report["unique_files"] = len(by_file)
    report["unique_pageids"] = len(by_page)
    docs = []
    for pageid, copies in by_page.items():
        keep = max(copies, key=lambda r: r["revid"])   # max() keeps the first on ties
        if len(copies) > 1:
            report["duplicate_pageids"] += 1
            report["same_revid" if len({c["revid"] for c in copies}) == 1 else "different_revid"] += 1
            report["dropped_copies"].extend(
                {"pageid": pageid, "dropped": c["raw_file"], "dropped_revid": c["revid"],
                 "kept": keep["raw_file"], "kept_revid": keep["revid"]}
                for c in copies if c is not keep)
        data = json.load(open(os.path.join(wiki_dir, keep["raw_file"]), encoding="utf-8"))
        page = data["query"]["pages"][0]
        revid = page.get("revisions", [{}])[0].get("revid")
        if revid != keep["revid"] or page.get("pageid") != pageid:
            report["manifest_mismatch"].append({"raw_file": keep["raw_file"], "revid": revid})
        text = normalize_text(page.get("extract") or "")
        if not text:
            report["empty_extract"].append(keep["raw_file"])
            continue
        docs.append({"doc_id": f"wiki:{pageid}", "kb": "wiki", "format": "wiki_json",
                     "title": keep["title"], "domains": sorted({c["domain"] for c in copies}),
                     "pageid": pageid, "revid": keep["revid"], "url": keep["url"],
                     "retrieved_at": keep["retrieved_at"], "file": keep["raw_file"], "text": text})
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", choices=config.KBS, required=True)
    ap.add_argument("--corpus-dir", default=config.CORPUS_DIR)
    ap.add_argument("--openstax-dir", default=config.OPENSTAX_DIR)
    ap.add_argument("--wiki-dir", default=config.WIKI_DIR)
    ap.add_argument("--out-dir", default=config.DATA_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.kb == "textbooks":
        report = {"kb": "textbooks", "files": [], "skipped_books": []}
        docs = extract_openstax(args.openstax_dir, report) + extract_additional(args.corpus_dir, report)
    else:
        report = {"kb": "wiki", "wiki_dir": os.path.abspath(args.wiki_dir),
                  "repeated_manifest_rows": 0, "duplicate_pageids": 0, "same_revid": 0,
                  "different_revid": 0, "dropped_copies": [], "manifest_mismatch": [],
                  "empty_extract": []}
        docs = extract_wiki(args.wiki_dir, report)

    ids = [d["doc_id"] for d in docs]
    assert len(ids) == len(set(ids)), "duplicate doc_id"
    report["documents"] = len(docs)
    report["chars"] = sum(len(d["text"]) for d in docs)
    out = os.path.join(args.out_dir, f"docs_{args.kb}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    report["docs_sha256"] = sha256_file(out)
    with open(os.path.join(args.out_dir, f"extract_report_{args.kb}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"{len(docs)} documents, {report['chars']:,} chars -> {out}")
    if args.kb == "textbooks":
        for e in report["files"]:
            if e.get("cover_pages_excluded"):
                print(f"  cover excluded {e['file']} p{e['cover_pages_excluded']}: "
                      f"{e['cover_text_preview']!r}")
    else:
        print(f"  repeated rows {report['repeated_manifest_rows']}, duplicate pageids "
              f"{report['duplicate_pageids']} (same revid {report['same_revid']}, different "
              f"{report['different_revid']}), dropped copies {len(report['dropped_copies'])}, "
              f"revid mismatches {len(report['manifest_mismatch'])}, empty {len(report['empty_extract'])}")


if __name__ == "__main__":
    main()
