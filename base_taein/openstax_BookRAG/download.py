"""Download OpenStax books (table of contents + page HTML) from the public
OpenStax archive used by the web reader (openstax.org/books/...).

    python download.py                # books in config.BOOKS
    python download.py --workers 8

Output: data/raw/<slug>.json = {title, slug, uuid, version, domain, tree, pages: {page_id: html}}
Books already downloaded are skipped. Content is CC BY 4.0 (OpenStax).
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import config

BASE = "https://openstax.org"
UA = {"User-Agent": "Mozilla/5.0 (course RAG project; openstax textbook download)"}


def get_json(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def page_ids(tree):
    if "contents" in tree:
        for c in tree["contents"]:
            yield from page_ids(c)
    else:
        yield tree["id"].split("@")[0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(config.RAW_DIR, exist_ok=True)

    release = get_json(f"{BASE}/rex/release.json")
    archive = BASE + release["archiveUrl"]
    cms = get_json(f"{BASE}/apps/cms/api/v2/pages/?type=books.Book"
                   "&fields=title,cnx_id,book_state&limit=250")
    by_title = {b["title"]: b for b in cms["items"]}

    for title, domain in config.BOOKS.items():
        b = by_title.get(title)
        if not b or not b.get("cnx_id") or b["cnx_id"] not in release["books"]:
            print(f"!! not found in catalog: {title}")
            continue
        uuid = b["cnx_id"]
        ver = release["books"][uuid]["defaultVersion"]
        book = get_json(f"{archive}/contents/{uuid}@{ver}.json")
        out = os.path.join(config.RAW_DIR, f"{book['slug']}.json")
        if os.path.exists(out):
            print(f"cached: {title}")
            continue
        ids = list(dict.fromkeys(page_ids(book["tree"])))
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pages = list(pool.map(
                lambda pid: get_json(f"{archive}/contents/{uuid}@{ver}:{pid}.json"), ids))
        rec = {"title": book["title"], "slug": book["slug"], "uuid": uuid, "version": ver,
               "domain": domain, "tree": book["tree"],
               "pages": {pid: p["content"] for pid, p in zip(ids, pages)}}
        with open(out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        os.replace(out + ".tmp", out)
        print(f"{title}: {len(ids)} pages in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
