"""Deterministic table reader for ewha.pdf (no LLM, no API).

The PDF text layer lists table cells in an order that breaks rows (and sometimes
puts a whole table after a later article). Here every table is rebuilt from glyph
coordinates and ruling lines, then put back at its real position on the page:
page text = lines above the table + markdown table + lines below.
"""
import pypdfium2.raw as pdfium_c

DEGREE_PAGES = {30, 31, 33, 38, 51, 52}      # 대학 | 학위의 종류 | 학과 또는 전공
CONTINUED = {31, 52}                         # table continues from the previous page
QUOTA_PAGES = set(range(39, 51))             # 별표 1 (입학정원)
GRADE_PAGES = {9: "each", 20: "bracket"}     # 등급 | 성적점 (no ruling lines)
RULED_PAGES = {53}
DOTS = "\u00b7\u2024\u2027\u30fb"
ALL_PAGES = DEGREE_PAGES | QUOTA_PAGES | set(GRADE_PAGES) | RULED_PAGES


def _glyphs(tp):
    out = []
    for i in range(tp.count_chars()):
        ch = tp.get_text_range(i, 1)
        if not ch.strip() or "\uf000" <= ch <= "\uf8ff":   # brackets drawn as symbols
            continue
        if ch in "\ufffe\u2010":
            ch = "-"                         # the hyphen of A-, B-, ... on p.20
        l, b, r, t = tp.get_charbox(i, loose=True)
        out.append((ch, (l + r) / 2, (b + t) / 2, l))
    return out


def _uniq(v, tol=2):
    out = []
    for x in sorted(v):
        if not out or x - out[-1] > tol:
            out.append(x)
    return out


def _rules(page):
    """(vertical x positions, horizontal rules as [(y, [(x0, x1), ...]), ...])."""
    xs, hs = [], {}
    for o in page.get_objects(max_depth=3):
        if o.type != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        l, b, r, t = o.get_bounds()
        if t - b > 8 and r - l < 2:
            xs.append((l + r) / 2)
        elif t - b < 2:                      # solid line or one dot of a dotted line
            y = (t + b) / 2
            key = next((k for k in hs if abs(k - y) < 1.5), y)
            hs.setdefault(key, []).append((l, r))
    return _uniq(xs), sorted(hs.items(), reverse=True)


def _covers(segs, x0, x1):
    return sum(max(0, min(r, x1) - max(l, x0)) for l, r in segs) > 0.2 * (x1 - x0)


def _rows(glyphs, tol):
    rows = []
    dots = [g for g in glyphs if g[0] in DOTS]   # drawn off the line; attached below
    for g in sorted([g for g in glyphs if g[0] not in DOTS], key=lambda g: -g[2]):
        if rows and abs(rows[-1][0] - g[2]) <= tol:
            rows[-1][1].append(g)
        else:
            rows.append([g[2], [g]])
    for g in dots:
        if rows:
            min(rows, key=lambda r: abs(r[0] - g[2]))[1].append(g)
    return [(y, sorted(gs, key=lambda g: g[1])) for y, gs in rows]


def _txt(gs):
    return "".join(g[0] for g in sorted(gs, key=lambda g: g[1]))


def _md(head, rows):
    return "\n".join([f"| {' | '.join(head)} |", f"|{' --- |' * len(head)}"]
                     + [f"| {' | '.join(r)} |" for r in rows])


def _members(items):
    """[(text, left x)] -> '학부(전공, 전공), ...' using the indentation."""
    base = min(x for _, x in items)
    out = []
    for t, x in items:
        if x > base + 6 and out:
            out[-1][1].append(t)
        else:
            out.append((t, []))
    return ", ".join(t + (f"({', '.join(s)})" if s else "") for t, s in out)


def _degree(tab, state):
    """Rows [대학, 학위, 전공]; a blank 대학/학위 carries down from the row above."""
    groups = []
    for c, d, m in tab:
        if c:
            state["c"] = c
        if d:
            state["d"] = d
        if not m:
            continue
        key = (state.get("c", ""), state.get("d", ""))
        if groups and groups[-1][0] == key and not d:
            if groups[-1][1][-1].endswith("과정의"):   # one major wrapped over two lines
                groups[-1][1][-1] += m
            else:
                groups[-1][1].append(m)
        else:
            groups.append((key, [m]))
    return [[c, d, ", ".join(ms)] for (c, d), ms in groups]


def _quota(body, hs, xs, col, hy, bottom):
    """별표 1: one row per quota number; merged cells keep their members together."""
    n = len(xs) - 1
    ys = [y for y, s in hs if _covers(s, xs[0], xs[1]) and y <= hy + 1]
    out = []
    for top, low in zip(ys, ys[1:]):                       # one college
        part = [g for g in body if low < g[2] < top]
        if not part:
            continue
        if "총계" in _txt(part):
            out.append(["총계", "", _txt([g for g in part if col(g) == n - 1])])
            continue
        inner = [y for y, s in hs if low < y < top and _covers(s, xs[1], xs[2])]
        bounds = sorted({top, low, *inner}, reverse=True)
        college = "".join(_txt(gs) for _, gs in _rows([g for g in part if col(g) == 0], 3))
        for a, b in zip(bounds, bounds[1:]):               # ruled block
            blk = [g for g in part if b < g[2] < a and col(g) > 0]
            groups = []
            if n == 3:
                names = [(_txt(gs), gs[0][3])
                         for _, gs in _rows([g for g in blk if col(g) == 1], 3)]
                if names:
                    groups.append(["", names, _txt([g for g in blk if col(g) == 2])])
            else:                                          # 학부 | 전공 | 정원
                for _, gs in _rows(blk, 3):
                    dept, name, num = (_txt([g for g in gs if col(g) == c]) for c in (1, 2, 3))
                    item = (name, min([g[3] for g in gs if col(g) == 2], default=0))
                    if num or not groups:
                        groups.append([dept, [item], num])
                    else:
                        groups[-1][1].append(item)
            for dept, names, num in groups:
                m = _members(names)
                out.append([college, f"{dept}({m})" if dept else m, num])
    return out


def page_with_table(page, no, state):
    """(text above, markdown table, text below) for one table page. `state` carries
    the open 대학/학위 cell over a page break."""
    if no not in CONTINUED:
        state.clear()
    tp = page.get_textpage()
    gl = _glyphs(tp)
    W, H = page.get_size()
    if no in GRADE_PAGES:
        head, hg = next((y, gs) for y, gs in _rows(gl, 4) if _txt(gs) == "등급성적점")
        split = (hg[1][1] + hg[2][1]) / 2    # between the two header words
        rows, top, bottom = [], head + 8, head - 8
        for y, gs in _rows([g for g in gl if g[2] < head - 6], 7):
            if _txt(gs)[:1] not in "ABCDF":
                continue
            grade = _txt([g for g in gs if g[1] < split])
            rows.append([grade, _txt([g for g in gs if g[1] >= split])])
            bottom = y - 8
            if grade == "F":
                break
        if GRADE_PAGES[no] == "bracket":     # A+/A/A- share one bracketed value
            val = {g[0]: v for g, v in rows if v}
            rows = [[g, v or val[g[0]]] for g, v in rows]
        md = _md(["등급", "성적점"], [[g, v.replace("(", " (", 1)] for g, v in rows])
    else:
        xs, hs = _rules(page)
        full = [y for y, s in hs if _covers(s, xs[0], xs[1]) and _covers(s, xs[-2], xs[-1])]
        top, bottom = max(full), min(full)
        n = len(xs) - 1

        def col(g):
            return min(max(sum(g[1] > x for x in xs) - 1, 0), n - 1)

        def cell(gs, c):
            return [g for g in gs if col(g) == c]

        inside = [g for g in gl if bottom - 2 < g[2] < top + 2]
        hy = max(y for y in full if y < top - 3)           # rule under the header
        head = [_txt(cell([g for g in inside if g[2] > hy], c)) for c in range(n)]
        body = [g for g in inside if g[2] < hy]
        if no in DEGREE_PAGES:
            head = ["대학", "학위의 종류", "학과 또는 전공"]
            rows = _degree([[_txt(cell(gs, c)) for c in range(n)]
                            for _, gs in _rows(body, 3)], state)
        elif no in RULED_PAGES:
            rows = [[" ".join(_txt(gs) for _, gs in _rows(cell(body, c), 4))
                     for c in range(n)]]
        else:
            rows = _quota(body, hs, xs, col, hy, bottom)
            head = ["대학", "모집단위(학부·학과·전공)", "입학정원"]
        md = _md(head, rows)
        if no in QUOTA_PAGES:
            md = "(한 행에 여러 학과·전공이 있으면 입학정원은 그 행 전체의 인원이다.)\n" + md

    def grab(lo, hi):
        return tp.get_text_bounded(0, lo, W, hi).replace("\r\n", "\n").replace("\r", "\n")
    return grab(top, H), md, grab(0, bottom)
