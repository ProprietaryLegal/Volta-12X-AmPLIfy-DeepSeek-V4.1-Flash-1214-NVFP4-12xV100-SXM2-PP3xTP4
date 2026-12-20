#!/usr/bin/env python3
"""Fill the speed tables and the speed chart of this repository from one bench file (standard library only).

usage: python3 tools/speed_tables.py BENCH.jsonl [--conditions "..."] [--html FILE] [--svg-dir DIR] [--no-repo]

Writes, from the jsonl alone (nothing typed here but the conditions line):
  README.md                     the block between <!-- speed:begin --> and <!-- speed:end -->
  docs/speed-1214.md            every cell of the file
  docs/img/speed-1214-{light,dark}.svg
  --html FILE                   optional: the same two README tables as HTML, between the <!-- speed:begin --> and
                                <!-- speed:end --> lines of FILE (a web page's source)
  --svg-dir DIR                 optional: also write the two charts into DIR
  --no-repo                     write only --html and --svg-dir (this script copied beside a web page's source)

One jsonl row per cell, as the bench writes it: kind (code, prose, ...), length (prompt tokens), streams (requests
released together), ttft_s (each request's first token, sorted), prefill_total (prompt tokens of all requests over the
time to the last first token), decode_each (each request's own writing rate, sorted), decode_sum_of_rates. Any other
field is ignored. A cell missing from the file is left out; a duplicated cell stops the script.
"""
import argparse, html, json, pathlib, re, sys

# The one line to change when the bench conditions change:
CONDITIONS = ("DeepSeek-V4.1-Flash-1214, kit PP3KIT23-over-cut (92 rows, 2026-12-20), twelve V100-SXM2 32 GB at 185 W a card, no "
              "clock ceiling, memory clock 1,053 MHz on the middle stage's four cards and stock 877.5 MHz on the other eight; "
              "greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell")

KINDS = ("code", "prose")            # shown in this order; other kinds in the file are ignored
ROOT = pathlib.Path(__file__).resolve().parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {"light": dict(surface="#fcfcfb", ink="#1a1a19", ink2="#5c5b56", grid="#e4e3df", s1="#2a78d6", s2="#eb6834"),
          "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#34332f", s1="#3987e5", s2="#d95926")}


def load(path):
    cells = {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["kind"] not in KINDS:
            continue
        key = (r["kind"], r["length"], r["streams"])
        if key in cells:
            raise SystemExit(f"INCONCLUSIVE: cell {key} appears twice in {path}")
        cells[key] = r
    if not cells:
        raise SystemExit(f"INCONCLUSIVE: no {'/'.join(KINDS)} cell in {path}")
    return cells


K = lambda n: f"{n // 1024}K"
f0 = lambda x: f"{x:,.0f}"
f1 = lambda x: f"{x:.1f}"
span = lambda v, f=f0: f(v[0]) if len(v) == 1 or f(v[0]) == f(v[-1]) else f"{f(v[0])} to {f(v[-1])}"
secs = lambda v: span(v, lambda x: f"{x:.1f}") + " s"


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def one_request(c):
    kinds = [k for k in KINDS if any(key[0] == k for key in c)]
    lengths = sorted({n for (_, n, s) in c if s == 1})
    head = ["Context"] + [f"{k.capitalize()}: writing, tok/s" for k in kinds] + \
           [f"{k.capitalize()}: reading, tok/s" for k in kinds] + ["First token"]
    rows = []
    for n in lengths:
        got = [c.get((k, n, 1)) for k in kinds]
        rows.append([K(n)] + [f1(r["decode_each"][0]) if r else "-" for r in got] +
                    [f0(r["prefill_total"]) if r else "-" for r in got] +
                    [secs(sorted(r["ttft_s"][0] for r in got if r))])
    return head, rows


def together(c, n, reads=False):
    kinds = [k for k in KINDS if any(key[0] == k for key in c)]
    streams = sorted({s for (_, m, s) in c if m == n})
    head = ["Requests"] + sum(([f"{k.capitalize()}: each, tok/s", f"{k.capitalize()}: sum, tok/s"] for k in kinds), []) + \
           ([f"{k.capitalize()}: reading, tok/s" for k in kinds] if reads else []) + ["First tokens"]
    rows = []
    for s in streams:
        got = [c.get((k, n, s)) for k in kinds]
        row = [str(s)]
        for r in got:
            row += [span(r["decode_each"], f1), f0(r["decode_sum_of_rates"])] if r else ["-", "-"]
        if reads:
            row += [f0(r["prefill_total"]) if r else "-" for r in got]
        firsts = sorted(t for r in got if r for t in r["ttft_s"])
        row.append(secs(firsts))
        rows.append(row)
    return head, rows


def readme_block(c):
    h1, r1 = one_request(c)
    n = 32768 if any(m == 32768 and s > 1 for (_, m, s) in c) else max(m for (_, m, s) in c if s > 1)
    h2, r2 = together(c, n)
    return (f"Conditions: {CONDITIONS}.\n\n**One request** (writing is the request's own output rate after its first token; "
            f"reading is the prompt over the time to the first token):\n\n{md(h1, r1)}\n\n"
            f"**Several requests at once, {K(n)} tokens each**, released together (each request's own writing rate, their "
            f"sum, and the first tokens from the first to the last request):\n\n{md(h2, r2)}"), (h1, r1, h2, r2, n)


def full(c):
    h1, r1 = one_request(c)
    parts = [f"# Speed of the 1214 build, every cell\n\nWritten by `tools/speed_tables.py` from the bench file; do not edit "
             f"by hand.\n\nConditions: {CONDITIONS}.\n\n"
             "Columns: *writing* is a request's own output tokens over the time from its first to its last token; *sum* "
             "adds those rates over the requests of a cell; *reading* is all prompt tokens of the cell over the time to the "
             "last first token; *first tokens* run from the first request's to the last request's.\n\n## One request\n\n"
             + md(h1, r1)]
    for n in sorted({m for (_, m, s) in c if s > 1}):
        h, r = together(c, n, reads=True)
        parts.append(f"## {K(n)} tokens a request\n\n{md(h, r)}")
    return "\n\n".join(parts) + "\n"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;")


def chart(c, th):
    W, H, top, bottom, px, pw = 880, 380, 104, 316, [64, 476], 340
    lengths = sorted({n for (_, n, s) in c if s == 1})
    kinds = [k for k in KINDS if any(key[0] == k for key in c)]
    colors = [th["s1"], th["s2"]]
    t = lambda x, y, s, size, fill, a="start", w="normal": (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" '
        f'font-size="{size}" fill="{fill}" text-anchor="{a}" font-weight="{w}">{esc(s)}</text>')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
           f'aria-label="Writing and reading speed of one request by context length">',
           f'<rect width="{W}" height="{H}" fill="{th["surface"]}"/>',
           t(24, 36, "DeepSeek-V4.1-Flash-1214 on twelve V100s: one request", 18, th["ink"], w="600"),
           t(24, 60, "Tokens per second by prompt length, code and prose, read cold", 13, th["ink2"])]
    for i, k in enumerate(kinds):
        x = 680 + i * 100
        out += [f'<rect x="{x}" y="52" width="14" height="4" fill="{colors[i]}"/>', t(x + 20, 59, k.capitalize(), 12, th["ink2"])]
    for p, (title, field) in enumerate((("Writing, tok/s", lambda r: r["decode_each"][0]), ("Reading, tok/s", lambda r: r["prefill_total"]))):
        vals = [field(c[(k, n, 1)]) for k in kinds for n in lengths if (k, n, 1) in c]
        hi = max(vals) * 1.15
        step = [s for s in (25, 50, 100, 250, 500, 1000, 2000, 2500, 5000) if hi / s <= 6][0]
        y = lambda v: bottom - (bottom - top) * v / hi
        x = lambda i: px[p] + pw * i / max(1, len(lengths) - 1)
        out.append(t(px[p], top - 12, title, 13, th["ink"], w="600"))
        v = 0
        while v <= hi:
            out += [f'<line x1="{px[p]}" x2="{px[p] + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{th["grid"]}"/>',
                    t(px[p] - 6, y(v) + 4, f"{v:,}", 11, th["ink2"], "end")]
            v += step
        for i, n in enumerate(lengths):
            out.append(t(x(i), bottom + 18, K(n), 11, th["ink2"], "middle"))
        for j, k in enumerate(kinds):
            pts = [(x(i), y(field(c[(k, n, 1)]))) for i, n in enumerate(lengths) if (k, n, 1) in c]
            out.append(f'<polyline fill="none" stroke="{colors[j]}" stroke-width="2.5" points="'
                       + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
            out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{colors[j]}"/>' for a, b in pts]
        out.append(t(px[p] + pw / 2, bottom + 40, "prompt length, tokens", 11, th["ink2"], "middle"))
    out.append(t(24, H - 8, CONDITIONS[:150] + ("..." if len(CONDITIONS) > 150 else ""), 10, th["ink2"]))
    return "\n".join(out + ["</svg>"]) + "\n"


def html_tables(h1, r1, h2, r2, n):
    tab = lambda h, r: ("<div class=\"table-scroll\">\n<table>\n<thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in h) + "</tr></thead>\n<tbody>\n"
                        + "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in row) + "</tr>\n" for row in r)
                        + "</tbody>\n</table>\n</div>")
    return (f"<p class=\"speed-conditions\">{html.escape(CONDITIONS)}.</p>\n<h3>One request</h3>\n{tab(h1, r1)}\n"
            f"<h3>Several requests at once, {K(n)} tokens each</h3>\n{tab(h2, r2)}\n")


def replace_block(path, begin, end, body):
    text = path.read_text()
    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if len(pat.findall(text)) != 1:
        raise SystemExit(f"INCONCLUSIVE: {path} must hold exactly one {begin} ... {end} block")
    path.write_text(pat.sub(lambda m: f"{begin}\n{body}\n{end}", text))


def main():
    global CONDITIONS
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--conditions")
    ap.add_argument("--html", help="also replace the <!-- speed:begin --> block of this HTML file")
    ap.add_argument("--svg-dir", help="also write the two charts into this folder")
    ap.add_argument("--no-repo", action="store_true", help="do not write README.md, docs/speed-1214.md or docs/img")
    a = ap.parse_args()
    if a.conditions:
        CONDITIONS = a.conditions
    c = load(a.bench)
    block, parts = readme_block(c)
    done = []
    if not a.no_repo:
        replace_block(ROOT / "README.md", "<!-- speed:begin -->", "<!-- speed:end -->", block)
        (ROOT / "docs/speed-1214.md").write_text(full(c))
        for name, th in THEMES.items():
            (ROOT / f"docs/img/speed-1214-{name}.svg").write_text(chart(c, th))
        done += ["README.md", "docs/speed-1214.md", "docs/img/speed-1214-{light,dark}.svg"]
    if a.html:
        replace_block(pathlib.Path(a.html), "<!-- speed:begin -->", "<!-- speed:end -->", html_tables(*parts))
        done.append(a.html)
    if a.svg_dir:
        for name, th in THEMES.items():
            (pathlib.Path(a.svg_dir) / f"speed-1214-{name}.svg").write_text(chart(c, th))
        done.append(f"{a.svg_dir}/speed-1214-{{light,dark}}.svg")
    if not done:
        raise SystemExit("nothing to write: --no-repo needs --html or --svg-dir")
    print(f"{len(c)} cells -> " + ", ".join(done))


if __name__ == "__main__":
    sys.exit(main())
