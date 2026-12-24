#!/usr/bin/env python3
"""Fill the speed tables and the speed chart of this repository from one bench file (standard library only).

usage: python3 tools/speed_tables.py BENCH.jsonl [--before OLD.jsonl --before-name TEXT --after-name TEXT] [--ab AB.json]
                                     [--conditions "..."] [--html FILE] [--svg-dir DIR] [--no-repo] [--provisional]

Writes, from the jsonl alone (nothing typed here but the conditions line):
  README.md                     the block between <!-- speed:begin --> and <!-- speed:end -->
  docs/speed-1214.md            every cell of the file
  docs/img/speed-1214-{light,dark}.svg
  --html FILE                   optional: the same two README tables as HTML, between the <!-- speed:begin --> and
                                <!-- speed:end --> lines of FILE (a web page's source)
  --svg-dir DIR                 optional: also write the two charts into DIR
  --no-repo                     write only --html and --svg-dir (this script copied beside a web page's source)
  --before OLD.jsonl            the same bench of an earlier state of this build: adds docs/img/speed-1214-change-*.svg (one
                                request by context) and speed-1214-chats-*.svg (several chats), a before-and-after table in
                                docs/speed-1214.md and one between <!-- change:begin --> and <!-- change:end --> of README.md
  --ab AB.json                  a test of the two states on the same day and the same cards: {"followup_s": {"1024": [before,
                                after], ...}, "energy_kj": [before, after]}; adds docs/img/speed-1214-followup-*.svg
  --provisional                 stamp every picture and table PROVISIONAL (layout trials; never published)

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
CHATS = 131072                       # context length of the several-chats picture
PROVISIONAL = False
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {"light": dict(surface="#fcfcfb", ink="#1a1a19", ink2="#5c5b56", grid="#e4e3df", s1="#2a78d6", s2="#eb6834"),
          "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#34332f", s1="#3987e5", s2="#d95926")}
THEMES["light"]["past"], THEMES["dark"]["past"] = "#a3a29b", "#85847c"   # the earlier state, always grey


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
            row += ["-", "-"] if not r else [span(r["decode_each"], f1), f0(r["decode_sum_of_rates"])] if simultaneous(r) else ["in turn", "-"]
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
             "last first token; *first tokens* run from the first request's to the last request's; *in turn*: the requests of "
             "this cell were read one after another and never all wrote at the same time, so it has no sum.\n\n## One request\n\n"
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
    out.append(t(24, H - 8, (CONDITIONS if len(CONDITIONS) <= 150 else CONDITIONS[:150].rsplit(", ", 1)[0] + "; all conditions in the text"), 10, th["ink2"]))
    return "\n".join(out + ["</svg>"]) + "\n"


# ---- before and after, one build with itself -------------------------------------------------------------------------

def simultaneous(r):
    """Whether the requests of a cell ever wrote at the same time: a sum of rates means nothing where they took turns."""
    return r["streams"] == 1 or bool(r.get("decode_together"))


def ticks(hi):
    step = next(s for s in (0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000) if hi / s <= 5)
    return [i * step for i in range(int(hi / step) + 1)]


def frame(th, W, H, title, sub, names, foot):
    t = lambda x, y, s, size, fill, a="start", w="normal": (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'fill="{fill}" text-anchor="{a}" font-weight="{w}">{esc(s)}</text>')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">',
           f'<rect width="{W}" height="{H}" fill="{th["surface"]}"/>', t(24, 34, title, 18, th["ink"], w="600"), t(24, 56, sub, 13, th["ink2"])]
    x = 24
    for name, colour in zip(names, (th["past"], th["s1"])):
        out += [f'<rect x="{x}" y="72" width="12" height="12" rx="2" fill="{colour}"/>', t(x + 18, 82, name, 12, th["ink2"])]
        x += 34 + 6.6 * len(name)
    out += [t(24, H - 26 + 14 * i, line, 10, th["ink2"]) for i, line in enumerate(foot)]
    if PROVISIONAL:
        out.append(t(W - 24, 34, "PROVISIONAL", 18, "#d03b3b", "end", "700"))
    return out, t


def lines_panel(out, t, th, x0, w, top, bottom, title, labels, past, now, fmt):
    hi = max(v for v in past + now if v is not None) * 1.12
    y = lambda v: bottom - (bottom - top) * v / hi
    x = lambda i: x0 + w * i / max(1, len(labels) - 1)
    out.append(t(x0, top - 14, title, 13, th["ink"], w="600"))
    for v in ticks(hi):
        out += [f'<line x1="{x0}" x2="{x0 + w}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{th["grid"]}"/>', t(x0 - 6, y(v) + 4, f"{v:,}", 11, th["ink2"], "end")]
    out += [t(x(i), bottom + 18, s, 11, th["ink2"], "middle") for i, s in enumerate(labels)]
    for vals, colour in ((past, th["past"]), (now, th["s1"])):
        pts = [(x(i), y(v)) for i, v in enumerate(vals) if v is not None]
        out.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{colour}" stroke="{th["surface"]}" stroke-width="2"/>' for a, b in pts]


def bars_panel(out, t, th, x0, w, top, bottom, title, labels, past, now, fmt, axis):
    hi = max(past + now) * 1.14
    y = lambda v: bottom - (bottom - top) * v / hi
    band = w / len(labels)
    bw = min(24, (band - 14) / 2)
    out.append(t(x0, top - 14, title, 13, th["ink"], w="600"))
    for v in ticks(hi):
        out += [f'<line x1="{x0}" x2="{x0 + w}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{th["grid"]}"/>', t(x0 - 6, y(v) + 4, f"{v:,}", 11, th["ink2"], "end")]
    for i, name in enumerate(labels):
        mid = x0 + band * (i + 0.5)
        out.append(t(mid, bottom + 18, name, 11, th["ink2"], "middle"))
        for v, left, colour in ((past[i], mid - 1 - bw, th["past"]), (now[i], mid + 1, th["s1"])):
            h = bottom - y(v); r = min(4, h)
            out.append(f'<path fill="{colour}" d="M{left:.1f},{bottom} v{-(h - r):.1f} q0,{-r} {r},{-r} h{bw - 2 * r:.1f} q{r},0 {r},{r} v{h - r:.1f} z"/>')
            anchor = left + bw / 2 + (-3 if colour == th["past"] else 3)
            label = t(anchor, y(v) - 6, fmt(v), 10.5, th["ink"] if colour == th["s1"] else th["ink2"], "middle", "600" if colour == th["s1"] else "normal")
            out.append(label.replace("<text ", f'<text stroke="{th["surface"]}" stroke-width="4" paint-order="stroke" ', 1))   # a gridline never crosses a number
    out.append(t(x0 + w / 2, bottom + 38, axis, 11, th["ink2"], "middle"))


def change_chart(old, new, th, names):
    W, H, top, bottom, w = 880, 400, 134, 316, 232
    lengths = [n for n in sorted({n for (_, n, s) in new if s == 1}) if all((k, n, 1) in c for k in KINDS for c in (old, new))]
    out, t = frame(th, W, H, "One chat: before and after, by length of the prompt", "Tokens per second, prompts read cold. Reading is the code prompt's; prose reads at the same speed", names, FOOT)
    for x0, title, kind, f in ((56, "Reading, tok/s", "code", lambda r: r["prefill_total"]), (344, "Writing code, tok/s", "code", lambda r: r["decode_each"][0]), (624, "Writing prose, tok/s", "prose", lambda r: r["decode_each"][0])):
        lines_panel(out, t, th, x0, w, top, bottom, title, [K(n) for n in lengths], [f(old[kind, n, 1]) for n in lengths], [f(new[kind, n, 1]) for n in lengths], f0)
        out.append(t(x0 + w / 2, bottom + 38, "prompt length, tokens", 11, th["ink2"], "middle"))
    return "\n".join(out + ["</svg>"]) + "\n"


def chats_chart(old, new, th, names):
    W, H, top, bottom, w = 880, 400, 134, 316, 372
    out, t = frame(th, W, H, f"Several chats at once: what they write together, {K(CHATS)} tokens each", "Tokens per second, summed over the chats of a cell, prompts released together", names, FOOT)
    for x0, kind in ((56, "code"), (484, "prose")):
        streams = [s for s in sorted({s for (k, n, s) in new if k == kind and n == CHATS}) if (kind, CHATS, s) in old and simultaneous(old[kind, CHATS, s]) and simultaneous(new[kind, CHATS, s])]
        bars_panel(out, t, th, x0, w, top, bottom, f"{kind.capitalize()}, tok/s", [str(s) for s in streams], [old[kind, CHATS, s]["decode_sum_of_rates"] for s in streams],
                   [new[kind, CHATS, s]["decode_sum_of_rates"] for s in streams], f0, "chats at once")
    return "\n".join(out + ["</svg>"]) + "\n"


def followup_chart(ab, th, names):
    W, H, top, bottom = 880, 400, 134, 316
    out, t = frame(th, W, H, "A follow-up in a long chat, and the energy of the same work", ab["note"], names, ab["foot"])
    turns = sorted(ab["followup_s"].items(), key=lambda kv: int(kv[0]))
    bars_panel(out, t, th, 56, 470, top, bottom, f"First word of the answer, seconds, on a chat of {K(ab['chat'])} tokens", [f"{int(n):,}" for n, _ in turns], [v[0] for _, v in turns], [v[1] for _, v in turns],
               lambda v: f"{v:.2f}", "new tokens in the follow-up")
    bars_panel(out, t, th, 600, 256, top, bottom, "Energy of the whole test, kJ", ["twelve cards"], [ab["energy_kj"][0]], [ab["energy_kj"][1]], f1, "same requests")
    return "\n".join(out + ["</svg>"]) + "\n"


def change_table(old, new, names):
    pct = lambda a, b: f"{f0(a)} -> {f0(b)} ({100 * (b / a - 1):+.1f} %)"
    rows = []
    for n in sorted({n for (_, n, s) in new if s == 1}):
        if all((k, n, 1) in c for k in KINDS for c in (old, new)):
            rows.append([K(n), pct(old["code", n, 1]["prefill_total"], new["code", n, 1]["prefill_total"])] + [pct(old[k, n, 1]["decode_each"][0], new[k, n, 1]["decode_each"][0]) for k in KINDS]
                        + [f'{old["code", n, 1]["ttft_s"][0]:.2f} -> {new["code", n, 1]["ttft_s"][0]:.2f} s'])
    return md(["Context", "Reading, tok/s", "Writing code, tok/s", "Writing prose, tok/s", "First token, code prompt"], rows)


def chats_table(old, new):
    pct = lambda a, b: f"{f0(a)} -> {f0(b)} ({100 * (b / a - 1):+.1f} %)"
    rows = []
    for s in sorted({s for (_, n, s) in new if n == CHATS}):
        cells = [(old.get((k, CHATS, s)), new.get((k, CHATS, s))) for k in KINDS]
        if all(a and b and simultaneous(a) and simultaneous(b) for a, b in cells):
            rows.append([str(s)] + [pct(a["decode_sum_of_rates"], b["decode_sum_of_rates"]) for a, b in cells] + [f'{max(a["ttft_s"][-1] for a, _ in cells):.1f} -> {max(b["ttft_s"][-1] for _, b in cells):.1f} s'])
    return md(["Chats", "Code: sum, tok/s", "Prose: sum, tok/s", "Last first token"], rows)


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
    global CONDITIONS, FOOT, PROVISIONAL
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--conditions")
    ap.add_argument("--html", help="also replace the <!-- speed:begin --> block of this HTML file")
    ap.add_argument("--svg-dir", help="also write the two charts into this folder")
    ap.add_argument("--before", help="the same bench of an earlier state of this build")
    ap.add_argument("--before-name", default="before")
    ap.add_argument("--after-name", default="after")
    ap.add_argument("--foot", action="append", default=[], help="a line under the before-and-after pictures (up to two)")
    ap.add_argument("--ab", help="follow-ups and energy of both states, JSON")
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--no-repo", action="store_true", help="do not write README.md, docs/speed-1214.md or docs/img")
    a = ap.parse_args()
    if a.conditions:
        CONDITIONS = a.conditions
    PROVISIONAL, FOOT = a.provisional, a.foot
    if PROVISIONAL:
        CONDITIONS = "PROVISIONAL. " + CONDITIONS
    c = load(a.bench)
    names, pictures, change = (a.before_name, a.after_name), {}, None
    for name, th in THEMES.items():
        pictures[f"speed-1214-{name}.svg"] = chart(c, th)
    if a.before:
        old = load(a.before)
        if c.keys() - old.keys():
            raise SystemExit(f"INCONCLUSIVE: cells without an earlier figure: {sorted(c.keys() - old.keys())}")
        if gone := sorted(old.keys() - c.keys()):
            print(f"cells of the earlier bench that this one did not run, left out: {gone}")
        for name, th in THEMES.items():
            pictures[f"speed-1214-change-{name}.svg"] = change_chart(old, c, th, names)
            pictures[f"speed-1214-chats-{name}.svg"] = chats_chart(old, c, th, names)
        change = f"{'PROVISIONAL. ' if PROVISIONAL else ''}**One chat**, {names[0]} -> {names[1]}:\n\n{change_table(old, c, names)}\n\n**Several chats at once, {K(CHATS)} tokens each**:\n\n{chats_table(old, c)}"
    if a.ab:
        ab = json.loads(pathlib.Path(a.ab).read_text())
        for name, th in THEMES.items():
            pictures[f"speed-1214-followup-{name}.svg"] = followup_chart(ab, th, (ab["before_name"], ab["after_name"]))
    block, parts = readme_block(c)
    done = []
    if not a.no_repo:
        replace_block(ROOT / "README.md", "<!-- speed:begin -->", "<!-- speed:end -->", block)
        (ROOT / "docs/speed-1214.md").write_text(full(c) + (f"\n## Before and after\n\n{change}\n" if change else ""))
        if change:
            replace_block(ROOT / "README.md", "<!-- change:begin -->", "<!-- change:end -->", change)
        for name, svg in pictures.items():
            (ROOT / "docs/img" / name).write_text(svg)
        done += ["README.md", "docs/speed-1214.md"] + [f"docs/img/{n}" for n in pictures]
    if a.html:
        replace_block(pathlib.Path(a.html), "<!-- speed:begin -->", "<!-- speed:end -->", html_tables(*parts))
        done.append(a.html)
    if a.svg_dir:
        for name, svg in pictures.items():
            (pathlib.Path(a.svg_dir) / name).write_text(svg)
        done.append(f"{a.svg_dir}: {len(pictures)} pictures")
    if not done:
        raise SystemExit("nothing to write: --no-repo needs --html or --svg-dir")
    print(f"{len(c)} cells -> " + ", ".join(done))


if __name__ == "__main__":
    sys.exit(main())
