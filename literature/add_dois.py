import json, re, sys, time, difflib
from crossref_check import q
src = open("refs_in.bib", encoding="utf8").read()
entries = re.split(r"(?=^@)", src, flags=re.M)
out, log = [], []
def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())
for e in entries:
    m = re.match(r"@(\w+)\{([^,]+),", e)
    if not m or re.search(r"^\s*doi\s*=", e, re.M | re.I):
        out.append(e); continue
    key = m.group(2)
    t = re.search(r"^\s*title\s*=\s*[{\"](.+?)[}\"]\s*,?\s*$", e, re.M | re.I)
    a = re.search(r"^\s*author\s*=\s*[{\"](.+?)[}\"]", e, re.M | re.I)
    if not t:
        out.append(e); continue
    title = re.sub(r"[{}\\]", "", t.group(1))
    first = (a.group(1).split(" and ")[0].split(",")[0] if a else "")
    try:
        r = q(title, first)
    except Exception as ex:
        log.append((key, "ERR", str(ex))); out.append(e); continue
    best = None
    for it in r:
        s = difflib.SequenceMatcher(None, norm(title), norm(it["title"] or "")).ratio()
        if best is None or s > best[0]: best = (s, it)
    if best and best[0] >= 0.93 and best[1]["doi"]:
        doi = best[1]["doi"]
        e = re.sub(r"\}\s*$", f",\n  doi = {{{doi}}}\n}}\n", e.rstrip(), count=1)
        log.append((key, f"{best[0]:.2f}", doi))
    else:
        log.append((key, f"{best[0]:.2f}" if best else "none", "NO-MATCH " + (best[1]["title"][:60] if best else "")))
    out.append(e)
    time.sleep(0.4)
open("refs_with_doi.bib", "w", encoding="utf8").write("".join(out))
for l in log: print(*l)
