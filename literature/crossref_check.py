import json, re, sys, time, urllib.parse, urllib.request
def q(title, author=""):
    url = "https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(title + " " + author)
    req = urllib.request.Request(url, headers={"User-Agent": "Reliableformer-revision/1.0 (mailto:ankush.kumar@nt.iitr.ac.in)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    out = []
    for it in d["message"]["items"]:
        out.append(dict(doi=it.get("DOI"), title=(it.get("title") or [""])[0], year=(it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                        container=(it.get("container-title") or [""])[0], authors=[a.get("family") for a in it.get("author", [])][:4],
                        volume=it.get("volume"), page=it.get("page"), issue=it.get("issue")))
    return out
if __name__ == "__main__":
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        try:
            res = q(line)
        except Exception as e:
            print(json.dumps({"query": line, "error": str(e)})); continue
        print(json.dumps({"query": line, "top": res[0] if res else None}))
        time.sleep(0.5)
