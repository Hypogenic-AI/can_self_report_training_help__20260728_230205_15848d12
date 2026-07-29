#!/usr/bin/env python3
"""Manual paper search via Semantic Scholar + arXiv APIs (paper-finder service unavailable)."""
import sys, time, json, urllib.parse
import requests

S2 = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,year,authors,abstract,citationCount,externalIds,openAccessPdf,url"

def s2_search(query, limit=12):
    for attempt in range(4):
        try:
            r = requests.get(S2, params={"query": query, "limit": limit, "fields": FIELDS}, timeout=30)
            if r.status_code == 200:
                return r.json().get("data", [])
            if r.status_code in (429, 500, 503):
                time.sleep(3 * (attempt + 1)); continue
            return []
        except Exception as e:
            time.sleep(3);
    return []

def fmt(p):
    auth = ", ".join(a["name"] for a in (p.get("authors") or [])[:4])
    ext = p.get("externalIds") or {}
    arx = ext.get("ArXiv")
    pdf = (p.get("openAccessPdf") or {}).get("url")
    ab = (p.get("abstract") or "")[:600]
    return {
        "title": p.get("title"), "year": p.get("year"), "authors": auth,
        "citations": p.get("citationCount"), "arxiv": arx, "pdf": pdf,
        "url": p.get("url"), "abstract": ab,
    }

if __name__ == "__main__":
    queries = sys.argv[1:]
    for q in queries:
        print("\n" + "=" * 90)
        print("QUERY:", q)
        print("=" * 90)
        res = s2_search(q)
        for p in res:
            f = fmt(p)
            print(f"\n[{f['year']}] {f['title']}  (cites={f['citations']})")
            print(f"  authors: {f['authors']}")
            print(f"  arxiv: {f['arxiv']}  pdf: {f['pdf']}")
            print(f"  abstract: {f['abstract']}")
        time.sleep(1.5)
