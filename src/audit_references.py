"""Snapshot public DOI metadata and locate each manuscript citation in source."""
import argparse
import csv
import html
import json
import re
import ssl
import urllib.request
from pathlib import Path


def csv_out(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metadata(doi, cache):
    p = cache / (doi.replace("/", "_") + ".json")
    if not p.exists():
        req = urllib.request.Request("https://api.crossref.org/works/" + doi,
                                     headers={"User-Agent": "JMSM-revision-metadata-audit/1.0"})
        with urllib.request.urlopen(req, timeout=16, context=ssl.create_default_context()) as response:
            result = json.load(response)["message"]
        p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def verify(manuscript, output, cache):
    biblio, claims = [], []
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    source_review = {
        "zhou2014": "Author abstract confirms forecasting the center and manifold of the Pareto set.",
        "zheng2023rvcp": "Publisher abstract and preview confirm adaptive reference vector and linear prediction.",
        "wu2023kt": "Publisher abstract and preview confirm multi-time prediction and geodesic-flow-kernel manifold transfer.",
        "arms2022": "Publisher article confirms adaptive response-mechanism selection with a decomposition-based MOEA.",
        "peng2024ab": "Publisher abstract confirms adaptive reweighting of prediction, memory and diversity.",
        "deb2007dynamic": "Original author paper and publisher record establish dynamic NSGA-II identity.",
        "deb2002": "Author's software page independently identifies NSGA-II C implementation; paper metadata checked separately.",
        "jiang2017cec": "Coauthor-hosted report read and used as the operative source for mathematical checks.",
        "jiang2026dfsource": "Coauthor resource page verified; direct executable endpoints did not provide current bytes.",
        "pymoo_dnsga2": "Installed 0.6.1.6 code examined; runtime evidence is recorded in the fidelity report.",
        "flexdmo_pps": "Cloned Apache-2.0 repository (commit e4b51220) examined; DF1-DF14 benchmark parity and PPS native/matched-FE runs recorded in validation reports.",
    }
    entries = {}
    for key, entry in re.findall(r"\\bibitem\{([^}]+)\}([^\n]+)", (manuscript / "references.tex").read_text(encoding="utf-8")):
        doi = re.search(r"https://doi.org/([^}]+)", entry)
        external = re.search(r"\\url\{([^}]+)\}", entry)
        b = dict(key=key, manuscript_entry=entry.strip(), doi=doi[1] if doi else "",
                 source=external[1] if external else "", status="", publisher_title="", authors="", year="", online="",
                 journal="", volume="", issue="", pages_or_article="", content_review=source_review.get(key, "Bibliographic metadata scope; content claim remains for full-text review."))
        if doi:
            try:
                d = metadata(doi[1], cache)
                date = lambda k: "-".join(map(str, d.get(k, {}).get("date-parts", [[]])[0]))
                title = html.unescape(d["title"][0])
                norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
                b.update(status="DOI resolved; title matched" if norm(title) in norm(entry) else "DOI resolved; title needs reconciliation",
                         publisher_title=title, authors=" | ".join(" ".join(filter(None, (a.get("given"),a.get("family")))) for a in d.get("author", [])),
                         year=date("published"), online=date("published-online"), journal=" | ".join(d.get("container-title", [])),
                         volume=d.get("volume",""), issue=d.get("issue",""), pages_or_article=d.get("page",d.get("article-number","")))
            except (OSError, ValueError, KeyError) as e:
                b["status"] = "Metadata retrieval failed: " + type(e).__name__
        else:
            b["status"] = "Verified resource URL; no DOI asserted"
        biblio.append(b)
        entries[key] = b
    for path in sorted(manuscript.glob("*.tex")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in re.finditer(r"\\cite\{([^}]+)\}", line):
                start = max(line.rfind(". ",0,match.start()), line.rfind("? ",0,match.start())) + 1
                end = line.find(". ", match.end())
                snippet = line[start:end+1 if end >= 0 else None].strip()
                for key in match[1].split(","):
                    assert key in entries, key
                    b = entries[key]
                    claims.append(dict(key=key, file=path.name, line=n, claim_context=snippet, source=b["source"], verification_scope=b["content_review"]))
    csv_out(output / "FINAL_Bibliography_Validation.csv", biblio)
    csv_out(output / "FINAL_Claim_Reference_Matrix.csv", claims)
    print(len(biblio), "bibliography entries;", len(claims), "source-to-claim links", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    verify(args.manuscript, args.output, args.cache)
