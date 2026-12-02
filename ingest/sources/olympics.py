"""Olympic Games history 1896-2016 ("120 years of Olympic history", rgriffin / Sports-Reference, CC0, via TidyTuesday).

Produces medal winners per event, medal tables per Games, and anthropometric profiles (age / height / weight /
BMI) of athletes and medallists per sport and event: useful for talent-ID and body-composition questions."""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from statistics import mean, median

from ..common import STAGING_DIR, http_get, log, write_jsonl

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2021/2021-07-27/olympics.csv"
LICENSE = "CC0 (rgriffin, '120 years of Olympic history'; data from Sports-Reference)"
SRC = "https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-07-27"


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _profile(rows) -> str:
    def stat(key):
        vals = [v for v in (_num(r[key]) for r in rows) if v]
        return (mean(vals), median(vals), len(vals)) if vals else None
    a, h, w = stat("age"), stat("height"), stat("weight")
    bmis = [_num(r["weight"]) / (_num(r["height"]) / 100) ** 2 for r in rows if _num(r["weight"]) and _num(r["height"])]
    parts = []
    if a: parts.append(f"age mean {a[0]:.1f} y (median {a[1]:.0f})")
    if h: parts.append(f"height mean {h[0]:.1f} cm")
    if w: parts.append(f"body mass mean {w[0]:.1f} kg")
    if bmis: parts.append(f"BMI mean {mean(bmis):.1f}")
    return ", ".join(parts)


def run(force: bool = False) -> dict:
    out = STAGING_DIR / "docs_olympics.jsonl"
    if out.exists() and not force:
        log.info("olympics: staging exists, skipping")
        return {"skipped": True}
    text = http_get(URL, as_json=False, timeout=180)
    rows = list(csv.DictReader(io.StringIO(text)))
    docs, results = [], []
    medal_rank = {"Gold": 0, "Silver": 1, "Bronze": 2}

    # medal winners per event (team events collapse to the team)
    by_event = defaultdict(list)
    for r in rows:
        if r["medal"] in medal_rank:
            by_event[(r["season"], r["sport"], r["event"])].append(r)
    for (season, sport, event), rs in by_event.items():
        seen, lines = set(), []
        for r in sorted(rs, key=lambda r: (int(r["year"]), medal_rank[r["medal"]])):
            key = (r["games"], r["medal"], r["team"])
            if key in seen:
                continue
            seen.add(key)
            results.append({"games": r["games"], "year": int(r["year"]), "season": season, "sport": sport, "event": event,
                            "medal": r["medal"], "athlete": r["name"], "team": r["team"], "noc": r["noc"]})
            if r["medal"] == "Gold":
                lines.append(f"{r['year']}: {r['name']} ({r['team']})")
        for k in range(0, len(lines), 40):
            docs.append({"doc_id": f"olympics:event:{season}:{event}:{k // 40}", "source": "olympics", "kind": "sports_history",
                         "title": f"Olympic {event} - gold medallists",
                         "text": f"Olympic Games ({season}) {sport}, event '{event}', gold medallists by year: " + "; ".join(lines[k:k + 40]) + ".",
                         "url": SRC, "citation": f"Olympic history dataset: {event}", "license": LICENSE})

    # medal table per Games (unique team medals)
    table = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    seen = set()
    for r in rows:
        if r["medal"] in medal_rank:
            key = (r["games"], r["event"], r["medal"], r["noc"])
            if key not in seen:
                seen.add(key)
                table[r["games"]][r["noc"]][medal_rank[r["medal"]]] += 1
    for games, t in table.items():
        top = sorted(t.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2]))[:25]
        city = next((r["city"] for r in rows if r["games"] == games), "")
        docs.append({"doc_id": f"olympics:table:{games}", "source": "olympics", "kind": "sports_history",
                     "title": f"{games} Olympics ({city}) - medal table",
                     "text": f"{games} Olympic Games in {city}, medal table (gold-silver-bronze, by National Olympic Committee): "
                             + "; ".join(f"{noc} {g}-{s}-{b}" for noc, (g, s, b) in top) + ".",
                     "url": SRC, "citation": f"Olympic history dataset: {games} medal table", "license": LICENSE})

    # anthropometrics per sport and per event (one row per athlete per Games, recent era 1980+ for relevance)
    per_sport, per_event = defaultdict(list), defaultdict(list)
    uniq = {}
    for r in rows:
        if int(r["year"]) >= 1980:
            uniq[(r["id"], r["games"], r["event"])] = r
    for r in uniq.values():
        per_sport[(r["season"], r["sport"], r["sex"])].append(r)
        per_event[(r["event"], r["sex"])].append(r)
    for (season, sport, sex), rs in per_sport.items():
        if len(rs) < 30:
            continue
        med = [r for r in rs if r["medal"] in medal_rank]
        sx = "men" if sex == "M" else "women"
        docs.append({"doc_id": f"olympics:anthro:{season}:{sport}:{sex}", "source": "olympics", "kind": "athlete_profile",
                     "title": f"Body profile of Olympic {sport} athletes ({sx})",
                     "text": (f"Anthropometric profile of Olympic {sport} ({season}) {sx}, Games 1980-2016: all {len(rs)} athlete entries: "
                              f"{_profile(rs)}." + (f" Medallists ({len(med)}): {_profile(med)}." if len(med) >= 10 else "")),
                     "url": SRC, "citation": f"Olympic history dataset: {sport} athlete profiles", "license": LICENSE})
    for (event, sex), rs in per_event.items():
        med = [r for r in rs if r["medal"] in medal_rank]
        if len(rs) < 40 or len(med) < 10:
            continue
        docs.append({"doc_id": f"olympics:anthro_event:{event}", "source": "olympics", "kind": "athlete_profile",
                     "title": f"Body profile: {event}",
                     "text": f"{event} (Olympics 1980-2016): all entrants ({len(rs)}): {_profile(rs)}. Medallists ({len(med)}): {_profile(med)}.",
                     "url": SRC, "citation": f"Olympic history dataset: {event} athlete profiles", "license": LICENSE})
    write_jsonl(STAGING_DIR / "olympic_results.jsonl", results)
    n = write_jsonl(out, docs)
    log.info("olympics: %d rows, %d medal results, %d docs", len(rows), len(results), n)
    return {"results": len(results), "docs": n}
