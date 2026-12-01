"""Football match data & advanced stats from StatsBomb Open Data (github.com/statsbomb/open-data).
Use requires attribution to StatsBomb (Hudl) per their open-data user agreement.

Produces structured rows (matches, team season tables, team match stats from event data) and
natural-language summaries for RAG."""
from __future__ import annotations

from collections import defaultdict

from ..common import STAGING_DIR, http_get, log, write_jsonl

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
LICENSE = "StatsBomb Open Data user agreement (attribution: StatsBomb / Hudl)"
URL = "https://github.com/statsbomb/open-data"
# competitions (competition_id, season_id) whose full event data is aggregated into team match stats
DEFAULT_EVENT_COMPETITIONS = [(43, 106), (55, 282)]  # FIFA World Cup 2022, UEFA Euro 2024


def team_match_stats(events: list[dict]) -> dict[str, dict]:
    s: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for e in events:
        team = (e.get("team") or {}).get("name")
        if not team:
            continue
        t = e["type"]["name"]
        st = s[team]
        if t == "Shot":
            st["shots"] += 1
            st["xg"] += e["shot"].get("statsbomb_xg", 0.0)
            outcome = e["shot"]["outcome"]["name"]
            if outcome in ("Goal", "Saved", "Saved To Post"):
                st["shots_on_target"] += 1
        elif t == "Pass":
            st["passes"] += 1
            if "outcome" not in e["pass"]:
                st["passes_completed"] += 1
            if e["pass"].get("end_location", [0])[0] >= 102 and e.get("location", [0])[0] < 102:
                st["passes_into_box_zone"] += 1
        elif t == "Pressure":
            st["pressures"] += 1
        elif t in ("Duel",):
            st["duels"] += 1
        elif t == "Foul Committed":
            st["fouls"] += 1
        elif t == "Dribble":
            st["dribbles"] += 1
            if e.get("dribble", {}).get("outcome", {}).get("name") == "Complete":
                st["dribbles_completed"] += 1
    return {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in s.items()}


def run(event_competitions: list[tuple[int, int]] | None = None, force: bool = False) -> dict:
    out = STAGING_DIR / "docs_statsbomb.jsonl"
    if out.exists() and not force:
        log.info("statsbomb: staging exists, skipping")
        return {"skipped": True}
    event_competitions = DEFAULT_EVENT_COMPETITIONS if event_competitions is None else event_competitions
    comps = http_get(f"{BASE}/competitions.json")
    matches_rows, table_rows, tms_rows, docs = [], [], [], []
    for c in comps:
        cid, sid = c["competition_id"], c["season_id"]
        label = f"{c['competition_name']} {c['season_name']}"
        ms = http_get(f"{BASE}/matches/{cid}/{sid}.json") or []
        table: dict[str, dict] = defaultdict(lambda: dict(p=0, w=0, d=0, l=0, gf=0, ga=0, pts=0))
        lines = []
        for m in sorted(ms, key=lambda m: m["match_date"]):
            h, a = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
            hs, as_ = m.get("home_score"), m.get("away_score")
            if hs is None or as_ is None:
                continue
            stage = (m.get("competition_stage") or {}).get("name", "")
            matches_rows.append({"match_id": m["match_id"], "competition": c["competition_name"], "season": c["season_name"],
                                 "date": m["match_date"], "stage": stage, "home": h, "away": a,
                                 "home_score": hs, "away_score": as_,
                                 "stadium": (m.get("stadium") or {}).get("name"),
                                 "referee": (m.get("referee") or {}).get("name")})
            for team, gf, ga in ((h, hs, as_), (a, as_, hs)):
                r = table[team]
                r["p"] += 1; r["gf"] += gf; r["ga"] += ga
                if gf > ga: r["w"] += 1; r["pts"] += 3
                elif gf == ga: r["d"] += 1; r["pts"] += 1
                else: r["l"] += 1
            lines.append(f"{m['match_date']} {stage}: {h} {hs}-{as_} {a}")
        if not lines:
            continue
        ranked = sorted(table.items(), key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]), -kv[1]["gf"]))
        for team, r in ranked:
            table_rows.append({"competition": c["competition_name"], "season": c["season_name"], "team": team, **r})
        tbl = "; ".join(f"{t} P{r['p']} W{r['w']} D{r['d']} L{r['l']} GF{r['gf']} GA{r['ga']} Pts{r['pts']}" for t, r in ranked[:20])
        goals = sum(r["gf"] for _, r in ranked)
        docs.append({"doc_id": f"statsbomb:{cid}:{sid}:summary", "source": "statsbomb", "kind": "sports_stats",
                     "title": f"{label} - results summary",
                     "text": (f"{label} (StatsBomb open data, {len(lines)} matches available, {goals} goals, "
                              f"{goals / len(lines):.2f} goals per match). Aggregated record of teams in the available matches "
                              f"(note: open data may cover only one club's matches for some league seasons): {tbl}."),
                     "url": URL, "citation": f"StatsBomb Open Data: {label}", "license": LICENSE})
        for k in range(0, len(lines), 40):
            docs.append({"doc_id": f"statsbomb:{cid}:{sid}:results:{k // 40}", "source": "statsbomb", "kind": "sports_stats",
                         "title": f"{label} - match results", "text": f"{label} match results: " + "; ".join(lines[k:k + 40]) + ".",
                         "url": URL, "citation": f"StatsBomb Open Data: {label} results", "license": LICENSE})
        if (cid, sid) in event_competitions:
            agg: dict[str, dict] = defaultdict(lambda: defaultdict(float))
            for i, m in enumerate(ms, 1):
                ev = http_get(f"{BASE}/events/{m['match_id']}.json")
                if not ev:
                    continue
                st = team_match_stats(ev)
                for team, v in st.items():
                    tms_rows.append({"match_id": m["match_id"], "competition": c["competition_name"],
                                     "season": c["season_name"], "team": team, **v})
                    a = agg[team]
                    a["matches"] += 1
                    for kk, vv in v.items():
                        a[kk] += vv
                if i % 20 == 0:
                    log.info("statsbomb events %s %d/%d", label, i, len(ms))
            rows = []
            for team, a in sorted(agg.items(), key=lambda kv: -kv[1]["xg"] / kv[1]["matches"]):
                n = a["matches"]
                pc = 100 * a["passes_completed"] / a["passes"] if a["passes"] else 0
                rows.append(f"{team}: {n:.0f} matches, xG/match {a['xg'] / n:.2f}, shots/match {a['shots'] / n:.1f}, "
                            f"on target/match {a['shots_on_target'] / n:.1f}, pass completion {pc:.1f}%, "
                            f"pressures/match {a['pressures'] / n:.0f}")
            for k in range(0, len(rows), 12):
                docs.append({"doc_id": f"statsbomb:{cid}:{sid}:advanced:{k // 12}", "source": "statsbomb", "kind": "sports_stats",
                             "title": f"{label} - team advanced stats (xG, shots, pressing)",
                             "text": (f"{label} team advanced statistics computed from StatsBomb event data, ranked by expected goals "
                                      f"(xG) per match: " + "; ".join(rows[k:k + 12]) + "."),
                             "url": URL, "citation": f"StatsBomb Open Data: {label} event data", "license": LICENSE})
    write_jsonl(STAGING_DIR / "matches.jsonl", matches_rows)
    write_jsonl(STAGING_DIR / "team_season_tables.jsonl", table_rows)
    write_jsonl(STAGING_DIR / "team_match_stats.jsonl", tms_rows)
    n = write_jsonl(out, docs)
    log.info("statsbomb: %d competitions, %d matches, %d team-match stat rows, %d docs",
             len(comps), len(matches_rows), len(tms_rows), n)
    return {"matches": len(matches_rows), "docs": n}
