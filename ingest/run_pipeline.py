"""Fadi Haddad AI Assistant - knowledge ingestion pipeline (resumable ETL).

Examples:
  python -m ingest.run_pipeline                          # all sources + build DB + embeddings
  python -m ingest.run_pipeline --stages exercises,openstax --no-build
  python -m ingest.run_pipeline --papers-per-topic 400 --fulltext 1000   # bigger literature pull
  python -m ingest.run_pipeline --force wikipedia        # re-fetch one source
Every HTTP response is cached under data/raw and every stage writes data/staging/*.jsonl, so an
interrupted run simply continues when restarted.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from .sources import europepmc, exercises, olympics, openstax, statsbomb, usda, wikipedia

STAGES = ["exercises", "europepmc", "openstax", "wikipedia", "statsbomb", "usda", "olympics"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(STAGES), help="comma-separated subset of " + ",".join(STAGES))
    ap.add_argument("--force", default="", help="comma-separated stages to rebuild from scratch")
    ap.add_argument("--papers-per-topic", type=int, default=150)
    ap.add_argument("--fulltext", type=int, default=300, help="number of OA papers to pull full-text sections for")
    ap.add_argument("--workers", type=int, default=8, help="parallel full-text downloads")
    ap.add_argument("--statsbomb-events", default="43:106,55:282",
                    help="competition:season pairs to aggregate event data for ('' for none)")
    ap.add_argument("--no-build", action="store_true", help="only fetch, do not build the database")
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("pipeline")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    force = {s.strip() for s in args.force.split(",") if s.strip()}
    report, failed = {}, []
    for s in stages:
        t0 = time.time()
        try:
            if s == "exercises":
                report[s] = exercises.run(force=s in force)
            elif s == "europepmc":
                report[s] = europepmc.run(args.papers_per_topic, args.fulltext, force=s in force, workers=args.workers)
            elif s == "openstax":
                report[s] = openstax.run(force=s in force)
            elif s == "wikipedia":
                report[s] = wikipedia.run(force=s in force)
            elif s == "statsbomb":
                ev = [tuple(int(x) for x in p.split(":")) for p in args.statsbomb_events.split(",") if p]
                report[s] = statsbomb.run(ev, force=s in force)
            elif s == "usda":
                report[s] = usda.run(force=s in force)
            elif s == "olympics":
                report[s] = olympics.run(force=s in force)
            else:
                raise SystemExit(f"unknown stage {s}")
        except Exception as e:  # keep going: other sources are independent
            log.exception("stage %s failed: %s", s, e)
            failed.append(s)
        log.info("stage %s done in %.0fs", s, time.time() - t0)
    if not args.no_build:
        from database.build_db import build
        m = build(embed=not args.no_embed)
        report["database"] = m["counts"]
    print(json.dumps(report, indent=1))
    if failed:
        raise SystemExit(f"stages failed: {failed} (rerun to resume)")


if __name__ == "__main__":
    main()
