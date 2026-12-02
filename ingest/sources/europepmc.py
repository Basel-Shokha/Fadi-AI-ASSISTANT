"""Peer-reviewed open-access sports science literature via the Europe PMC REST API.

Resumable: each topic keeps its cursorMark + count in data/state/europepmc.json and records are
appended to staging/papers.jsonl, so an interrupted run continues where it stopped.
Full-text sections (Introduction / Discussion / Conclusions / Practical applications) are pulled from
the PMC Open Access XML for the most relevant papers.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

from fadi_core.text import clean_text
from ..common import STAGING_DIR, http_get, load_state, log, read_jsonl, save_state, write_jsonl

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"

TOPICS: dict[str, str] = {
    "hypertrophy": '("muscle hypertrophy" OR "muscle growth") AND ("resistance training" OR "strength training")',
    "strength_programming": '("resistance training" OR "strength training") AND (volume OR intensity OR frequency OR periodization)',
    "mechanical_tension_metabolic_stress": '("mechanical tension" OR "metabolic stress" OR "training to failure" OR "blood flow restriction")',
    "power_plyometrics": '("plyometric training" OR "rate of force development" OR "power training" OR "velocity-based training")',
    "vo2max": '("VO2max" OR "maximal oxygen uptake" OR "aerobic capacity") AND (training OR athletes)',
    "endurance_adaptation": '("endurance training" OR "high-intensity interval training" OR HIIT) AND (adaptation OR mitochondrial OR performance)',
    "lactate_threshold": '("lactate threshold" OR "critical power" OR "ventilatory threshold") AND exercise',
    "concurrent_training": '"concurrent training" AND (strength OR endurance OR interference)',
    "tendon_rehab": '(tendinopathy OR "tendon loading" OR "achilles tendon" OR "patellar tendon") AND (exercise OR rehabilitation OR eccentric)',
    "ligament_acl": '("anterior cruciate ligament" OR ACL OR "ankle sprain") AND (rehabilitation OR prevention OR "return to sport")',
    "hamstring_injury": '("hamstring injury" OR "hamstring strain" OR "Nordic hamstring")',
    "low_back_pain_exercise": '"low back pain" AND ("exercise therapy" OR "resistance training" OR "motor control")',
    "shoulder_rotator_cuff": '("rotator cuff" OR "shoulder pain" OR "subacromial") AND (exercise OR athletes)',
    "doms_recovery": '("delayed onset muscle soreness" OR "exercise-induced muscle damage" OR "muscle recovery")',
    "overtraining_fatigue": '("overtraining" OR "overreaching" OR "neuromuscular fatigue" OR "central fatigue") AND (athletes OR exercise)',
    "sleep_performance": '(sleep OR "sleep deprivation" OR "sleep extension") AND ("athletic performance" OR athletes OR recovery)',
    "protein_nutrition": '("protein intake" OR "protein supplementation" OR leucine) AND ("muscle protein synthesis" OR "resistance training")',
    "carbohydrate_endurance": '(carbohydrate OR glycogen) AND ("endurance performance" OR "endurance exercise" OR athletes)',
    "creatine_caffeine": '(creatine OR caffeine OR "sodium bicarbonate" OR "beta-alanine" OR nitrate) AND ("exercise performance" OR athletes)',
    "hydration_heat": '(dehydration OR hydration OR "heat acclimation" OR "exertional heat") AND (exercise OR athletes)',
    "relative_energy_deficiency": '("relative energy deficiency in sport" OR "low energy availability" OR "RED-S")',
    "biomechanics_running": '("running biomechanics" OR "running economy" OR "ground reaction force" OR cadence) AND running',
    "biomechanics_lifting": '(biomechanics OR electromyography OR EMG) AND (squat OR deadlift OR "bench press" OR "hip thrust")',
    "flexibility_mobility": '("static stretching" OR "dynamic stretching" OR flexibility OR "range of motion") AND (performance OR training)',
    "warmup_injury_prevention": '("warm-up" OR "injury prevention programme" OR "FIFA 11+") AND athletes',
    "team_sport_load": '("training load" OR "acute:chronic" OR GPS OR "workload") AND (football OR soccer OR rugby OR basketball)',
    "concussion": '("sport-related concussion" OR "concussion" ) AND ("return to play" OR athletes)',
    "aging_sarcopenia_training": '(sarcopenia OR "older adults") AND ("resistance training" OR "power training")',
    "female_athlete": '("female athletes" OR "menstrual cycle") AND (performance OR training)',
    "youth_athlete": '("youth athletes" OR "long-term athletic development" OR adolescents) AND ("resistance training" OR "sport specialization")',
    "hrv_monitoring": '("heart rate variability" OR "athlete monitoring" OR "wellness questionnaire") AND training',
    "combat_sports": '(boxing OR judo OR "mixed martial arts" OR wrestling OR taekwondo) AND (physiology OR performance OR injury)',
    "altitude_training": '("altitude training" OR hypoxia OR "live high train low") AND (athletes OR performance)',
    "cardiac_adaptation": '("athlete\'s heart" OR "cardiac adaptation" OR "stroke volume") AND (exercise OR athletes)',
    "motor_unit_neural": '("motor unit" OR "neural adaptation" OR "neuromuscular adaptation") AND ("strength training" OR "resistance exercise")',
    "swimming": '(swimming OR swimmers) AND (performance OR physiology OR biomechanics OR injury)',
    "cycling": '(cycling OR cyclists) AND (performance OR "power output" OR physiology OR pacing)',
    "marathon_ultra": '(marathon OR "ultra-endurance" OR ultramarathon) AND (physiology OR performance OR nutrition)',
    "sprint_speed": '("sprint performance" OR "maximal sprint" OR acceleration) AND (training OR biomechanics)',
    "jump_performance": '("countermovement jump" OR "vertical jump") AND (training OR performance)',
    "change_of_direction": '("change of direction" OR agility) AND (athletes OR training)',
    "basketball": 'basketball AND (physiology OR injury OR performance OR "training load")',
    "tennis_racket": '(tennis OR badminton OR padel) AND (performance OR injury OR physiology)',
    "rugby_contact": '(rugby OR "american football") AND (injury OR physiology OR performance)',
    "weightlifting_powerlifting": '(weightlifting OR powerlifting OR "olympic lifts") AND (performance OR biomechanics OR injury)',
    "gymnastics_dance": '(gymnastics OR gymnasts OR dancers) AND (injury OR performance OR flexibility)',
    "baseball_throwing": '(baseball OR pitching OR "overhead athletes") AND (injury OR biomechanics OR shoulder OR elbow)',
    "golf_rotation": '(golf OR golfers) AND (biomechanics OR injury OR performance)',
    "rowing_paddling": '(rowing OR rowers OR canoe OR kayak) AND (physiology OR performance)',
    "esports_reaction": '("reaction time" OR "visual training" OR "decision making") AND athletes',
    "groin_hip": '(groin pain OR "femoroacetabular impingement" OR "adductor") AND athletes',
    "knee_meniscus_pfp": '(meniscus OR "patellofemoral pain" OR "knee osteoarthritis") AND exercise',
    "plantar_foot": '("plantar fasciitis" OR "plantar heel pain" OR "stress fracture") AND (runners OR athletes OR exercise)',
    "neck_spine_athlete": '("neck pain" OR spondylolysis OR "disc herniation") AND (athletes OR exercise)',
    "muscle_injury_general": '("muscle injury" OR "muscle strain" OR "calf strain" OR "quadriceps strain") AND athletes',
    "bone_health": '("bone mineral density" OR osteoporosis) AND ("resistance training" OR "impact exercise" OR athletes)',
    "body_composition_fat_loss": '("fat loss" OR "weight loss" OR "body composition") AND (exercise OR "resistance training")',
    "intermittent_fasting_diet": '("intermittent fasting" OR "ketogenic diet" OR "time-restricted eating") AND (exercise OR athletes)',
    "micronutrients_iron_vitd": '(iron OR "vitamin D" OR ferritin) AND athletes',
    "recovery_modalities": '("cold water immersion" OR "compression garments" OR massage OR "foam rolling") AND recovery',
    "stretching_flexibility_ext": '("proprioceptive neuromuscular facilitation" OR "mobility training") AND performance',
    "tapering_peaking": '(tapering OR "peaking" OR "detraining") AND (athletes OR performance)',
    "warmup_pap": '("post-activation potentiation" OR "post-activation performance enhancement")',
    "pregnancy_exercise": '(pregnancy OR postpartum) AND (exercise OR "physical activity")',
    "masters_athletes": '("masters athletes" OR "older athletes") AND (performance OR training)',
    "para_sport": '("para athletes" OR paralympic OR wheelchair) AND (sport OR performance)',
    "mental_performance": '("mental fatigue" OR "sport psychology" OR anxiety OR "mental toughness") AND (athletes OR performance)',
    "cardiovascular_health_exercise": '("blood pressure" OR "cardiorespiratory fitness" OR "cardiovascular disease") AND "exercise training"',
    "diabetes_metabolic_exercise": '("insulin sensitivity" OR "type 2 diabetes" OR "metabolic syndrome") AND "exercise training"',
    "heat_cold_environment": '("cold exposure" OR "heat stress" OR thermoregulation) AND athletes',
    "sports_technology_wearables": '(wearables OR "GPS tracking" OR accelerometer OR "inertial measurement") AND (sport OR athletes)',
    "eccentric_isometric": '("eccentric training" OR "isometric training" OR "flywheel")',
    "blood_flow_restriction": '"blood flow restriction" AND (training OR rehabilitation)',

}

FILTER = ' AND OPEN_ACCESS:y AND HAS_ABSTRACT:y AND LANG:eng AND (PUB_TYPE:"research-article" OR PUB_TYPE:"review" OR PUB_TYPE:"Journal Article" OR PUB_TYPE:"Review")'
KEEP_SECTIONS = ("introduction", "background", "discussion", "conclusion", "practical application", "summary")


def _citation(r: dict) -> str:
    authors = r.get("authorString") or ""
    first = authors.split(",")[0].strip() if authors else "Anon"
    etal = " et al." if "," in authors else ""
    j = (r.get("journalInfo") or {}).get("journal", {}).get("medlineAbbreviation") or \
        (r.get("journalInfo") or {}).get("journal", {}).get("title") or r.get("journalTitle") or ""
    return f"{first}{etal} ({r.get('pubYear', 'n.d.')}). {clean_text(r.get('title'))} {j}".strip()


def search_topic(topic: str, query: str, per_topic: int, state: dict, out_path, seen: set) -> int:
    st = state.setdefault(topic, {"cursor": "*", "count": 0, "done": False})
    if st["done"] or st["count"] >= per_topic:
        return 0
    added = 0
    while st["count"] < per_topic:
        page = min(1000, max(25, per_topic - st["count"]))
        res = http_get(f"{API}/search", params={"query": query + FILTER, "resultType": "core", "format": "json",
                                                "pageSize": page, "cursorMark": st["cursor"]},
                       min_interval=0.2)
        items = (res or {}).get("resultList", {}).get("result", [])
        recs = []
        for r in items:
            pid = r.get("pmcid") or r.get("pmid") or r.get("id")
            if not pid or pid in seen or not r.get("abstractText"):
                continue
            seen.add(pid)
            kw = [k for k in (r.get("keywordList") or {}).get("keyword", [])]
            recs.append({
                "paper_id": pid, "pmid": r.get("pmid"), "pmcid": r.get("pmcid"), "doi": r.get("doi"),
                "title": clean_text(r.get("title")), "abstract": clean_text(r.get("abstractText")),
                "authors": r.get("authorString"), "year": r.get("pubYear"),
                "journal": ((r.get("journalInfo") or {}).get("journal") or {}).get("title"),
                "cited_by": r.get("citedByCount", 0), "license": r.get("license"), "keywords": kw,
                "topic": topic, "citation": _citation(r),
                "url": f"https://europepmc.org/article/{'PMC/' + r['pmcid'] if r.get('pmcid') else 'MED/' + str(r.get('pmid'))}",
            })
        write_jsonl(out_path, recs, append=True)
        added += len(recs)
        st["count"] += len(items)
        nxt = (res or {}).get("nextCursorMark")
        if not items or not nxt or nxt == st["cursor"]:
            st["done"] = True
            break
        st["cursor"] = nxt
        save_state("europepmc", state)
    save_state("europepmc", state)
    return added


def _section_text(sec: ET.Element) -> str:
    paras = []
    for p in sec.iter("p"):
        paras.append(clean_text("".join(p.itertext())))
    return " ".join(x for x in paras if x)


def fetch_fulltext_sections(pmcid: str) -> list[dict]:
    xml = http_get(f"{API}/{pmcid}/fullTextXML", as_json=False, retries=2, timeout=90)
    if not xml:
        return []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    body = root.find(".//body")
    if body is None:
        return []
    out = []
    for sec in body.findall("sec"):
        title_el = sec.find("title")
        title = clean_text("".join(title_el.itertext())) if title_el is not None else ""
        if any(k in title.lower() for k in KEEP_SECTIONS):
            txt = _section_text(sec)
            if len(txt.split()) > 60:
                out.append({"section": title, "text": " ".join(txt.split()[:3000])})
    return out


def run(per_topic: int = 150, fulltext: int = 300, force: bool = False, workers: int = 8) -> dict:
    papers_path = STAGING_DIR / "papers.jsonl"
    ft_path = STAGING_DIR / "paper_sections.jsonl"
    if force:
        for p in (papers_path, ft_path):
            p.unlink(missing_ok=True)
        save_state("europepmc", {})
    state = load_state("europepmc")
    seen = {r["paper_id"] for r in read_jsonl(papers_path)}
    total = 0
    for topic, q in TOPICS.items():
        try:
            n = search_topic(topic, q, per_topic, state, papers_path, seen)
        except RuntimeError as e:
            log.error("europepmc topic %s failed: %s (will resume next run)", topic, e)
            continue
        total += n
        log.info("europepmc %-36s +%4d (total in topic %d)", topic, n, state[topic]["count"])

    # Full-text sections for the most-cited OA papers that have a PMCID.
    done = {r["paper_id"] for r in read_jsonl(ft_path)}
    papers = sorted((p for p in read_jsonl(papers_path) if p.get("pmcid")), key=lambda p: -(p.get("cited_by") or 0))
    todo = [p for p in papers if p["paper_id"] not in done][:max(0, fulltext - len(done))]
    nsec = 0
    # The full-text endpoint is slow (10-25 s per article), so fetch concurrently.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def job(p):
        try:
            return p, fetch_fulltext_sections(p["pmcid"]), None
        except RuntimeError as e:
            return p, [], e

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(job, p) for p in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            p, secs, err = fut.result()
            if err:
                log.warning("fulltext %s failed: %s", p["pmcid"], err)
                continue
            # write a marker even when empty so the paper isn't retried forever
            write_jsonl(ft_path, [{"paper_id": p["paper_id"], "sections": secs}], append=True)
            nsec += len(secs)
            if i % 25 == 0:
                log.info("europepmc fulltext %d/%d", i, len(todo))
    n_papers = sum(1 for _ in read_jsonl(papers_path))
    log.info("europepmc: %d new abstracts (%d total), %d new full-text sections", total, n_papers, nsec)
    return {"new_papers": total, "papers": n_papers, "sections": nsec}
