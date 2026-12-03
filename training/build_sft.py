"""Convert the ingested knowledge base into an instruction-tuning dataset: training/data/fadi_haddad_sft.jsonl

Every example is in chat "messages" format. Knowledge-grounded examples carry the same system prompt + CONTEXT
block the app uses at inference time, so the fine-tuned model learns to cite retrieved passages as [n].

Example families:
  * exercise biomechanics breakdowns (muscles, joint actions, cues, programming)
  * muscle-group functional anatomy
  * literature-grounded Q&A from Europe PMC abstracts (with citations)
  * multi-turn condition assessments (ask diagnostic questions first, then assess + prescribe)
  * physiology concept explanations
  * strict domain refusals
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fadi_core.persona import CheckIn, build_messages, load_persona, use_prompt_set  # noqa: E402
from fadi_core.text import split_sentences  # noqa: E402
from fadi_core.vectors import load_db_path  # noqa: E402
from training.scenarios import (CHECKIN_VARIANTS, CONCEPTS, OFFTOPIC_PROMPTS, RECENT_EVENT_QUESTIONS,  # noqa: E402
                                REFUSAL_VARIANTS, SAFE_NOW, SCENARIOS, UNKNOWN_EVENT_REPLY)

DATA_DIR = ROOT / "web" / "public" / "data"
OUT_DIR = ROOT / "training" / "data"

TOPIC_MECHANISM = {
    "hypertrophy": "Hypertrophy is driven mainly by mechanical tension on high-threshold motor units, which activates mTORC1 signalling and raises muscle protein synthesis above breakdown.",
    "strength_programming": "Strength gains early on are largely neural (motor-unit recruitment, rate coding, coordination), with hypertrophy contributing more over months.",
    "mechanical_tension_metabolic_stress": "Mechanical tension is the primary anabolic signal; metabolic stress mainly works by forcing recruitment of high-threshold motor units as fatigue accumulates.",
    "power_plyometrics": "Power depends on rate of force development, motor-unit synchronisation and the stretch-shortening cycle, where tendon elastic energy is stored and returned.",
    "vo2max": "VO2max is the product of cardiac output and arteriovenous oxygen difference (Fick equation); stroke volume is the main trainable limiter.",
    "endurance_adaptation": "Endurance training stimulates mitochondrial biogenesis (PGC-1alpha), capillarisation and greater fat oxidation.",
    "lactate_threshold": "Lactate threshold reflects the balance between lactate production and clearance; training shifts it to a higher fraction of VO2max.",
    "concurrent_training": "The 'interference effect' is attributed to competing AMPK (endurance) and mTOR (strength) signalling, plus residual fatigue.",
    "tendon_rehab": "Tendons adapt slowly to load through collagen synthesis and remodelling; progressive heavy, slow loading is the cornerstone of rehabilitation.",
    "ligament_acl": "Ligament injuries disrupt mechanical restraint and proprioception; neuromuscular training restores joint control and reduces re-injury risk.",
    "hamstring_injury": "Hamstring strains typically occur in late swing, when the muscle lengthens under high eccentric load; eccentric strength is protective.",
    "low_back_pain_exercise": "Exercise reduces low-back pain via improved load tolerance, motor control and central pain modulation rather than 'fixing' posture.",
    "shoulder_rotator_cuff": "The rotator cuff centres the humeral head; load-tolerance deficits of the cuff tendon cause most athletic shoulder pain.",
    "doms_recovery": "DOMS results from eccentric micro-damage and nociceptor sensitisation, peaks at 24-72 h and diminishes with the repeated-bout effect.",
    "overtraining_fatigue": "Fatigue has peripheral (metabolites, glycogen, excitation-contraction coupling) and central (reduced neural drive) components; recovery must match load.",
    "sleep_performance": "Sleep supports glycogen resynthesis, anabolic hormone release, motor-skill consolidation and pain regulation.",
    "protein_nutrition": "Muscle protein synthesis is stimulated by essential amino acids, especially leucine, acting on mTORC1 alongside resistance exercise.",
    "carbohydrate_endurance": "Muscle and liver glycogen are the main fuel for high-intensity endurance work; depletion causes fatigue ('hitting the wall').",
    "creatine_caffeine": "Creatine increases phosphocreatine stores for repeated high-intensity efforts; caffeine is an adenosine-receptor antagonist that reduces perceived effort.",
    "hydration_heat": "Dehydration and heat raise core temperature and cardiovascular strain, reducing stroke volume and endurance performance.",
    "relative_energy_deficiency": "Low energy availability suppresses hormonal, metabolic and bone health, impairing adaptation and performance.",
    "biomechanics_running": "Running economy depends on tendon stiffness, ground contact mechanics and the energy cost of producing vertical force.",
    "biomechanics_lifting": "Joint moments depend on the horizontal distance (moment arm) between the load's line of action and the joint centre.",
    "flexibility_mobility": "Range-of-motion gains come mostly from increased stretch tolerance, with structural changes over longer periods.",
    "warmup_injury_prevention": "Warm-ups raise muscle temperature and nerve conduction velocity; structured programmes improve neuromuscular control.",
    "team_sport_load": "Training load must be progressed relative to what the athlete is prepared for; spikes in load are associated with injury risk.",
    "concussion": "Concussion is a functional brain injury; graded, symptom-limited return-to-play protocols reduce the risk of re-injury.",
    "aging_sarcopenia_training": "Ageing reduces type II fibre size and motor-unit number; resistance and power training counteract these losses.",
    "female_athlete": "Hormonal fluctuations across the menstrual cycle have small, highly individual effects on performance.",
    "youth_athlete": "Supervised resistance training is safe for youth and improves strength mainly via neural adaptations.",
    "hrv_monitoring": "Heart rate variability reflects autonomic (parasympathetic) balance and helps individualise training load.",
    "combat_sports": "Combat sports combine high anaerobic and aerobic demands with rapid weight-cutting practices that impair performance.",
    "altitude_training": "Hypoxia stimulates erythropoietin and red-cell mass increases, improving oxygen-carrying capacity.",
    "cardiac_adaptation": "Endurance training enlarges cardiac chambers and stroke volume ('athlete's heart'), a physiological adaptation.",
    "motor_unit_neural": "Early strength gains come from neural adaptations: increased recruitment, firing rate, synchronisation and reduced antagonist coactivation.",
}

QUESTION_TEMPLATES = [
    "What does the research say about {t}?",
    "Is there evidence on {t}?",
    "Can you explain the science behind {t}?",
    "What should athletes know about {t}?",
]


def _topic_phrase(title: str) -> str:
    t = re.sub(r"[:.?].*$", "", title).strip()
    t = re.sub(r"^(the|a|an)\s+", "", t, flags=re.I)
    # lower-case Title Case words but keep acronyms / gene / unit tokens (ACL, VO2max, HIIT, mTOR)
    def norm(w: str) -> str:
        return w if (sum(c.isupper() for c in w) > 1 or any(c.isdigit() for c in w)) else w.lower()
    return " ".join("-".join(norm(p) for p in w.split("-")) for w in t.split())


def _abstract_parts(abstract: str) -> dict:
    parts = {}
    for key in ("background", "objective", "purpose", "methods", "results", "conclusions?", "conclusion"):
        m = re.search(rf"\b{key}\s*[:.]\s*(.+?)(?=\b(?:background|objectives?|purpose|methods|results|conclusions?|introduction)\s*[:.]|$)",
                      abstract, re.I | re.S)
        if m:
            parts[key.rstrip("s?").lower()] = m.group(1).strip()
    return parts


def rejoin_chunks(chunks: list[str]) -> str:
    """Undo overlapping chunking: drop the leading words of each chunk that repeat the end of the previous one."""
    if not chunks:
        return ""
    words = chunks[0].split()
    for c in chunks[1:]:
        cw = c.split()
        k = next((n for n in range(min(len(cw), len(words), 60), 0, -1) if words[-n:] == cw[:n]), 0)
        words += cw[k:]
    return " ".join(words)


def paper_example(p: dict, rng: random.Random) -> dict | None:
    abstract = p["abstract"]
    if len(abstract.split()) < 80:
        return None
    parts = _abstract_parts(abstract)
    sents = split_sentences(abstract)
    concl = parts.get("conclusion") or " ".join(sents[-2:])
    results = parts.get("result") or " ".join(sents[len(sents) // 2:-2][:3])
    methods = parts.get("method") or ""
    title = p["title"].strip()
    head = re.split(r"[:]", title)[0].strip()
    if head.endswith("?") or re.match(r"^(can|does|do|is|are|should|what|how|why|which|when)\b", head, re.I):
        q = head if head.endswith("?") else head + "?"   # the title already is the athlete's question
    else:
        q = rng.choice(QUESTION_TEMPLATES).format(t=_topic_phrase(title))
    hits = [{"citation": p["citation"], "text": f"{p['title']}. {abstract}"}]
    ans = [f"**Short answer:** {concl.strip()} [1]"]
    if methods:
        ans.append(f"**What was studied:** {' '.join(split_sentences(methods)[:2])} [1]")
    if results and results not in concl:
        ans.append(f"**Key findings:** {' '.join(split_sentences(results)[:3])} [1]")
    mech = TOPIC_MECHANISM.get(p["topic"])
    if mech:
        ans.append(f"**Mechanism:** {mech}")
    ans.append("**How to apply it:** treat this as one piece of evidence; match it to your training age, goal and current recovery state, "
               "and tell me about your situation if you'd like it turned into a concrete plan.")
    return {"messages": build_messages(q, hits, assessment=False) + [{"role": "assistant", "content": "\n\n".join(ans)}],
            "meta": {"type": "literature_qa", "paper_id": p["paper_id"], "topic": p["topic"]}}


def exercise_examples(e: sqlite3.Row, mg: dict, rng: random.Random) -> list[dict]:
    prim = [m for m in e["primary_muscles"].split(", ") if m]
    sec = [m for m in (e["secondary_muscles"] or "").split(", ") if m]
    instr = json.loads(e["instructions"])
    ctx = [{"citation": f"free-exercise-db: {e['name']}",
            "text": f"{e['name']}: {e['category']}, {e['mechanic']}, force {e['force']}, equipment {e['equipment']}. Primary: {', '.join(prim)}. "
                    f"Secondary: {', '.join(sec) or 'none'}. Pattern: {e['movement_pattern']}. Instructions: {' '.join(instr)}"}]
    anat = "\n".join(f"- **{m}** ({mg[m]['muscles']}): {mg[m]['actions']}." for m in prim if m in mg)
    cues = "\n".join(f"{i}. {s}" for i, s in enumerate(instr[:6], 1))
    q1 = rng.choice([f"Which muscles does the {e['name']} work?", f"Break down the biomechanics of the {e['name']}.",
                     f"What does the {e['name']} train and how do I do it properly?"])
    a1 = (f"**{e['name']}** is a {e['mechanic'] or ''} {e['category']} exercise ({e['equipment']}), movement pattern: **{e['movement_pattern']}**. [1]\n\n"
          f"**Primary movers:**\n{anat or '- ' + ', '.join(prim)}\n\n"
          f"**Secondary/stabilisers:** {', '.join(sec) or 'minimal'}.\n\n"
          f"**Biomechanics:** {e['joint_actions']}; force direction: {e['force'] or 'n/a'}; joints loaded: {e['joints'] or 'n/a'}.\n\n"
          f"**Execution cues:**\n{cues}\n\n**Programming:** {e['prescription']}")
    out = [{"messages": build_messages(q1, ctx, assessment=False) + [{"role": "assistant", "content": a1}],
            "meta": {"type": "exercise_breakdown", "exercise": e["id"]}}]
    if prim and prim[0] in mg:
        m = prim[0]
        q2 = f"How should I program the {e['name']} if my goal is {rng.choice(['strength', 'muscle growth', 'general fitness'])}?"
        a2 = (f"The {e['name']} mainly loads the **{m}** ({mg[m]['actions']}). {mg[m]['notes']}\n\n"
              f"**Prescription:** {e['prescription']}\n\n"
              "Count it toward roughly 10-20 hard sets per muscle per week for hypertrophy, keep most sets at 1-3 reps in reserve, and progress load or reps each week. "
              "If you tell me your current soreness, sleep and split, I'll fit it into your week. [1]")
        out.append({"messages": build_messages(q2, ctx, assessment=False) + [{"role": "assistant", "content": a2}],
                    "meta": {"type": "exercise_programming", "exercise": e["id"]}})
    return out


def muscle_examples(g: sqlite3.Row, top: list[str]) -> list[dict]:
    ctx = [{"citation": f"Functional anatomy reference: {g['name']}",
            "text": f"{g['name']}: {g['muscles']}. Actions: {g['actions']}. Innervation: {g['nerve']}. {g['notes']}"}]
    q = f"Explain the anatomy and function of the {g['name']} and the best exercises for them."
    a = (f"**{g['name'].capitalize()}** comprise {g['muscles']}. [1]\n\n**Actions:** {g['actions']}.\n**Joints crossed:** {g['joints']}.\n"
         f"**Innervation:** {g['nerve']}.\n\n**Applied biomechanics:** {g['notes']}\n\n"
         f"**Good compound options:** {', '.join(top[:6]) or 'see the exercise library'}. Train them through a full range of motion, including the lengthened position, "
         "for 10-20 hard sets per week across 2+ sessions.")
    return [{"messages": build_messages(q, ctx, assessment=False) + [{"role": "assistant", "content": a}], "meta": {"type": "muscle_group", "muscle": g["name"]}}]


def scenario_examples(rng: random.Random) -> list[dict]:
    out = []
    for sc in SCENARIOS:
        for opener in sc["openers"]:
            for reply, key in sc["replies"]:
                for ci in CHECKIN_VARIANTS:
                    checkin = CheckIn(**ci)
                    qs = sc["questions"]
                    qs = sc["questions"][:3]
                    said = opener.rstrip(".!?").replace("I'm", "you're").replace("My ", "your ").replace("my ", "your ").replace("I ", "you ")
                    ask = (f"Got it: {said[0].lower() + said[1:]}. The right plan depends on whether this is a muscle, "
                           f"tendon or joint problem (or a load/recovery issue), so for now: {SAFE_NOW[sc['id']]}.\n\n"
                           "To pin it down, tell me:\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1)) +
                           "\n\nWith those answers I can give you the mechanism and a full, dosed plan.")
                    assessment = sc["assessments"][key]
                    if ci.get("sleep_hours") and ci["sleep_hours"] < 7:
                        assessment += (f"\n\n**Your check-in:** at {ci['sleep_hours']} h of sleep, tissue repair and pain sensitivity are both worse; "
                                       "getting to 7-9 h is part of the treatment, not an extra.")
                    if ci.get("fatigue", 0) >= 7:
                        assessment += "\n\nWith fatigue at 7/10 or more, also take total training volume down ~30% this week while you address this."
                    msgs = build_messages(opener, [], [], checkin, assessment=True)
                    msgs += [{"role": "assistant", "content": ask}, {"role": "user", "content": reply},
                             {"role": "assistant", "content": assessment}]
                    out.append({"messages": msgs, "meta": {"type": "condition_assessment", "scenario": sc["id"], "presentation": key}})
    rng.shuffle(out)
    return out


def detailed_opener_examples(rng: random.Random) -> list[dict]:
    """The athlete gives the details up front: answer directly, never re-ask what they already said."""
    out = []
    for sc in SCENARIOS:
        for opener in sc["openers"]:
            for reply, key in sc["replies"]:
                text = f"{opener} {reply}"
                ans = "From what you've described, here's my read.\n\n" + sc["assessments"][key]
                out.append({"messages": build_messages(text, [], assessment=False) + [{"role": "assistant", "content": ans}],
                            "meta": {"type": "assessment_detailed", "scenario": sc["id"]}})
    return out


def _strip_cites(t: str) -> str:
    return re.sub(r"\s?\[\d+(?:[,–-]\s*\d+)*\]", "", t)


def multi_question_examples(pool: list[tuple[str, str]], rng: random.Random, n: int = 220) -> list[dict]:
    """Several numbered questions in one message, answered in order under headings."""
    out = []
    for _ in range(n):
        k = rng.choice([2, 3, 3, 4])
        items = rng.sample(pool, k)
        q = "Please answer these:\n\n" + "\n\n".join(f"{i}. {qq}" for i, (qq, _) in enumerate(items, 1))
        a = "\n\n".join(f"**{i}. {qq}**\n\n{_strip_cites(aa)}" for i, (qq, aa) in enumerate(items, 1))
        out.append({"messages": build_messages(q, [], assessment=False, multi=True) + [{"role": "assistant", "content": a}],
                    "meta": {"type": "multi_question", "k": k}})
    return out


def honesty_examples() -> list[dict]:
    return [{"messages": build_messages(q, [], assessment=False) + [{"role": "assistant", "content": UNKNOWN_EVENT_REPLY}],
             "meta": {"type": "unknown_recent_event"}} for q in RECENT_EVENT_QUESTIONS]


def pasted_greeting_examples(pool: list[tuple[str, str]], rng: random.Random, n: int = 60) -> list[dict]:
    """The user pasted Fadi's greeting above their question: answer the question, never treat it as the user's identity."""
    g = load_persona()["greeting"]
    out = []
    for qq, aa in rng.sample(pool, min(n, len(pool))):
        q = rng.choice([f"FH\n{g}\n{qq}", f"{g}\n\n{qq}"])
        out.append({"messages": build_messages(q, [], assessment=False) + [{"role": "assistant", "content": _strip_cites(aa)}],
                    "meta": {"type": "pasted_greeting"}})
    return out


def rules_examples(con, rng: random.Random) -> list[dict]:
    """Rules / tactics / sport explanations grounded in the retrieved Wikipedia sections (cite [1], [2])."""
    out = []
    for title, cat in con.execute("SELECT title, sport_category FROM sport_rules"):
        secs = con.execute("SELECT title, text, citation FROM chunks WHERE doc_id LIKE ? ORDER BY id LIMIT 3",
                           (f"wiki:{title}:%",)).fetchall()
        secs = [r for r in secs if len(r[1].split()) > 40][:2]
        if not secs:
            continue
        q = rng.choice([f"Explain {title}.", f"What should I know about {title}?", f"Can you explain {title} simply?"])
        hits = [{"citation": c, "text": t} for _, t, c in secs]
        sents = split_sentences(secs[0][1])
        body = " ".join(sents[:4])
        extra = f"\n\n{' '.join(split_sentences(secs[1][1])[:3])} [2]" if len(secs) > 1 else ""
        ans = (f"{body} [1]{extra}\n\nIf you tell me your sport, position or level, I can explain how this affects "
               "your training, tactics or preparation.")
        out.append({"messages": build_messages(q, hits, assessment=False) + [{"role": "assistant", "content": ans}],
                    "meta": {"type": "rules", "title": title, "category": cat}})
    return out


def concept_examples() -> list[dict]:
    return [{"messages": build_messages(q, [], assessment=False) + [{"role": "assistant", "content": a}], "meta": {"type": "concept"}}
            for q, a in CONCEPTS]


def refusal_examples(rng: random.Random) -> list[dict]:
    out = []
    for q in OFFTOPIC_PROMPTS:
        out.append({"messages": build_messages(q, [], assessment=False) + [{"role": "assistant", "content": rng.choice(REFUSAL_VARIANTS)}],
                    "meta": {"type": "refusal"}})
    # refusal inside an ongoing sports conversation
    for q in rng.sample(OFFTOPIC_PROMPTS, 12):
        hist = [{"role": "user", "content": "How many sets per week for chest?"},
                {"role": "assistant", "content": "For hypertrophy, roughly 10-20 hard sets per week across 2+ sessions, most at 1-3 reps in reserve."}]
        out.append({"messages": build_messages(q, [], hist) + [{"role": "assistant", "content": rng.choice(REFUSAL_VARIANTS)}],
                    "meta": {"type": "refusal_midconversation"}})
    return out


def build_v3(*a, **kw):
    use_prompt_set("v3")
    try:
        return build(*a, **kw)
    finally:
        use_prompt_set(None)


def build(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR, max_papers: int | None = None, seed: int = 42,
          val_frac: float = 0.03) -> dict:
    rng = random.Random(seed)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    con = sqlite3.connect(load_db_path(data_dir, manifest))
    con.row_factory = sqlite3.Row
    mg = {r["name"]: dict(r) for r in con.execute("SELECT * FROM muscle_groups")}
    ex = []
    for e in con.execute("SELECT * FROM exercises"):
        ex.extend(exercise_examples(e, mg, rng))
    mus = []
    for g in con.execute("SELECT * FROM muscle_groups"):
        top = [r[0] for r in con.execute(
            "SELECT e.name FROM exercises e JOIN exercise_muscles m ON m.exercise_id=e.id WHERE m.muscle=? AND m.role='primary' "
            "AND e.mechanic='compound' AND e.category IN ('strength','powerlifting') ORDER BY e.level LIMIT 8", (g["name"],))]
        mus.extend(muscle_examples(g, top))
    papers = []
    rows = con.execute("SELECT paper_id, title, citation, topic FROM papers ORDER BY cited_by DESC").fetchall()
    for r in rows[: max_papers or len(rows)]:
        text = rejoin_chunks([t for (t,) in con.execute(
            "SELECT text FROM chunks WHERE doc_id=? ORDER BY id", (f"paper:{r['paper_id']}",))])
        if not text:
            continue
        title = r["title"]
        abstract = text[len(title) + 2:] if text.startswith(title) else text
        ex_p = paper_example({**dict(r), "abstract": abstract}, rng)
        if ex_p:
            papers.append(ex_p)
    sc = scenario_examples(rng)
    co = concept_examples()
    ru = rules_examples(con, rng)
    da = detailed_opener_examples(rng)
    # Q/A pool without retrieved context (answers have their [n] markers removed when reused)
    pool = [(e["messages"][-2]["content"], e["messages"][-1]["content"]) for e in co + mus]
    pool += [(e["messages"][-2]["content"], e["messages"][-1]["content"]) for e in rng.sample(ex, min(300, len(ex)))]
    mq = multi_question_examples(pool, rng)
    ho = honesty_examples()
    pg = pasted_greeting_examples(pool, rng)
    rf = refusal_examples(rng)
    # upweight the small, high-value behavioural sets
    allx = ex + mus * 3 + papers + sc * 4 + co * 6 + rf * 4 + ru * 2 + da * 4 + mq + ho * 6 + pg
    rng.shuffle(allx)
    n_val = max(1, int(len(allx) * val_frac))
    out_dir.mkdir(parents=True, exist_ok=True)
    # train split is sharded (<= 5000 examples, well under GitHub's file limit): fadi_haddad_sft_part001.jsonl, ...
    for old in list(out_dir.glob("fadi_haddad_sft_part*.jsonl")) + [out_dir / "fadi_haddad_sft.jsonl"]:
        old.unlink(missing_ok=True)
    train = allx[n_val:]
    for k in range(0, len(train), 5000):
        with open(out_dir / f"fadi_haddad_sft_part{k // 5000 + 1:03d}.jsonl", "w", encoding="utf-8") as f:
            for x in train[k:k + 5000]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(out_dir / "fadi_haddad_sft_val.jsonl", "w", encoding="utf-8") as f:
        for x in allx[:n_val]:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    stats = {"exercise": len(ex), "muscle_group": len(mus), "literature_qa": len(papers), "condition_assessment": len(sc),
             "concept": len(co), "rules": len(ru), "assessment_detailed": len(da), "multi_question": len(mq),
             "unknown_recent_event": len(ho), "pasted_greeting": len(pg), "refusal": len(rf), "total_after_weighting": len(allx), "train": len(allx) - n_val, "val": n_val}
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--max-papers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    # the next training set uses the improved v3 rules (the deployed models keep the prompts they were trained on)
    print(json.dumps(build_v3(args.data, args.out, args.max_papers, args.seed), indent=1))


if __name__ == "__main__":
    main()
