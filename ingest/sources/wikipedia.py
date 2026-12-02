"""Sports rules, tactics and sports-science reference articles from the Wikimedia (MediaWiki) API.
Licence: CC BY-SA 4.0 (Wikipedia contributors). Rate-limit friendly: 1 request/s, Retry-After honoured,
raw responses cached so reruns are free."""
from __future__ import annotations

import re

from fadi_core.text import clean_text
from ..common import STAGING_DIR, http_get, log, write_jsonl

API = "https://en.wikipedia.org/w/api.php"
LICENSE = "CC BY-SA 4.0 (Wikipedia contributors)"

ARTICLES: dict[str, list[str]] = {
    "football": ["Laws of the Game (association football)", "Offside (association football)",
                 "Fouls and misconduct (association football)", "Penalty kick (association football)",
                 "Video assistant referee", "Formation (association football)", "Pressing (association football)",
                 "Expected goals", "Association football tactics and skills", "FIFA World Cup",
                 "Total Football", "Tiki-taka", "Gegenpressing"],
    "basketball": ["Rules of basketball", "Basketball positions", "Shot clock", "Personal foul (basketball)",
                   "Zone defense", "Pick and roll", "Three-point field goal", "National Basketball Association"],
    "combat_sports": ["Boxing", "Marquess of Queensberry Rules", "Unified Rules of Mixed Martial Arts",
                      "Weight class (boxing)", "Judo", "Brazilian jiu-jitsu", "Amateur wrestling",
                      "Taekwondo", "Muay Thai", "Kickboxing", "Making weight"],
    "track_and_field": ["Track and field", "Sprint (running)", "Marathon", "Middle-distance running",
                        "Hurdling", "High jump", "Long jump", "Pole vault", "Shot put", "Javelin throw",
                        "Discus throw", "Decathlon", "Heptathlon", "World Athletics", "Wind assistance"],
    "strength_sports": ["Powerlifting", "Olympic weightlifting", "Snatch (weightlifting)", "Clean and jerk",
                        "Strongman (strength athlete)", "Wilks coefficient", "Bodybuilding", "Equipped powerlifting"],
    "other_sports": ["Rugby union", "Laws of rugby union", "Tennis scoring system", "Volleyball", "Cricket",
                     "Ice hockey rules", "Triathlon", "Road bicycle racing", "Swimming (sport)", "CrossFit"],
    "sports_science": ["Sports science", "Exercise physiology", "Biomechanics", "Kinesiology", "Periodization",
                       "Supercompensation", "Overtraining", "Delayed onset muscle soreness", "VO2 max",
                       "Lactate threshold", "Muscle hypertrophy", "Strength training", "Plyometrics",
                       "High-intensity interval training", "Aerobic exercise", "Anaerobic exercise",
                       "Muscle contraction", "Skeletal muscle", "Sliding filament theory", "Henneman's size principle",
                       "Motor unit", "Muscle fatigue", "Excess post-exercise oxygen consumption", "Rating of perceived exertion",
                       "One-repetition maximum", "Tendinopathy", "Anterior cruciate ligament injury",
                       "Hamstring injury", "Ankle sprain", "Rotator cuff tear", "Patellofemoral pain syndrome",
                       "Shin splints", "Stress fracture", "Concussions in sport", "Sports nutrition", "Creatine",
                       "Carbohydrate loading", "Glycogen", "Sports drink", "Doping in sport",
                       "World Anti-Doping Agency", "Altitude training", "Heart rate variability",
                       "Cardiac output", "Athletic heart syndrome", "Stretch shortening cycle", "Rate of force development",
                       "Running economy", "Female athlete triad", "Relative energy deficiency in sport"],
    "sports_history": ["Olympic Games", "Summer Olympic Games", "Ancient Olympic Games", "Paralympic Games",
                       "History of association football", "History of basketball", "Four-minute mile",
                       "Marathon world record progression", "Men's 100 metres world record progression",
                       "UEFA Champions League", "FIFA Women's World Cup"],
    "olympic_and_world_sports": ["Archery", "Badminton", "Table tennis", "Fencing", "Field hockey", "Handball", "Water polo",
                       "Diving (sport)", "Artistic swimming", "Canoe sprint", "Rowing (sport)", "Sailing (sport)", "Equestrianism",
                       "Golf", "Gymnastics", "Artistic gymnastics", "Rhythmic gymnastics", "Trampolining", "Modern pentathlon",
                       "Shooting sports", "Skateboarding", "Sport climbing", "Surfing", "Breaking (dance)", "Softball", "Baseball",
                       "Rules of baseball", "American football", "Rules of American football", "Australian rules football",
                       "Gaelic football", "Hurling", "Lacrosse", "Netball", "Squash (sport)", "Padel (sport)", "Pickleball",
                       "Beach volleyball", "Track cycling", "Mountain biking", "BMX", "Alpine skiing", "Cross-country skiing",
                       "Ski jumping", "Biathlon", "Snowboarding", "Figure skating", "Speed skating", "Bobsleigh", "Curling",
                       "Ice hockey", "Rugby league", "Rugby sevens", "Sumo", "Sambo (martial art)", "Karate", "Kung fu",
                       "Capoeira", "Krav Maga", "Fencing", "Triathlon", "Ironman Triathlon", "Ultramarathon", "Trail running",
                       "Racewalking", "Steeplechase (athletics)", "Relay race", "Triple jump", "Hammer throw", "Orienteering",
                       "Darts", "Snooker", "Formula One", "Motorsport", "Esports", "Chess boxing", "Calisthenics", "Parkour",
                       "Yoga as exercise", "Pilates", "Kettlebell lifting", "Arm wrestling", "Highland games", "Paralympic sports"],
    "anatomy": ["Human musculoskeletal system", "List of skeletal muscles of the human body", "Quadriceps", "Hamstrings",
                "Gluteus maximus", "Gluteus medius", "Iliopsoas", "Adductor magnus", "Gastrocnemius muscle", "Soleus muscle",
                "Tibialis anterior muscle", "Achilles tendon", "Patellar tendon", "Anterior cruciate ligament",
                "Posterior cruciate ligament", "Medial collateral ligament", "Meniscus (anatomy)", "Knee", "Hip", "Ankle",
                "Shoulder", "Rotator cuff", "Glenohumeral joint", "Scapula", "Deltoid muscle", "Pectoralis major",
                "Latissimus dorsi", "Trapezius", "Rhomboid muscles", "Serratus anterior", "Biceps", "Triceps", "Brachialis",
                "Forearm", "Elbow", "Wrist", "Erector spinae muscles", "Multifidus muscle", "Rectus abdominis",
                "Transverse abdominal muscle", "Abdominal external oblique muscle", "Diaphragm (anatomy)", "Vertebral column",
                "Lumbar vertebrae", "Pelvis", "Plantar fascia", "Iliotibial tract", "Fascia", "Tendon", "Ligament",
                "Cartilage", "Synovial joint", "Bone", "Neuromuscular junction", "Muscle spindle", "Golgi tendon organ",
                "Proprioception", "Type I and type II muscle fibers", "Sarcomere", "Myosin", "Actin"],
    "physiology": ["Energy system", "Adenosine triphosphate", "Phosphocreatine", "Glycolysis", "Cellular respiration",
                   "Citric acid cycle", "Oxidative phosphorylation", "Beta oxidation", "Lactic acid", "Mitochondrial biogenesis",
                   "Respiratory quotient", "Basal metabolic rate", "Thermic effect of food", "Energy homeostasis",
                   "Cardiac cycle", "Stroke volume", "Heart rate", "Blood pressure", "Hemoglobin", "Red blood cell",
                   "Erythropoietin", "Ventilatory threshold", "Oxygen debt", "Fick principle", "Thermoregulation",
                   "Dehydration", "Hyponatremia", "Heat stroke", "Rhabdomyolysis", "Cortisol", "Testosterone",
                   "Growth hormone", "Insulin", "Insulin-like growth factor 1", "MTOR", "AMP-activated protein kinase",
                   "Muscle protein synthesis", "Satellite cell", "Myostatin", "Inflammation", "Collagen",
                   "Bone remodeling", "Wolff's law", "Sleep", "Circadian rhythm", "Motor learning", "Reaction time",
                   "Neuroplasticity", "Endorphins", "Runner's high", "Second wind"],
    "training_methods": ["Progressive overload", "Hypertrophy-specific training", "Bodyweight exercise", "Circuit training",
                         "Interval training", "Fartlek", "Tabata method", "Cross-training", "Functional training",
                         "Isometric exercise", "Eccentric training", "Blood flow restriction training", "Velocity based training",
                         "Powerlifting", "Squat (exercise)", "Deadlift", "Bench press", "Overhead press", "Pull-up (exercise)",
                         "Push-up", "Lunge (exercise)", "Hip thrust", "Romanian deadlift", "Nordic hamstring curl",
                         "Kettlebell", "Medicine ball", "Resistance band", "Foam roller", "Stretching",
                         "Proprioceptive neuromuscular facilitation", "Warming up", "Cool-down", "Tapering (exercise)",
                         "Detraining", "Physical fitness", "Endurance training", "Agility", "Speed training", "Sports periodization"],
    "nutrition_medicine": ["Protein (nutrient)", "Leucine", "Branched-chain amino acid", "Whey protein", "Casein",
                           "Carbohydrate", "Dietary fiber", "Fat", "Omega-3 fatty acid", "Caffeine", "Beta-Alanine",
                           "Sodium bicarbonate", "Nitrate", "Electrolyte", "Vitamin D", "Iron deficiency", "Calcium",
                           "Magnesium", "Ketogenic diet", "Intermittent fasting", "Dieting", "Body composition",
                           "Body fat percentage", "Body mass index", "Sports medicine", "Physical therapy", "Athletic training",
                           "RICE (medicine)", "Tendinitis", "Tennis elbow", "Golfer's elbow", "Plantar fasciitis",
                           "Iliotibial band syndrome", "Osgood–Schlatter disease", "Jumper's knee", "Sciatica",
                           "Low back pain", "Herniated disc", "Muscle strain", "Sprain", "Bone fracture", "Dislocation",
                           "Shoulder impingement syndrome", "Labral tear", "Sports hernia", "Compartment syndrome",
                           "Exercise-induced bronchoconstriction", "Sudden cardiac death of athletes", "Exercise physiology"],

}

DROP_SECTIONS = re.compile(r"^=+\s*(See also|References|External links|Further reading|Notes|Bibliography|Sources|Citations)\s*=+\s*$", re.I | re.M)


def strip_wikitext(src: str) -> str:
    """Convert MediaWiki markup to plain text, keeping == headings == so sections can be split."""
    t = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    t = re.sub(r"<ref[^>]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    # nested templates {{...}} and tables {|...|}: remove innermost repeatedly
    for _ in range(12):
        t2 = re.sub(r"\{\{[^{}]*\}\}", "", t)
        t2 = re.sub(r"\{\|[^{}]*?\|\}", "", t2, flags=re.S)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\[\[(?:File|Image|Category):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)          # [[target|label]] -> label
    t = re.sub(r"\[https?://\S+\s([^\]]*)\]", r"\1", t)                # [url label] -> label
    t = re.sub(r"\[https?://\S+\]", "", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"^[*#:;]+\s*", "", t, flags=re.M)
    t = re.sub(r"^__\w+__$", "", t, flags=re.M)
    return t


def fetch_article(title: str, _depth: int = 0) -> dict | None:
    """Fetch raw wikitext via index.php?action=raw (not subject to the API's anonymous rate limit)."""
    src = http_get("https://en.wikipedia.org/w/index.php", params={"title": title, "action": "raw"},
                   as_json=False, min_interval=0.3, retries=6)
    if not src:
        return None
    m = re.match(r"\s*#REDIRECT\s*\[\[([^\]|#]+)", src, re.I)
    if m and _depth < 3:
        return fetch_article(m.group(1).strip(), _depth + 1)
    text = strip_wikitext(src)
    m = DROP_SECTIONS.search(text)
    if m:
        text = text[:m.start()]
    return {"title": title, "text": text, "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"}


def split_sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"^(=+)\s*(.+?)\s*=+\s*$", text, flags=re.M)
    out = [("Overview", parts[0])]
    for i in range(1, len(parts) - 2, 3):
        out.append((parts[i + 1], parts[i + 2]))
    return [(h, clean_text(b)) for h, b in out if len(clean_text(b).split()) >= 30]


def run(force: bool = False) -> dict:
    out = STAGING_DIR / "docs_wikipedia.jsonl"
    rules_out = STAGING_DIR / "sport_rules.jsonl"
    if out.exists() and not force:
        log.info("wikipedia: staging exists, skipping")
        return {"skipped": True}
    docs, rules, failed = [], [], []
    for category, titles in ARTICLES.items():
        for t in titles:
            try:
                art = fetch_article(t)
            except RuntimeError as e:
                log.warning("wikipedia: %s failed: %s", t, e)
                failed.append(t)
                continue
            if not art:
                log.warning("wikipedia: %s missing", t)
                continue
            secs = split_sections(art["text"])
            for k, (h, body) in enumerate(secs):
                docs.append({"doc_id": f"wiki:{art['title']}:{k}", "source": "wikipedia", "kind": category,
                             "title": f"{art['title']} - {h}" if h != "Overview" else art["title"],
                             "text": body, "url": art["url"], "citation": f"Wikipedia: {art['title']} ({h})",
                             "license": LICENSE})
            if category not in ("sports_science", "anatomy", "physiology", "training_methods", "nutrition_medicine"):
                rules.append({"sport_category": category, "title": art["title"], "url": art["url"],
                              "summary": " ".join(secs[0][1].split()[:120]) if secs else "", "sections": len(secs)})
    write_jsonl(rules_out, rules)
    n = write_jsonl(out, docs)
    log.info("wikipedia: %d articles, %d section docs, %d failed", len(rules), n, len(failed))
    if failed:
        # Don't mark the stage complete: the next run retries; already-fetched articles come from the cache.
        out.replace(out.with_name("docs_wikipedia.partial.jsonl"))
        log.warning("wikipedia: stage left incomplete (%d failures); rerun to retry", len(failed))
    return {"docs": n, "failed": failed}
