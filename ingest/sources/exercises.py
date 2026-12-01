"""Exercise & muscle biomechanics database from yuhonas/free-exercise-db (Unlicense / public domain).

Produces:
  staging/exercises.jsonl      structured exercise records (+ derived biomechanics)
  staging/muscle_groups.jsonl  structured muscle-group anatomy reference
  staging/docs_exercises.jsonl knowledge documents for RAG
"""
from __future__ import annotations

import re

from fadi_core.text import clean_text
from ..common import STAGING_DIR, http_get, log, write_jsonl

SOURCE_URL = "https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/dist/exercises.json"
IMAGE_BASE = "https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/exercises/"

# Functional anatomy reference for the 17 muscle groups used by the dataset.
MUSCLE_GROUPS: dict[str, dict] = {
    "quadriceps": dict(muscles="rectus femoris, vastus lateralis, vastus medialis, vastus intermedius",
                       actions="knee extension; hip flexion (rectus femoris only, biarticular)",
                       joints="knee, hip", nerve="femoral nerve (L2-L4)",
                       notes="Vasti are monoarticular and are trained hardest in deep knee flexion (squat, leg press); rectus femoris is lengthened with the hip extended, so leg extensions and sissy squats bias it."),
    "hamstrings": dict(muscles="biceps femoris (long and short head), semitendinosus, semimembranosus",
                       actions="knee flexion; hip extension (all but short head of biceps femoris)",
                       joints="knee, hip", nerve="sciatic nerve (tibial and common fibular divisions, L5-S2)",
                       notes="Biarticular; hip-hinge movements (RDL) load them at long length, leg curls load knee flexion. Most common sprint injury site is the biceps femoris long head during late swing, when it is lengthening under high eccentric force."),
    "glutes": dict(muscles="gluteus maximus, gluteus medius, gluteus minimus",
                   actions="hip extension, external rotation, abduction (medius/minimus), pelvic stabilisation in single-leg stance",
                   joints="hip", nerve="inferior gluteal (maximus), superior gluteal (medius/minimus)",
                   notes="Gluteus maximus has its greatest hip-extension moment arm near full hip flexion; deep squats, lunges and hip thrusts load it heavily."),
    "calves": dict(muscles="gastrocnemius (medial and lateral heads), soleus",
                   actions="ankle plantar flexion; knee flexion (gastrocnemius)",
                   joints="ankle, knee", nerve="tibial nerve (S1-S2)",
                   notes="Gastrocnemius is biarticular and is shortened with the knee bent, so seated calf raises bias the soleus. Both insert via the Achilles tendon, the strongest and thickest tendon in the body."),
    "adductors": dict(muscles="adductor magnus, adductor longus, adductor brevis, gracilis, pectineus",
                      actions="hip adduction; adductor magnus (posterior head) is a powerful hip extensor",
                      joints="hip", nerve="obturator nerve (L2-L4); sciatic for posterior adductor magnus",
                      notes="Groin strains are common in football and ice hockey; eccentric adductor strength (e.g. Copenhagen plank) is protective."),
    "abductors": dict(muscles="gluteus medius, gluteus minimus, tensor fasciae latae",
                      actions="hip abduction and internal rotation; frontal-plane pelvic control",
                      joints="hip", nerve="superior gluteal nerve (L4-S1)",
                      notes="Weak hip abductors are associated with knee valgus and patellofemoral pain in runners."),
    "abdominals": dict(muscles="rectus abdominis, external and internal obliques, transversus abdominis",
                       actions="trunk flexion, lateral flexion, rotation; anti-extension and anti-rotation bracing; raising intra-abdominal pressure",
                       joints="lumbar and thoracic spine", nerve="thoracoabdominal intercostal nerves (T7-T12)",
                       notes="In athletic performance their main role is transferring force between lower and upper body by resisting unwanted trunk motion."),
    "lower back": dict(muscles="erector spinae (iliocostalis, longissimus, spinalis), multifidus, quadratus lumborum",
                       actions="spinal extension, lateral flexion, segmental stabilisation",
                       joints="spine", nerve="dorsal rami of spinal nerves",
                       notes="Work isometrically in squats and deadlifts to keep the spine neutral against large flexion moments."),
    "middle back": dict(muscles="rhomboids, middle trapezius, teres major, posterior rotator cuff contribution",
                        actions="scapular retraction and downward rotation",
                        joints="scapulothoracic, shoulder", nerve="dorsal scapular nerve (rhomboids), accessory nerve (trapezius)",
                        notes="Horizontal rows train scapular retraction; balanced pushing and pulling volume supports shoulder health."),
    "lats": dict(muscles="latissimus dorsi (with teres major)",
                 actions="shoulder extension, adduction, internal rotation; scapular depression",
                 joints="shoulder, scapulothoracic", nerve="thoracodorsal nerve (C6-C8)",
                 notes="Largest upper-body muscle by area; vertical pulls (pull-ups, pulldowns) and shoulder-extension rows load it."),
    "traps": dict(muscles="upper, middle and lower trapezius",
                  actions="scapular elevation (upper), retraction (middle), depression and upward rotation (lower)",
                  joints="scapulothoracic, cervical spine", nerve="spinal accessory nerve (CN XI)",
                  notes="Upper and lower traps form a force couple with serratus anterior for upward rotation during overhead work."),
    "chest": dict(muscles="pectoralis major (clavicular and sternocostal heads), pectoralis minor",
                  actions="shoulder horizontal adduction, flexion (clavicular head), extension from flexed position (sternal head), internal rotation",
                  joints="shoulder", nerve="medial and lateral pectoral nerves (C5-T1)",
                  notes="Incline pressing biases the clavicular head; the deep stretch at the bottom of flyes and presses is where the pectoralis is most often torn."),
    "shoulders": dict(muscles="anterior, lateral and posterior deltoid; rotator cuff (supraspinatus, infraspinatus, teres minor, subscapularis)",
                      actions="shoulder flexion (anterior), abduction (lateral), horizontal abduction/extension (posterior); cuff centres the humeral head",
                      joints="glenohumeral", nerve="axillary nerve (deltoid, teres minor), suprascapular, subscapular nerves",
                      notes="The rotator cuff compresses the humeral head into the glenoid; cuff tendinopathy is common with high overhead volume."),
    "biceps": dict(muscles="biceps brachii (long and short heads), brachialis, brachioradialis",
                   actions="elbow flexion, forearm supination (biceps), weak shoulder flexion",
                   joints="elbow, shoulder, radioulnar", nerve="musculocutaneous nerve (C5-C6)",
                   notes="Long head crosses the shoulder; incline curls train it at long length. Brachialis is a pure elbow flexor, biased by neutral/pronated grips."),
    "triceps": dict(muscles="triceps brachii (long, lateral, medial heads), anconeus",
                    actions="elbow extension; shoulder extension (long head)",
                    joints="elbow, shoulder", nerve="radial nerve (C6-C8)",
                    notes="Long head is biarticular and is lengthened in overhead extensions."),
    "forearms": dict(muscles="wrist flexors and extensors, finger flexors (FDS, FDP), brachioradialis, pronators and supinators",
                     actions="wrist flexion/extension, grip, pronation/supination",
                     joints="wrist, elbow, fingers", nerve="median, ulnar and radial nerves",
                     notes="Grip strength often limits pulling; lateral epicondylalgia (tennis elbow) involves the common extensor tendon."),
    "neck": dict(muscles="sternocleidomastoid, scalenes, splenius capitis, deep cervical flexors, upper trapezius",
                 actions="cervical flexion, extension, rotation and lateral flexion",
                 joints="cervical spine", nerve="accessory nerve and cervical plexus",
                 notes="Neck strength is trained in combat sports and rugby to help resist head acceleration on impact."),
}

PATTERNS = [
    (r"squat|leg press|hack|lunge|split squat|step-?up|pistol", "squat / knee-dominant",
     "knee extension with hip extension; vertical force vector; load on quadriceps, glutes, adductors"),
    (r"deadlift|romanian|rdl|good ?morning|hip hinge|stiff-?leg|kettlebell swing|pull ?through", "hip hinge",
     "hip extension with near-rigid knee; long hamstring and glute moment arms; spinal erectors work isometrically"),
    (r"hip thrust|glute bridge|bridge", "hip extension (horizontal vector)",
     "hip extension against an anteroposterior force vector; peak load at full hip extension"),
    (r"bench|push-?up|chest press|dip|floor press", "horizontal push",
     "shoulder horizontal adduction/flexion with elbow extension"),
    (r"overhead press|military|shoulder press|push press|jerk|arnold|handstand", "vertical push",
     "shoulder flexion/abduction with scapular upward rotation and elbow extension"),
    (r"pull-?up|chin-?up|pulldown|pullover", "vertical pull",
     "shoulder adduction/extension with scapular depression and elbow flexion"),
    (r"row|face pull|reverse fly|rear delt", "horizontal pull",
     "shoulder extension/horizontal abduction with scapular retraction"),
    (r"curl", "elbow flexion (isolation)" , "elbow flexion; load peaks where forearm is perpendicular to gravity/cable line"),
    (r"extension|skull|kickback|pushdown", "extension (isolation)", "single-joint extension against resistance"),
    (r"raise|fly|flye", "shoulder isolation (raise/fly)", "single-joint shoulder motion with a long lever arm"),
    (r"snatch|clean|jerk", "olympic lift", "triple extension (ankle, knee, hip) at high velocity; high power output"),
    (r"jump|bound|hop|plyo|box", "plyometric", "stretch-shortening cycle; rapid eccentric-concentric coupling"),
    (r"plank|hollow|rollout|pallof|dead bug|bird dog", "anti-movement core", "isometric trunk stabilisation against extension/rotation"),
    (r"crunch|sit-?up|leg raise|twist|woodchop", "trunk flexion/rotation", "spinal flexion or rotation against resistance"),
    (r"stretch|mobility|smr|foam|roll", "mobility / flexibility", "range-of-motion work; low mechanical tension"),
    (r"run|sprint|bike|rowing|elliptical|stair|jog|treadmill|cycling", "cardio / energy systems", "cyclical locomotion; trains aerobic and/or anaerobic energy systems"),
]


def classify_pattern(name: str, category: str) -> tuple[str, str]:
    n = name.lower()
    for rx, label, desc in PATTERNS:
        if re.search(rx, n):
            return label, desc
    if category == "stretching":
        return "mobility / flexibility", "range-of-motion work; low mechanical tension"
    if category == "cardio":
        return "cardio / energy systems", "cyclical locomotion; trains aerobic and/or anaerobic energy systems"
    return "general", "multi-planar or uncategorised movement"


def training_prescription(category: str, mechanic: str | None, level: str) -> str:
    if category in ("strength", "powerlifting"):
        if mechanic == "compound":
            return ("Strength: 3-5 sets of 3-6 reps at 80-90% 1RM, 2-4 min rest. Hypertrophy: 3-4 sets of 6-12 reps "
                    "at RIR 1-3, 2-3 min rest. Progress load once all sets reach the top of the rep range.")
        return ("Hypertrophy isolation: 2-4 sets of 8-20 reps at RIR 0-2, 60-120 s rest; controlled 2-3 s eccentric.")
    if category == "olympic weightlifting":
        return "Power/technique: 3-6 sets of 1-3 reps at 70-85% 1RM, full recovery (2-4 min); stop sets before speed drops."
    if category == "plyometrics":
        return "Plyometric: 3-5 sets of 3-8 contacts, maximal intent, 60-180 s rest; 60-120 total foot contacts per session for intermediates."
    if category == "stretching":
        return "Flexibility: 2-4 x 30-60 s holds, most days of the week; static stretching is best placed after training or separately."
    if category == "cardio":
        return "Aerobic base: 20-60 min at RPE 3-4 (zone 2). Intervals: 4-6 x 3-5 min at RPE 8 with equal rest."
    if category == "strongman":
        return "Strongman: 3-6 sets of 20-60 s or 15-30 m efforts, 2-3 min rest; prioritise bracing and grip."
    return "3 sets of 8-12 reps at moderate effort; adjust to goal."


def run(limit: int | None = None, force: bool = False) -> dict:
    out_docs = STAGING_DIR / "docs_exercises.jsonl"
    if out_docs.exists() and not force:
        log.info("exercises: staging exists, skipping (use --force to rebuild)")
        return {"skipped": True}
    data = http_get(SOURCE_URL)
    if limit:
        data = data[:limit]
    ex_records, docs = [], []
    for e in data:
        pattern, pdesc = classify_pattern(e["name"], e.get("category", ""))
        prim, sec = e.get("primaryMuscles", []), e.get("secondaryMuscles", [])
        joints = sorted({j.strip() for m in prim for j in MUSCLE_GROUPS.get(m, {}).get("joints", "").split(",") if j.strip()})
        rec = {
            "id": e["id"], "name": e["name"], "category": e.get("category"), "level": e.get("level"),
            "force": e.get("force"), "mechanic": e.get("mechanic"), "equipment": e.get("equipment"),
            "primary_muscles": prim, "secondary_muscles": sec,
            "instructions": [clean_text(i) for i in e.get("instructions", [])],
            "movement_pattern": pattern, "joint_actions": pdesc, "joints": joints,
            "prescription": training_prescription(e.get("category", ""), e.get("mechanic"), e.get("level", "")),
            "images": [IMAGE_BASE + i for i in e.get("images", [])],
        }
        ex_records.append(rec)
        prim_detail = "; ".join(f"{m} ({MUSCLE_GROUPS[m]['muscles']}: {MUSCLE_GROUPS[m]['actions']})"
                                for m in prim if m in MUSCLE_GROUPS)
        text = (
            f"Exercise: {rec['name']}. Category: {rec['category']}; level: {rec['level']}; equipment: {rec['equipment']}; "
            f"mechanic: {rec['mechanic'] or 'n/a'}; force direction: {rec['force'] or 'n/a'}. "
            f"Movement pattern: {pattern} - {pdesc}. Joints loaded: {', '.join(joints) or 'n/a'}. "
            f"Primary muscles: {', '.join(prim) or 'n/a'}. Secondary muscles: {', '.join(sec) or 'none'}. "
            f"Functional anatomy: {prim_detail or 'n/a'}. "
            f"Execution cues: {' '.join(rec['instructions'])} "
            f"Programming: {rec['prescription']}"
        )
        docs.append({"doc_id": f"exercise:{rec['id']}", "source": "free-exercise-db", "kind": "exercise",
                     "title": rec["name"], "text": text, "url": "https://github.com/yuhonas/free-exercise-db",
                     "citation": f"free-exercise-db: {rec['name']}", "license": "Unlicense (public domain)"})
    groups = []
    for g, d in MUSCLE_GROUPS.items():
        exs = [r["name"] for r in ex_records if g in r["primary_muscles"]]
        groups.append({"name": g, **d, "exercise_count": len(exs)})
        top = [r["name"] for r in ex_records if g in r["primary_muscles"] and r["mechanic"] == "compound"][:12]
        docs.append({"doc_id": f"muscle:{g}", "source": "fadi-anatomy-reference", "kind": "muscle_group",
                     "title": f"Muscle group: {g}",
                     "text": (f"Muscle group: {g}. Muscles: {d['muscles']}. Actions: {d['actions']}. Joints: {d['joints']}. "
                              f"Innervation: {d['nerve']}. Applied notes: {d['notes']} "
                              f"{len(exs)} exercises in the database target it as a primary mover, including compound lifts: "
                              f"{', '.join(top) or 'n/a'}."),
                     "url": "", "citation": f"Functional anatomy reference: {g}", "license": "CC-BY-4.0 (this project)"})
    write_jsonl(STAGING_DIR / "exercises.jsonl", ex_records)
    write_jsonl(STAGING_DIR / "muscle_groups.jsonl", groups)
    n = write_jsonl(out_docs, docs)
    log.info("exercises: %d exercises, %d muscle groups, %d docs", len(ex_records), len(groups), n)
    return {"exercises": len(ex_records), "docs": n}
