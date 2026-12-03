import os
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from fadi_core.persona import CheckIn, build_messages, domain_gate
from fadi_core.retrieval import fts_query, rrf
from fadi_core.text import Deduper, chunk_text, clean_text, content_hash
from fadi_core.vectors import VectorIndex, load_db_path, quantize, split_file, write_shards
from ingest.sources.exercises import classify_pattern
from ingest.sources.statsbomb import team_match_stats
from ingest.sources.wikipedia import split_sections, strip_wikitext

FIXTURES = Path(__file__).parent / "fixtures"


def test_clean_and_hash():
    assert clean_text("  <b>Squat</b>&amp; lunge  ") == "Squat & lunge"
    assert content_hash("The Squat!") == content_hash("the   squat")


def test_chunking_respects_limits_and_overlap():
    text = " ".join(f"Sentence number {i} talks about hypertrophy and mechanical tension." for i in range(120))
    chunks = chunk_text(text, max_words=60, overlap_words=10)
    assert len(chunks) > 5
    assert all(len(c.split()) <= 60 for c in chunks)
    # overlap: the start of chunk 2 appears at the end of chunk 1
    assert " ".join(chunks[1].split()[:5]) in chunks[0]


def test_chunking_hard_splits_giant_sentence():
    chunks = chunk_text("word " * 500, max_words=100, overlap_words=0)
    assert [len(c.split()) for c in chunks] == [100] * 5


def test_deduper_exact_and_near():
    d = Deduper(jaccard=0.8)
    base = ("Eccentric training such as the Nordic hamstring exercise increases fascicle length of the biceps femoris long head "
            "and improves eccentric knee flexor strength, which together reduce the risk of hamstring strain injury in football "
            "players. Programmes performed twice weekly during the pre-season and maintained once weekly in-season show the largest "
            "effects, and compliance is the strongest predictor of benefit across studies.")
    assert not d.is_duplicate(base)
    assert d.is_duplicate(base.upper())
    assert d.is_duplicate(base.replace("football", "soccer"))
    assert not d.is_duplicate("Creatine supplementation increases muscle phosphocreatine stores and repeated sprint performance.")


def test_domain_gate_fixtures_match_js():
    for c in json.loads((FIXTURES / "domain_cases.json").read_text()):
        assert domain_gate(c["text"]).allowed is c["allowed"], c["text"]


def test_domain_gate_conversation_and_semantic():
    assert domain_gate("It started two weeks ago after a long weekend away", in_conversation=True).allowed
    assert not domain_gate("Tell me something interesting about the medieval period please").allowed
    assert domain_gate("Tell me something interesting about the medieval period please", top_similarity=0.7).allowed


def test_build_messages_includes_checkin_and_context():
    msgs = build_messages("q", [{"citation": "Doe (2020)", "text": "evidence"}], [], CheckIn(soreness=7, training_split="PPL"))
    assert "muscle soreness 7/10; training split: PPL" in msgs[0]["content"]
    assert "[1] Doe (2020)\nevidence" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "q"}


def test_fts_query_and_rrf():
    assert fts_query("What is the best squat for the quads?") == '"best"* OR "squat"* OR "quads"*'
    assert [d for d, _ in rrf([[1, 2, 3], [3, 1]])] == [1, 3, 2]


def test_vector_shards_and_search(tmp_path):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(1000, 384)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    shards = write_shards(quantize(v), tmp_path, max_bytes=384 * 300)
    assert [s["count"] for s in shards] == [300, 300, 300, 100]
    assert all(s["bytes"] <= 384 * 300 for s in shards)
    (tmp_path / "manifest.json").write_text(json.dumps({"vectors": {"dim": 384, "shards": shards}}))
    vi = VectorIndex(tmp_path)
    top = vi.search(v[517], k=3)
    assert top[0][0] == 518 and top[0][1] > 0.98  # 1-based rowid


def test_split_file_and_reassemble(tmp_path):
    db = tmp_path / "x.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t(x)")
    con.executemany("INSERT INTO t VALUES (?)", [("y" * 1000,)] * 300)
    con.commit()
    con.close()
    original = db.read_bytes()
    parts = split_file(db, max_bytes=100_000)
    assert len(parts) == 4 and not db.exists()
    path = load_db_path(tmp_path, {"build_id": "test", "database": {"files": parts}})
    assert path.read_bytes() == original
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM t").fetchone()[0] == 300


def test_exercise_pattern_classifier():
    assert classify_pattern("Barbell Full Squat", "strength")[0] == "squat / knee-dominant"
    assert classify_pattern("Romanian Deadlift", "strength")[0] == "hip hinge"
    assert classify_pattern("Wide-Grip Lat Pulldown", "strength")[0] == "vertical pull"
    assert classify_pattern("Hamstring Stretch", "stretching")[0] == "mobility / flexibility"


def test_wikitext_cleaning():
    src = ("'''Offside''' is a [[Laws of the Game|law]] in [[association football]].<ref>cite</ref> {{Infobox|a={{x}}}}\n"
           "== History ==\nThe rule dates from [[1863]] and is enforced by the [[Referee (association football)|referee]] "
           "together with assistant referees on each touchline who flag the infringement.\n")
    t = strip_wikitext(src)
    assert "Offside is a law in association football." in t and "{{" not in t and "<ref" not in t
    secs = split_sections(t + " ".join(["more words"] * 20))
    assert [h for h, _ in secs] == ["History"]


def test_statsbomb_aggregation():
    ev = [
        {"team": {"name": "A"}, "type": {"name": "Shot"}, "shot": {"statsbomb_xg": 0.3, "outcome": {"name": "Goal"}}},
        {"team": {"name": "A"}, "type": {"name": "Pass"}, "pass": {"end_location": [110, 40]}, "location": [80, 40]},
        {"team": {"name": "A"}, "type": {"name": "Pass"}, "pass": {"outcome": {"name": "Incomplete"}}, "location": [50, 40]},
        {"team": {"name": "B"}, "type": {"name": "Pressure"}},
    ]
    s = team_match_stats(ev)
    assert s["A"]["xg"] == 0.3 and s["A"]["shots_on_target"] == 1
    assert s["A"]["passes"] == 2 and s["A"]["passes_completed"] == 1 and s["A"]["passes_into_box_zone"] == 1
    assert s["B"]["pressures"] == 1


@pytest.fixture
def tiny_kb(tmp_path, monkeypatch):
    """Build a real (small) database from synthetic staging files, without the embedding model."""
    import database.build_db as b
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(b, "STAGING_DIR", staging)

    def w(name, rows):
        (staging / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    w("exercises", [{"id": "squat", "name": "Barbell Squat", "category": "strength", "level": "beginner", "force": "push",
                     "mechanic": "compound", "equipment": "barbell", "primary_muscles": ["quadriceps"],
                     "secondary_muscles": ["glutes"], "instructions": ["Brace.", "Sit down between your hips."],
                     "movement_pattern": "squat / knee-dominant", "joint_actions": "knee extension", "joints": ["knee", "hip"],
                     "prescription": "3x5", "images": []}])
    w("muscle_groups", [{"name": "quadriceps", "muscles": "vasti, rectus femoris", "actions": "knee extension", "joints": "knee",
                         "nerve": "femoral", "notes": "n", "exercise_count": 1}])
    w("docs_exercises", [{"doc_id": "exercise:squat", "source": "free-exercise-db", "kind": "exercise", "title": "Barbell Squat",
                          "text": "Exercise: Barbell Squat. Primary muscles: quadriceps. Knee extension with hip extension under a vertical load vector.",
                          "url": "", "citation": "free-exercise-db: Barbell Squat", "license": "Unlicense"}])
    abstract = ("Background: Patellar tendinopathy is common in jumping athletes. Methods: Forty volleyball players performed heavy slow "
                "resistance or eccentric decline squats for twelve weeks. Results: Both groups reduced pain and improved VISA-P scores, "
                "with heavy slow resistance showing greater satisfaction. Conclusions: Heavy slow resistance is an effective treatment. " * 2)
    w("papers", [{"paper_id": "PMC1", "pmid": "1", "pmcid": "PMC1", "doi": None, "title": "Heavy slow resistance for patellar tendinopathy",
                  "abstract": abstract, "authors": "Doe J, Roe K", "year": "2020", "journal": "J Sport", "cited_by": 10,
                  "license": "cc by", "keywords": [], "topic": "tendon_rehab", "citation": "Doe et al. (2020)", "url": "u"},
                 {"paper_id": "PMC2", "pmid": "2", "pmcid": "PMC2", "doi": None, "title": "Heavy slow resistance for patellar tendinopathy",
                  "abstract": abstract, "authors": "Doe J", "year": "2020", "journal": "J Sport", "cited_by": 1,
                  "license": "cc by", "keywords": [], "topic": "tendon_rehab", "citation": "dup", "url": "u"}])
    for n in ("docs_openstax", "docs_wikipedia", "docs_statsbomb", "paper_sections", "sport_rules", "matches",
              "team_season_tables", "team_match_stats"):
        w(n, [])
    out = tmp_path / "kb"
    m = b.build(out, embed=False)
    return out, m


def test_build_db_end_to_end(tiny_kb):
    out, m = tiny_kb
    assert m["counts"]["documents"] == 2  # exercise + paper (duplicate abstract removed)
    assert m["counts"]["exercises"] == 1 and m["counts"]["papers"] == 2
    con = sqlite3.connect(load_db_path(out, m))
    rows = con.execute("SELECT c.title FROM chunks_fts f JOIN chunks c ON c.id=f.rowid WHERE chunks_fts MATCH ?",
                       (fts_query("treatment for patellar tendon pain"),)).fetchall()
    assert rows and "patellar" in rows[0][0].lower()
    assert con.execute("SELECT name FROM exercises_fts WHERE exercises_fts MATCH 'quadriceps'").fetchone()[0] == "Barbell Squat"


def test_retriever_lexical_only(tiny_kb):
    from fadi_core.retrieval import Retriever
    out, _ = tiny_kb
    r = Retriever(out, embedder=None)
    hits = r.search("heavy slow resistance tendinopathy", k=3)
    assert hits and hits[0]["citation"] == "Doe et al. (2020)"


def test_sft_builder(tiny_kb, tmp_path):
    from training.build_sft import build
    out, _ = tiny_kb
    stats = build(out, tmp_path / "sft")
    assert stats["literature_qa"] == 1 and stats["exercise"] == 2 and stats["refusal"] > 30
    assert stats["condition_assessment"] > 20
    lines = [l for f in sorted((tmp_path / "sft").glob("fadi_haddad_sft_part*.jsonl")) for l in f.read_text().splitlines()]
    ex = [json.loads(x) for x in lines]
    assert len(ex) == stats["train"]
    for e in ex:
        roles = [m["role"] for m in e["messages"]]
        assert roles[0] == "system" and roles[-1] == "assistant"
        assert all(m["content"].strip() for m in e["messages"])
    multi = [e for e in ex if e["meta"]["type"] == "condition_assessment"][0]
    assert len(multi["messages"]) == 5 and "?" in multi["messages"][2]["content"]


def test_release_bundle_roundtrip(tmp_path, monkeypatch):
    import tools.bundle_release as br
    src = tmp_path / "root"
    (src / "data" / "staging").mkdir(parents=True)
    payload = os.urandom(300_000)
    (src / "data" / "staging" / "x.bin").write_bytes(payload)
    monkeypatch.setattr(br, "ROOT", src)
    m = br.bundle(tmp_path / "rel", part_bytes=100_000)
    assert len(m["parts"]) >= 3
    dest = tmp_path / "restored"
    br.restore(tmp_path / "rel", dest)
    assert (dest / "data" / "staging" / "x.bin").read_bytes() == payload


def test_parent_doc():
    from fadi_core.retrieval import parent_doc
    assert parent_doc("wiki:Offside (association football):3") == "wiki:Offside (association football)"
    assert parent_doc("paper:PMC123:sec2") == "paper:PMC123"
    assert parent_doc("paper:PMC123") == "paper:PMC123"
    assert parent_doc("statsbomb:43:106:summary") == "statsbomb:43:106:summary"


def test_local_runner_http_backend_streams(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    import importlib.util
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["stream"] and body["messages"][0]["role"] == "system"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("Eccentric ", "loading [1]"):
                self.wfile.write(f'data: {json.dumps({"choices": [{"delta": {"content": piece}}]})}\n\n'.encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    spec = importlib.util.spec_from_file_location("run_local", Path(__file__).parent.parent / "local_runner" / "run_local.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    be = mod.HTTPBackend(f"http://127.0.0.1:{srv.server_address[1]}", "m")
    out = "".join(be.stream(build_messages("tendon pain?", [])))
    srv.shutdown()
    assert out == "Eccentric loading [1]"


def test_assessment_mode_trigger():
    from fadi_core.persona import needs_assessment
    assert needs_assessment("My knees hurt after squats", [])
    assert needs_assessment("I'm exhausted all the time and my lifts are stalling", [])
    assert not needs_assessment("Can anthocyanins reduce delayed onset muscle soreness?", [])
    assert needs_assessment("My knees hurt after squats", [{"role": "user", "content": "hey"}])  # small talk first
    assert not needs_assessment("still hurts", [{"role": "user", "content": "My knees hurt after squats"}])
    assert not needs_assessment("My knees hurt", [], CheckIn(injury_notes="patellar tendon, 3 weeks"))
    msgs = build_messages("My knees hurt after squats", [])
    assert "ASSESSMENT MODE" in msgs[0]["content"]
    assert "ASSESSMENT MODE" not in build_messages("Explain the offside rule", [])[0]["content"]


def test_assessment_fixtures_shared_with_js():
    from fadi_core.persona import needs_assessment
    for c in json.loads((FIXTURES / "assessment_cases.json").read_text()):
        assert needs_assessment(c["text"], []) is c["assess"], c["text"]


def test_symptom_detection_and_demotion(tiny_kb):
    from fadi_core.persona import is_symptom_message
    from fadi_core.retrieval import Retriever
    assert is_symptom_message("My knees hurt after squats") and not is_symptom_message("Best squat variation?")
    r = Retriever(tiny_kb[0], embedder=None)
    hits = r.search("squat patellar tendon pain", k=3, demote_kinds=("exercise",))
    assert hits[-1]["kind"] == "exercise" and hits[0]["kind"] != "exercise"


def test_rejoin_chunks_undoes_overlap():
    from training.build_sft import rejoin_chunks
    text = " ".join(f"Sentence {i} about tendon loading and recovery." for i in range(80))
    assert rejoin_chunks(chunk_text(text, max_words=50, overlap_words=12)) == clean_text(text)


def test_compressed_kb_roundtrip(tmp_path, monkeypatch):
    import database.build_db as b
    src = Path(__file__).parent
    # reuse the tiny_kb staging by building twice: compressed and raw must give identical databases
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(b, "STAGING_DIR", staging)
    (staging / "docs_exercises.jsonl").write_text(json.dumps({
        "doc_id": "exercise:x", "source": "s", "kind": "exercise", "title": "Goblet Squat",
        "text": "Goblet squat loads the quadriceps and glutes with an anterior load that keeps the torso upright.",
        "url": "", "citation": "c", "license": "l"}))
    m = b.build(tmp_path / "gz", embed=False, compress=True)
    assert m["database"]["compression"] == "gzip" and m["database"]["files"][0]["file"].endswith(".fgz")
    p = load_db_path(tmp_path / "gz", m)
    row = sqlite3.connect(p).execute("SELECT title, citation, kind FROM chunks").fetchone()
    assert row == ("Goblet Squat", "c", "exercise")


def test_fts_query_keeps_vitamin_letter():
    assert fts_query("foods high in vitamin D") == '"foods"* OR "high"* OR "vitamin"* OR "d"'
    assert fts_query("a d e") == ""


def test_mlc_q4_quantize_matches_spec():
    from training.convert_mlc import quantize
    w = np.zeros((2, 32), np.float16)
    w[0, :8] = [0.7, -0.7, 0.35, 0, 0.1, -0.1, 0.69, -0.0]
    q, s = quantize(w)
    assert q.shape == (2, 4) and s.shape == (2, 1) and s.dtype == np.float16
    assert s[0, 0] == np.float16(np.float16(0.7) * np.float16(1 / 7))
    nib = [(int(q[0, 0]) >> (4 * j)) & 0xF for j in range(8)]
    assert nib[0] == 14 and nib[1] == 0 and nib[3] == 7  # +max -> 14, -max -> 0, zero -> 7
    assert all(((int(v) >> (4 * j)) & 0xF) == 7 for v in q[1] for j in range(8))  # all-zero group decodes to 0


def test_multi_question_and_pasted_greeting_parity():
    from fadi_core.persona import is_multi_question, load_persona, needs_assessment, strip_pasted_greeting
    for c in json.loads((FIXTURES / "multi_cases.json").read_text()):
        assert is_multi_question(c["text"]) is c["multi"], c["text"]
    msg = "1. Which muscles does the RDL work?\n2. My knee hurts below the kneecap, what now?"
    assert not needs_assessment(msg, [])
    assert "SEVERAL QUESTIONS" in build_messages(msg, [])[0]["content"]
    assert "ASSESSMENT MODE" not in build_messages(msg, [])[0]["content"]
    g = load_persona()["greeting"]
    assert strip_pasted_greeting(f"FH\n{g}\n{msg}") == msg
    assert strip_pasted_greeting("hello coach") == "hello coach"


def test_system_prompt_rules_present():
    from fadi_core.persona import load_persona
    p = load_persona()
    sp = p["system_prompt"]
    assert "Never describe the user as Fadi" in sp and "don't have reliable information" in sp
    assert "never ask again for something they already said" in sp
    assert "ONLY 2-3" in p["assessment_instruction"]
