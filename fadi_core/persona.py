"""Persona, domain lockout and prompt assembly (mirrors web/src/persona.js)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import ROOT

PERSONA_PATH = ROOT / "shared" / "persona.json"


_PROMPT_SET = None  # None = prompts the deployed models were trained on; "v3" = improved rules for the next training


def use_prompt_set(name: str | None) -> None:
    global _PROMPT_SET
    _PROMPT_SET = name
    load_persona.cache_clear()


@lru_cache(maxsize=1)
def load_persona() -> dict:
    p = json.loads(PERSONA_PATH.read_text(encoding="utf-8"))
    if _PROMPT_SET:
        p = {**p, **p["prompt_sets"][_PROMPT_SET]}
    p.setdefault("multi_question_instruction", "")
    return p


def _term_hits(text: str, terms: list[str]) -> int:
    t = " " + " ".join(re.sub(r"[^a-z0-9+\-\s]", " ", text.lower()).split()) + " "
    hits = 0
    for term in terms:
        if f" {term} " in t or (not term.endswith("s") and f" {term}s " in t):
            hits += 1
    return hits


@dataclass
class DomainDecision:
    allowed: bool
    sports_hits: int
    offtopic_hits: int
    reason: str


def domain_gate(text: str, top_similarity: float | None = None, sim_threshold: float = 0.62,
                in_conversation: bool = False) -> DomainDecision:
    """Decide whether a user message is inside the sports/human-performance domain.

    Rules (identical in JS):
      * explicit off-topic vocabulary and no sports vocabulary -> refuse
      * sports vocabulary -> allow
      * follow-up answers inside an ongoing sports conversation (no off-topic vocabulary) -> allow
      * short conversational turns (<= 4 words: "hi", "thanks", "yes it's sharp") -> allow
      * otherwise fall back to semantic similarity with the sports knowledge base
    """
    p = load_persona()
    s = _term_hits(text, p["sports_terms"])
    o = _term_hits(text, p["offtopic_terms"])
    if o and not s:
        return DomainDecision(False, s, o, "off-topic vocabulary")
    if s:
        return DomainDecision(True, s, o, "sports vocabulary")
    if in_conversation and not o:
        return DomainDecision(True, s, o, "follow-up in sports conversation")
    if len(text.split()) <= 4:
        return DomainDecision(True, s, o, "short conversational turn")
    if top_similarity is not None and top_similarity >= sim_threshold:
        return DomainDecision(True, s, o, f"semantic match {top_similarity:.2f}")
    return DomainDecision(False, s, o, "no sports signal")


def is_symptom_message(text: str) -> bool:
    """First-person description of a symptom (pain, soreness, fatigue, injury...)."""
    first_person = re.search(r"\b(i|i'm|im|i've|ive|my|me|mine)\b", text.lower()) is not None
    return first_person and _term_hits(text, load_persona()["symptom_terms"]) > 0


_NUMBERED = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+\S")


def is_multi_question(text: str) -> bool:
    """Several questions in one message: >= 2 numbered/bulleted items containing '?' or question words,
    or a long message (> 60 words) with at least two question marks."""
    items = _NUMBERED.findall(text)
    if len(items) >= 2 and (text.count("?") >= 2 or len(items) >= 3):
        return True
    return len(text.split()) > 60 and text.count("?") >= 2


def strip_pasted_greeting(text: str) -> str:
    """Remove Fadi's own greeting (and the 'FH' avatar label) if the user pasted it above their message."""
    g = load_persona()["greeting"]
    t = re.sub(r"^\s*FH\s*\n", "", text)
    if t.lstrip().startswith(g[:60]):
        t = t.lstrip()[len(g):] if t.lstrip().startswith(g) else t.lstrip().split("\n", 1)[-1]
    return t.strip() or text.strip()


def needs_assessment(text: str, history: list[dict] | None, checkin: "CheckIn | None" = None) -> bool:
    """First message describing a symptom, with no prior conversation and no injury notes in the check-in:
    force the 'ask diagnostic questions first' behaviour regardless of which base model is loaded."""
    # Ask diagnostic questions for the first symptom of the conversation (small talk before it doesn't count).
    if any(m["role"] == "user" and is_symptom_message(m["content"]) for m in (history or [])):
        return False
    if checkin and checkin.injury_notes:
        return False
    if is_multi_question(text):
        return False
    return is_symptom_message(text)


@dataclass
class CheckIn:
    soreness: int | None = None      # 0-10
    fatigue: int | None = None       # 0-10
    sleep_hours: float | None = None
    sleep_quality: int | None = None  # 0-10
    injury_notes: str = ""
    training_split: str = ""
    goal: str = ""
    extra: dict = field(default_factory=dict)

    def render(self) -> str:
        parts = []
        if self.soreness is not None:
            parts.append(f"muscle soreness {self.soreness}/10")
        if self.fatigue is not None:
            parts.append(f"fatigue {self.fatigue}/10")
        if self.sleep_hours is not None:
            parts.append(f"sleep {self.sleep_hours} h/night")
        if self.sleep_quality is not None:
            parts.append(f"sleep quality {self.sleep_quality}/10")
        if self.training_split:
            parts.append(f"training split: {self.training_split}")
        if self.goal:
            parts.append(f"goal: {self.goal}")
        if self.injury_notes:
            parts.append(f"injury notes: {self.injury_notes}")
        return "; ".join(parts)


def format_context(hits: list[dict], max_chars: int = 6000) -> str:
    out, used = [], 0
    for i, h in enumerate(hits, 1):
        src = h.get("citation") or h.get("title") or h.get("source")
        block = f"[{i}] {src}\n{h['text'].strip()}\n"
        if used + len(block) > max_chars:
            break
        out.append(block)
        used += len(block)
    return "\n".join(out)


def build_messages(user_msg: str, hits: list[dict], history: list[dict] | None = None,
                   checkin: CheckIn | None = None, max_context_chars: int = 6000,
                   assessment: bool | None = None, multi: bool | None = None) -> list[dict]:
    p = load_persona()
    sys = p["system_prompt"]
    if checkin and checkin.render():
        sys += "\n\nATHLETE CHECK-IN (current state, adapt every recommendation to it): " + checkin.render()
    ctx = format_context(hits, max_context_chars)
    if ctx:
        sys += "\n\nCONTEXT (retrieved evidence, cite as [n]):\n" + ctx
    if multi is None:
        multi = is_multi_question(user_msg)
    if assessment is None:
        assessment = not multi and needs_assessment(user_msg, history, checkin)
    if multi and p["multi_question_instruction"]:
        sys += "\n\n" + p["multi_question_instruction"]
    elif assessment:
        sys += "\n\n" + p["assessment_instruction"]
    msgs = [{"role": "system", "content": sys}]
    msgs.extend(history or [])
    msgs.append({"role": "user", "content": f"{user_msg}\n\n{p['assessment_reminder']}" if assessment else user_msg})
    return msgs
