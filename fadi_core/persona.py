"""Persona, domain lockout and prompt assembly (mirrors web/src/persona.js)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import ROOT

PERSONA_PATH = ROOT / "shared" / "persona.json"


@lru_cache(maxsize=1)
def load_persona() -> dict:
    return json.loads(PERSONA_PATH.read_text(encoding="utf-8"))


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
                   checkin: CheckIn | None = None, max_context_chars: int = 6000) -> list[dict]:
    p = load_persona()
    sys = p["system_prompt"]
    if checkin and checkin.render():
        sys += "\n\nATHLETE CHECK-IN (current state, adapt every recommendation to it): " + checkin.render()
    ctx = format_context(hits, max_context_chars)
    if ctx:
        sys += "\n\nCONTEXT (retrieved evidence, cite as [n]):\n" + ctx
    msgs = [{"role": "system", "content": sys}]
    msgs.extend(history or [])
    msgs.append({"role": "user", "content": user_msg})
    return msgs
