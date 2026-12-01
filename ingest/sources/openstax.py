"""Foundational anatomy & physiology from OpenStax "Anatomy and Physiology 2e" (openstax/osbooks-anatomy-physiology
on GitHub, CNXML source). Licence: CC BY-NC-SA 4.0 (attribution: OpenStax, Rice University) - recorded per document.
Only the chapters relevant to human performance are ingested."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from fadi_core.text import clean_text
from ..common import STAGING_DIR, http_get, log, write_jsonl

REPO = "https://raw.githubusercontent.com/openstax/osbooks-anatomy-physiology/main"
COLLECTION = f"{REPO}/collections/anatomy-and-physiology-2e.collection.xml"
BOOK_URL = "https://openstax.org/details/books/anatomy-and-physiology-2e"
LICENSE = "CC BY-NC-SA 4.0 (OpenStax, Rice University)"
NS = {"col": "http://cnx.rice.edu/collxml", "md": "http://cnx.rice.edu/mdml", "c": "http://cnx.rice.edu/cnxml"}

RELEVANT_CHAPTERS = {
    "The Tissue Level of Organization", "Bone Tissue and the Skeletal System", "Axial Skeleton",
    "The Appendicular Skeleton", "Joints", "Muscle Tissue", "The Muscular System",
    "The Nervous System and Nervous Tissue", "The Somatic Nervous System", "The Autonomic Nervous System",
    "The Endocrine System", "The Cardiovascular System: Blood", "The Cardiovascular System: The Heart",
    "The Cardiovascular System: Blood Vessels and Circulation", "The Respiratory System",
    "Metabolism and Nutrition", "Fluid, Electrolyte, and Acid-Base Balance",
}


def chapter_modules() -> list[tuple[str, str]]:
    xml = http_get(COLLECTION, as_json=False)
    root = ET.fromstring(xml)
    out = []

    def walk(node, chapter=None):
        for child in node:
            tag = child.tag.split("}")[1]
            if tag == "subcollection":
                t = child.find("md:title", NS)
                walk(child.find("col:content", NS), t.text.strip() if t is not None else chapter)
            elif tag == "module" and chapter in RELEVANT_CHAPTERS:
                out.append((chapter, child.get("document")))
    walk(root.find("col:content", NS))
    return out


def _text(el) -> str:
    return clean_text(" ".join(el.itertext()))


def parse_module(xml: str) -> tuple[str, list[tuple[str, str]]]:
    root = ET.fromstring(xml)
    title = _text(root.find("c:title", NS)) if root.find("c:title", NS) is not None else ""
    content = root.find("c:content", NS)
    sections: list[tuple[str, str]] = []
    if content is None:
        return title, sections
    # drop figures, exercises and media; keep paragraphs, lists and notes grouped by section
    for bad in ("figure", "media", "exercise", "table"):
        for parent in content.iter():
            for ch in list(parent):
                if ch.tag == f"{{{NS['c']}}}{bad}":
                    parent.remove(ch)
    cur_title, buf = title, []
    for el in content:
        tag = el.tag.split("}")[1]
        if tag == "section":
            st = el.find("c:title", NS)
            stitle = _text(st) if st is not None else title
            body = " ".join(_text(p) for p in el.iter() if p.tag.split("}")[1] in ("para", "item"))
            if body:
                sections.append((stitle, body))
        elif tag in ("para", "list", "note"):
            buf.append(_text(el))
    if buf:
        sections.insert(0, (cur_title, " ".join(buf)))
    return title, sections


def run(force: bool = False) -> dict:
    out = STAGING_DIR / "docs_openstax.jsonl"
    if out.exists() and not force:
        log.info("openstax: staging exists, skipping")
        return {"skipped": True}
    docs = []
    mods = chapter_modules()
    for chapter, mid in mods:
        xml = http_get(f"{REPO}/modules/{mid}/index.cnxml", as_json=False)
        if not xml:
            continue
        title, sections = parse_module(xml)
        if re.match(r"^\s*introduction\s*$", title, re.I):
            title = f"{chapter}: Introduction"
        for k, (stitle, body) in enumerate(sections):
            if len(body.split()) < 40:
                continue
            docs.append({"doc_id": f"openstax:{mid}:{k}", "source": "openstax-ap2e", "kind": "anatomy",
                         "title": f"{chapter} - {title} - {stitle}" if stitle != title else f"{chapter} - {title}",
                         "text": body, "url": BOOK_URL,
                         "citation": f"OpenStax Anatomy & Physiology 2e, ch. '{chapter}', section '{title}'",
                         "license": LICENSE})
    n = write_jsonl(out, docs)
    log.info("openstax: %d modules, %d section docs", len(mods), n)
    return {"modules": len(mods), "docs": n}
