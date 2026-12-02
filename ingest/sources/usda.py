"""Food composition from USDA FoodData Central - SR Legacy (public domain, U.S. Department of Agriculture).

~7,800 foods with full nutrient profiles. Produces a structured `foods` table and RAG documents per food plus
'best sources' rankings for performance-relevant nutrients (protein, carbohydrate, iron, calcium, ...)."""
from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict

import requests

from ..common import RAW_DIR, STAGING_DIR, USER_AGENT, log, write_jsonl

URL = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip"
LICENSE = "Public domain (USDA FoodData Central, SR Legacy)"
SITE = "https://fdc.nal.usda.gov/"

# nutrient_id -> (key, label, unit)
NUTRIENTS = {
    1008: ("kcal", "energy", "kcal"), 1003: ("protein_g", "protein", "g"), 1004: ("fat_g", "fat", "g"),
    1005: ("carb_g", "carbohydrate", "g"), 1079: ("fiber_g", "fibre", "g"), 2000: ("sugar_g", "sugars", "g"),
    1258: ("satfat_g", "saturated fat", "g"), 1093: ("sodium_mg", "sodium", "mg"), 1092: ("potassium_mg", "potassium", "mg"),
    1087: ("calcium_mg", "calcium", "mg"), 1089: ("iron_mg", "iron", "mg"), 1090: ("magnesium_mg", "magnesium", "mg"),
    1095: ("zinc_mg", "zinc", "mg"), 1114: ("vitd_ug", "vitamin D", "ug"), 1162: ("vitc_mg", "vitamin C", "mg"),
    1178: ("b12_ug", "vitamin B12", "ug"), 1177: ("folate_ug", "folate", "ug"), 1057: ("caffeine_mg", "caffeine", "mg"),
    1051: ("water_g", "water", "g"), 1213: ("leucine_g", "leucine", "g"),
}
RANKED = ["protein_g", "leucine_g", "carb_g", "iron_mg", "calcium_mg", "magnesium_mg", "potassium_mg", "vitd_ug",
          "vitc_mg", "b12_ug", "fiber_g", "sodium_mg", "caffeine_mg", "zinc_mg"]


def _download() -> bytes:
    p = RAW_DIR / "usda" / URL.rsplit("/", 1)[1]
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, headers={"User-Agent": USER_AGENT}, timeout=300)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p.read_bytes()


def run(force: bool = False) -> dict:
    out = STAGING_DIR / "docs_usda.jsonl"
    if out.exists() and not force:
        log.info("usda: staging exists, skipping")
        return {"skipped": True}
    z = zipfile.ZipFile(io.BytesIO(_download()))

    def table(name):
        member = next(n for n in z.namelist() if n.endswith("/" + name) or n == name)
        return csv.DictReader(io.TextIOWrapper(z.open(member), encoding="utf-8"))

    cats = {r["id"]: r["description"] for r in table("food_category.csv")}
    foods = {r["fdc_id"]: {"fdc_id": int(r["fdc_id"]), "name": r["description"], "category": cats.get(r["food_category_id"], "")}
             for r in table("food.csv")}
    for r in table("food_nutrient.csv"):
        nid = int(r["nutrient_id"]) if r["nutrient_id"].isdigit() else None
        f = foods.get(r["fdc_id"])
        if f is not None and nid in NUTRIENTS and r["amount"]:
            f[NUTRIENTS[nid][0]] = round(float(r["amount"]), 3)
    rows = [f for f in foods.values() if "kcal" in f]
    docs = []
    labels = {k: (lab, unit) for k, lab, unit in NUTRIENTS.values()}
    for f in rows:
        vals = "; ".join(f"{labels[k][0]} {f[k]:g} {labels[k][1]}" for k in labels if k in f)
        docs.append({"doc_id": f"usda:{f['fdc_id']}", "source": "usda", "kind": "food",
                     "title": f"Nutrition: {f['name']}",
                     "text": f"Food composition per 100 g of {f['name']} (category: {f['category']}), USDA FoodData Central: {vals}.",
                     "url": f"https://fdc.nal.usda.gov/food-details/{f['fdc_id']}/nutrients",
                     "citation": f"USDA FoodData Central SR Legacy: {f['name']}", "license": LICENSE})
    # best sources per nutrient, overall and per category
    by_cat = defaultdict(list)
    for f in rows:
        by_cat[f["category"]].append(f)
    for k in RANKED:
        lab, unit = labels[k]
        top = sorted((f for f in rows if f.get(k)), key=lambda f: -f[k])[:30]
        if top:
            docs.append({"doc_id": f"usda:top:{k}", "source": "usda", "kind": "food_ranking",
                         "title": f"Foods highest in {lab}",
                         "text": f"Foods richest in {lab} per 100 g (USDA FoodData Central): " +
                                 "; ".join(f"{f['name']} {f[k]:g} {unit}" for f in top) + ".",
                         "url": SITE, "citation": f"USDA FoodData Central: top {lab} sources", "license": LICENSE})
        for cat, fs in by_cat.items():
            top = sorted((f for f in fs if f.get(k)), key=lambda f: -f[k])[:15]
            if len(top) >= 5 and k in ("protein_g", "carb_g", "iron_mg", "calcium_mg"):
                docs.append({"doc_id": f"usda:top:{k}:{cat}", "source": "usda", "kind": "food_ranking",
                             "title": f"{cat}: highest in {lab}",
                             "text": f"{cat} foods richest in {lab} per 100 g (USDA): " +
                                     "; ".join(f"{f['name']} {f[k]:g} {unit} ({f.get('kcal', 0):g} kcal)" for f in top) + ".",
                             "url": SITE, "citation": f"USDA FoodData Central: {cat} {lab}", "license": LICENSE})
    write_jsonl(STAGING_DIR / "foods.jsonl", rows)
    n = write_jsonl(out, docs)
    log.info("usda: %d foods, %d docs", len(rows), n)
    return {"foods": len(rows), "docs": n}
