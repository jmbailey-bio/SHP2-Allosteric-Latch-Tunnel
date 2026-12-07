#!/usr/bin/env python3
"""8-Quarter Official FDA CDER FAERS (2024Q4-2026Q3) & DailyMed SPL Safety Audit.

Portable, zero-hardcoded-path pharmacovigilance script evaluating real-world
Primary Suspect (PS) toxicity profiles across core approved SHP2 combination
partners: TRAMETINIB (MEK1/2), SOTORASIB (KRAS G12C), ADAGRASIB (KRAS G12C),
and OSIMERTINIB (EGFR TKI).

Pipeline:
  1. Reads official FDA CDER FAERS ASCII ZIP archives (`2024Q4`..`2026Q3`) from
     `.cache/faers_ascii/`, auto-downloading from `https://fis.fda.gov/content/Exports/`
     if any quarter is missing.
  2. Deduplicates DEMO rows globally to unique `caseid` (retaining latest
     `caseversion`, tie-breaking by `fda_dt` then `primaryid`) and subtracts all
     FDA-deleted caseids from `DELETED/DELETE*.txt`.
  3. Restricts strictly to Primary Suspect (`role_cod == 'PS'`) reports and links
     `INDI` via `(primaryid, indi_drug_seq == ps_drug_seq)` to construct both
     `All_Indications` and `NSCLC_Only` active-comparator cohorts.
  4. Evaluates 7 pre-specified MedDRA Preferred Term (PT) clusters (6 mechanistic
     MAPK/KRAS/EGFR/SHP2-overlap clusters + 1 designated negative control:
     Urinary Tract Infection) symmetrically across 4 active-comparator contrasts
     x 2 indication strata (56 total tests) with exact 2x2 ROR, Woolf 95% CI
     (Haldane +0.5 flagged when any cell == 0), two-sided Fisher exact p, and
     Benjamini-Hochberg FDR q-values.
  5. Audits live FDA DailyMed SPL XML (and OpenFDA drug label API with strict
     NOT_FOUND vs error handling) for Boxed Warnings and Warnings & Precautions.

IMPORTANT EPISTEMOLOGICAL BOUNDARY:
  Spontaneous FAERS disproportionality cannot establish causality or estimate
  true clinical incidence (patient exposure denominators are absent).

Outputs:
  - faers_shp2_context_results.csv
  - faers_shp2_label_audit.csv
  - faers_shp2_audit.json

Run via:
  uv run --python 3.12 --with numpy --with scipy --with pandas --with certifi --with requests \
      faers_mapk_rtk_safety.py
"""

from __future__ import annotations

import io
import json
import math
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
FAERS_DIR = CACHE_DIR / "faers_ascii"
LABEL_CACHE = CACHE_DIR / "dailymed"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
LABEL_CACHE.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SHP2-Allosteric-Latch-Tunnel/1.0 (academic-research)"})

QUARTERS = ["2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]

DRUG_SYNONYMS: dict[str, set[str]] = {
    "TRAMETINIB": {"TRAMETINIB", "TRAMETINIB DIMETHYL SULFOXIDE", "MEKINIST"},
    "SOTORASIB": {"SOTORASIB", "LUMAKRAS", "LUMYKRAS"},
    "ADAGRASIB": {"ADAGRASIB", "KRAZATI"},
    "OSIMERTINIB": {"OSIMERTINIB", "OSIMERTINIB MESYLATE", "TAGRISSO"},
}

SHP2_INVESTIGATIONAL_TOKENS = {
    "TNO155", "BATOPROTAFIB", "RMC-4630", "RMC4630", "VOCIPROTAFIB",
    "JAB-3312", "SITNEPROTAFIB", "JAB-3068", "BBP-398", "RLY-1971", "GDC-1971", "MIGOPROTAFIB", "ERAS-601",
}

NSCLC_INDICATION_PATTERNS = [
    "NON-SMALL CELL LUNG",
    "NON SMALL CELL LUNG",
    "NSCLC",
    "LUNG ADENOCARCINOMA",
    "ADENOCARCINOMA OF THE LUNG",
    "LUNG SQUAMOUS CELL CARCINOMA",
    "SQUAMOUS CELL CARCINOMA OF LUNG",
    "LUNG NEOPLASM MALIGNANT",
    "MALIGNANT NEOPLASM OF LUNG",
    "LUNG CANCER",
    "LUNG CARCINOMA",
    "BRONCHOGENIC CARCINOMA",
]

# 7 pre-specified MedDRA Preferred Term clusters (exact uppercase PT strings)
AE_CLUSTERS: dict[str, set[str]] = {
    "Peripheral_Edema_Effusion": {
        "OEDEMA PERIPHERAL", "PERIPHERAL SWELLING", "GENERALISED OEDEMA", "OEDEMA",
        "FACE OEDEMA", "PERIORBITAL OEDEMA", "LOCALISED OEDEMA", "FLUID RETENTION",
        "PLEURAL EFFUSION", "PERICARDIAL EFFUSION", "ASCITES", "ANASARCA",
        "PULMONARY OEDEMA", "LYMPHOEDEMA",
    },
    "Retinal_Ocular_Toxicity": {
        "RETINAL VEIN OCCLUSION", "CHORIORETINOPATHY", "CENTRAL SEROUS CHORIORETINOPATHY",
        "RETINAL DETACHMENT", "SEROUS RETINAL DETACHMENT", "RETINOPATHY", "MACULAR OEDEMA",
        "RETINAL OEDEMA", "RETINAL PIGMENT EPITHELIOPATHY", "SUBRETINAL FLUID",
        "VISUAL IMPAIRMENT", "VISION BLURRED", "UVEITIS", "RETINAL DISORDER", "BLINDNESS",
    },
    "CPK_Elevation_Myopathy": {
        "BLOOD CREATINE PHOSPHOKINASE INCREASED", "BLOOD CREATINE PHOSPHOKINASE ABNORMAL",
        "RHABDOMYOLYSIS", "MYOPATHY", "MYOSITIS", "MYALGIA", "MUSCULAR WEAKNESS",
        "NECROTISING MYOSITIS", "CREA PHOSPHOKINASE INCREASED",
    },
    "Hepatotoxicity_Transaminitis": {
        "HEPATOTOXICITY", "DRUG-INDUCED LIVER INJURY", "HEPATITIS", "AUTOIMMUNE HEPATITIS",
        "HEPATIC FUNCTION ABNORMAL", "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED", "TRANSAMINASES INCREASED",
        "HYPERBILIRUBINAEMIA", "BLOOD BILIRUBIN INCREASED", "LIVER INJURY",
        "HEPATIC FAILURE", "HEPATIC ENZYME INCREASED", "GAMMA-GLUTAMYLTRANSFERASE INCREASED",
        "HEPATOCELLULAR INJURY", "CHOLESTATIC LIVER INJURY", "LIVER FUNCTION TEST INCREASED",
        "LIVER FUNCTION TEST ABNORMAL",
    },
    "QTc_Prolongation_Arrhythmia": {
        "ELECTROCARDIOGRAM QT PROLONGED", "LONG QT SYNDROME", "TORSADE DE POINTES",
        "VENTRICULAR TACHYCARDIA", "VENTRICULAR FIBRILLATION", "VENTRICULAR ARRHYTHMIA",
        "CARDIAC ARREST", "SUDDEN CARDIAC DEATH", "BRADYCARDIA", "SINUS BRADYCARDIA",
    },
    "ILD_Pneumonitis": {
        "INTERSTITIAL LUNG DISEASE", "PNEUMONITIS", "PULMONARY FIBROSIS",
        "ACUTE INTERSTITIAL PNEUMONITIS", "ORGANISING PNEUMONIA", "LUNG INFILTRATION",
        "IDIOPATHIC INTERSTITIAL PNEUMONIA", "EOSINOPHILIC PNEUMONIA", "ALVEOLITIS",
    },
    "Urinary_Tract_Infection_NegCtrl": {
        "URINARY TRACT INFECTION", "CYSTITIS", "PYELONEPHRITIS", "UROSEPSIS",
        "ESCHERICHIA URINARY TRACT INFECTION", "URINARY TRACT INFECTION BACTERIAL",
    },
}

# Supplementary descriptive-only clusters (LVEF & Cytopenia, recorded in JSON audit)
SUPPLEMENTARY_CLUSTERS: dict[str, set[str]] = {
    "Cardiomyopathy_LVEF": {
        "CARDIOMYOPATHY", "EJECTION FRACTION DECREASED", "CARDIAC FAILURE",
        "CARDIAC FAILURE CONGESTIVE", "LEFT VENTRICULAR DYSFUNCTION",
        "VENTRICULAR DYSFUNCTION", "SYSTOLIC DYSFUNCTION", "CARDIOTOXICITY",
    },
    "Thrombocytopenia_Cytopenia": {
        "THROMBOCYTOPENIA", "PLATELET COUNT DECREASED", "NEUTROPENIA",
        "NEUTROPHIL COUNT DECREASED", "ANAEMIA", "PANCYTOPENIA", "LEUKOPENIA",
        "WHITE BLOOD CELL COUNT DECREASED", "FEBRILE NEUTROPENIA",
    },
}

CONTRASTS: list[tuple[str, list[str], list[str]]] = [
    ("TRAMETINIB_vs_OSIMERTINIB", ["TRAMETINIB"], ["OSIMERTINIB"]),
    ("SOTORASIB_vs_OSIMERTINIB", ["SOTORASIB"], ["OSIMERTINIB"]),
    ("ADAGRASIB_vs_SOTORASIB", ["ADAGRASIB"], ["SOTORASIB"]),
    ("TRAMETINIB_vs_KRASG12C_POOL", ["TRAMETINIB"], ["SOTORASIB", "ADAGRASIB"]),
]


def ensure_faers_zip(quarter: str) -> Path:
    zp = FAERS_DIR / f"faers_ascii_{quarter}.zip"
    if zp.exists() and zp.stat().st_size > 1_000_000:
        return zp
    url = f"https://fis.fda.gov/content/Exports/faers_ascii_{quarter}.zip"
    print(f"  Downloading missing FAERS archive: {url}")
    with SESSION.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with zp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    return zp


def find_zip_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    pat = prefix.upper()
    for name in zf.namelist():
        base = Path(name).name.upper()
        if base.startswith(pat) and base.endswith(".TXT"):
            return name
    return None


def iter_dollar_rows(zf: zipfile.ZipFile, member: str):
    with zf.open(member, "r") as raw:
        wrapper = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
        header_line = wrapper.readline()
        if not header_line:
            return
        cols = [c.strip().lower() for c in header_line.rstrip("\r\n").split("$")]
        col_idx = {c: i for i, c in enumerate(cols)}
        yield col_idx
        for line in wrapper:
            parts = line.rstrip("\r\n").split("$")
            if len(parts) < len(cols):
                parts.extend([""] * (len(cols) - len(parts)))
            yield parts


def match_target_drug(prod_ai: str, drugname: str) -> str | None:
    pa = prod_ai.strip().upper()
    dn = drugname.strip().upper()
    # Direct active-ingredient match first (most specific)
    for canon, syns in DRUG_SYNONYMS.items():
        if pa in syns or dn in syns:
            return canon
    # Exact token fallback on prod_ai / drugname (avoid combination misattribution unless sole AI)
    for canon, syns in DRUG_SYNONYMS.items():
        for syn in syns:
            if pa == syn or dn.startswith(syn + " ") or dn.startswith(syn + "/") or dn.endswith(" " + syn):
                return canon
    return None


def is_nsclc_indication(indi_pt: str) -> bool:
    u = indi_pt.strip().upper()
    return any(p in u for p in NSCLC_INDICATION_PATTERNS)


def compute_ror_fisher(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    _, pval = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    zero_flag = min(a, b, c, d) == 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if zero_flag else (float(a), float(b), float(c), float(d))
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(ror) - 1.959963984540054 * se)
    hi = math.exp(math.log(ror) + 1.959963984540054 * se)
    return {
        "ror": round(ror, 3),
        "ci95_low": round(lo, 3),
        "ci95_high": round(hi, 3),
        "fisher_p": float(pval),
        "haldane_applied": int(zero_flag),
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i = int(order[rank_idx])
        rank = rank_idx + 1
        q = min(prev, float(pvals[orig_i]) * m / float(rank))
        qvals[orig_i] = q
        prev = q
    return [float(min(1.0, q)) for q in qvals]


def fetch_openfda_label_safe(generic_name: str) -> dict[str, Any]:
    """Query OpenFDA drug label API with strict NOT_FOUND->0 vs RuntimeError distinction."""
    cp = LABEL_CACHE / f"openfda_label_{generic_name.lower()}.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    url = "https://api.fda.gov/drug/label.json"
    params = {"search": f'openfda.generic_name:"{generic_name}"', "limit": 1}
    for attempt in range(3):
        r = SESSION.get(url, params=params, timeout=30)
        if r.status_code == 404:
            payload = r.json() if r.text.strip().startswith("{") else {}
            code = (payload.get("error") or {}).get("code", "")
            if code == "NOT_FOUND":
                empty = {"status": "NOT_FOUND", "results": []}
                cp.write_text(json.dumps(empty), encoding="utf-8")
                return empty
            raise RuntimeError(f"OpenFDA 404 non-NOT_FOUND error for {generic_name}: {r.text[:200]}")
        if r.status_code in (429, 500, 502, 503, 504):
            if attempt == 2:
                raise RuntimeError(f"OpenFDA HTTP {r.status_code} for {generic_name}")
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"OpenFDA HTTP {r.status_code} for {generic_name}: {r.text[:200]}")
        data = r.json()
        cp.write_text(json.dumps(data), encoding="utf-8")
        time.sleep(0.25)
        return data
    raise RuntimeError(f"OpenFDA label query failed for {generic_name}")


def audit_dailymed_and_fda_labels() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch live FDA DailyMed SPL XML + OpenFDA label warnings for the 4 drugs."""
    print("[3/3] Auditing live FDA DailyMed SPL XML & OpenFDA label warnings...")
    drugs_brand = [
        ("TRAMETINIB", "MEKINIST"),
        ("SOTORASIB", "LUMAKRAS"),
        ("ADAGRASIB", "KRAZATI"),
        ("OSIMERTINIB", "TAGRISSO"),
    ]
    rows: list[dict[str, Any]] = []
    label_details: dict[str, Any] = {}

    for gen, brand in drugs_brand:
        # 1. Fetch DailyMed SPL setid and XML
        dm_list_cp = LABEL_CACHE / f"dailymed_spls_{brand.lower()}.json"
        if dm_list_cp.exists():
            dm_list = json.loads(dm_list_cp.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(
                "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
                params={"drug_name": brand, "pagesize": 10},
                timeout=30,
            )
            r.raise_for_status()
            dm_list = r.json()
            dm_list_cp.write_text(json.dumps(dm_list), encoding="utf-8")
            time.sleep(0.2)

        setid = ""
        pub_date = ""
        spl_title = ""
        for item in dm_list.get("data", []):
            t = (item.get("title") or "").upper()
            if brand in t:
                setid = item.get("setid", "")
                pub_date = item.get("published_date", "")
                spl_title = item.get("title", "")
                break
        if not setid and dm_list.get("data"):
            setid = dm_list["data"][0].get("setid", "")
            pub_date = dm_list["data"][0].get("published_date", "")
            spl_title = dm_list["data"][0].get("title", "")

        xml_text = ""
        boxed_text = ""
        warnings_text = ""
        if setid:
            xml_cp = LABEL_CACHE / f"dailymed_{gen.lower()}_{setid}.xml"
            if xml_cp.exists():
                xml_text = xml_cp.read_text(encoding="utf-8")
            else:
                rx = SESSION.get(
                    f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml",
                    timeout=40,
                )
                rx.raise_for_status()
                xml_text = rx.text
                xml_cp.write_text(xml_text, encoding="utf-8")
                time.sleep(0.2)

            # Parse LOINC sections: 34066-1 (Boxed Warning), 43685-7 (Warnings and Precautions)
            root = ET.fromstring(xml_text)
            subsec_records: list[tuple[str, str]] = []
            for sec in root.iter():
                if sec.tag.endswith("section"):
                    code_el = None
                    for child in sec:
                        if child.tag.endswith("code"):
                            code_el = child
                            break
                    if code_el is not None:
                        lcode = code_el.attrib.get("code", "")
                        sec_txt = re.sub(r"\s+", " ", " ".join(t.strip() for t in sec.itertext() if t.strip())).strip()
                        if lcode == "34066-1":
                            boxed_text += " " + sec_txt
                        elif lcode == "43685-7":
                            warnings_text += " " + sec_txt
                            # Extract structured Section 5.x subsections (title + body)
                            for comp in sec:
                                if comp.tag.endswith("component"):
                                    for sub in comp:
                                        if sub.tag.endswith("section"):
                                            t_el = next((c for c in sub if c.tag.endswith("title")), None)
                                            stitle = re.sub(r"\s+", " ", " ".join(t_el.itertext())).strip() if t_el is not None else ""
                                            sbody = re.sub(r"\s+", " ", " ".join(sub.itertext())).strip()
                                            if stitle or sbody:
                                                subsec_records.append((stitle, sbody))
        else:
            subsec_records = []

        # Cross-verify with OpenFDA drug label API only if DailyMed SPL XML did not yield Warnings & Precautions
        if not warnings_text.strip():
            ofda = fetch_openfda_label_safe(gen)
            ofda_res = ofda.get("results", [])
            if ofda_res:
                rec = ofda_res[0]
                if not boxed_text and rec.get("boxed_warning"):
                    boxed_text = " ".join(rec["boxed_warning"])
                if not warnings_text and rec.get("warnings_and_cautions"):
                    warnings_text = " ".join(rec["warnings_and_cautions"])

        combined = (boxed_text + " " + warnings_text).lower()
        subsec_titles = [t for t, _ in subsec_records if t]
        subsec_titles_low = " | ".join(subsec_titles).lower()

        # Strict Section 5 subheader + word-bounded negative-lookbehind regex audit (zero false positives)
        # 1. Peripheral edema / serous effusion: explicitly exclude macular edema (ocular), pulmonary edema (cardiomyopathy),
        #    and ILD-differential pleural effusion symptom mentions unless a dedicated edema/effusion subsection exists.
        non_confounded_edema_txt = " ".join(
            body.lower()
            for title, body in subsec_records
            if not re.search(r"(ocular|retinal|keratitis|cardiomyopathy|interstitial lung|pneumonitis)", title.lower())
        ) if subsec_records else combined
        warn_edema = int(bool(
            re.search(r"(?<!macular\s)(?<!pulmonary\s)(?<!cerebral\s)(?<!angio)\b(o?edema|effusion|fluid retention)\b", subsec_titles_low)
            or re.search(
                r"(?<!macular\s)(?<!pulmonary\s)(?<!cerebral\s)(?<!angio)\b(peripheral\s+o?edema|generalized\s+o?edema|fluid\s+retention|anasarca|pericardial\s+effusion|pleural\s+effusion)\b",
                non_confounded_edema_txt,
            )
        ))

        # 2. Ocular scope split: Retinal/posterior-segment (RVO/RPED/chorioretinopathy) vs Anterior-corneal (Keratitis)
        warn_retinal = int(bool(re.search(r"(\bretinal\b|\brvo\b|\brped\b|chorioretinopathy|retinal pigment epithelial detachment)", combined)))
        warn_keratitis = int(bool(re.search(r"\bkeratitis\b", combined)))
        if warn_retinal and warn_keratitis:
            ocular_scope = "Retinal_RVO_RPED_and_Keratitis"
        elif warn_retinal:
            ocular_scope = "Retinal_RVO_RPED (5.6 Ocular Toxicities)"
        elif warn_keratitis:
            ocular_scope = "Anterior_Corneal (5.4 Keratitis; non-retinal)"
        else:
            ocular_scope = "None"

        # 3. CPK / skeletal myopathy / myositis / rhabdomyolysis (negative lookbehind excludes 'cardiomyopathy'!)
        warn_cpk = int(bool(re.search(r"(creatine phosphokinase|\bcpk\b|\brhabdomyolysis\b|(?<!cardio)myopathy|\bmyositis\b)", combined)))

        # 4. Hepatotoxicity / transaminitis (word-bounded \balt\b and \bast\b prevent substring hits in 'alternatively'/'gastrointestinal')
        warn_hepato = int(bool(re.search(r"(hepatotoxicity|drug-induced liver injury|\bliver injury\b|\btransaminas\w*|\balt\b|\bast\b)", combined)))

        # 5. QTc prolongation / arrhythmia, ILD/pneumonitis, Cardiomyopathy/LVEF, Cytopenia/aplastic anemia
        warn_qtc = int(bool(re.search(r"(\bqtc\b|\bqt interval\b|\btorsade|\barrhythmia\b)", combined)))
        warn_ild = int(bool(re.search(r"(interstitial lung disease|\bpneumonitis\b|\bild\b)", combined)))
        warn_lvef = int(bool(re.search(r"(cardiomyopathy|left ventricular|\blvef\b|ejection fraction)", combined)))
        warn_cytop = int(bool(re.search(r"(thrombocytopenia|neutropenia|cytopenia|aplastic anemia|pancytopenia)", combined)))

        row = {
            "drug": gen,
            "brand": brand,
            "dailymed_setid": setid,
            "dailymed_spl_published_date": pub_date,
            "has_boxed_warning": int(len(boxed_text.strip()) > 20),
            "warn_edema_effusion": warn_edema,
            "warn_retinal_ocular": warn_retinal,
            "warn_anterior_ocular_keratitis": warn_keratitis,
            "ocular_warning_scope": ocular_scope,
            "warn_cpk_myopathy": warn_cpk,
            "warn_hepatotoxicity": warn_hepato,
            "warn_qtc_arrhythmia": warn_qtc,
            "warn_ild_pneumonitis": warn_ild,
            "warn_cardiomyopathy_lvef": warn_lvef,
            "warn_cytopenia": warn_cytop,
        }
        rows.append(row)
        label_details[gen] = {
            "spl_title": spl_title[:160],
            "setid": setid,
            "spl_published_revision_date": pub_date,
            "date_type_note": "DailyMed SPL publication/revision date (not original FDA approval date)",
            "section5_subheaders": subsec_titles,
            "ocular_warning_scope": ocular_scope,
            "warnings_excerpt": warnings_text.strip()[:500],
        }

    return pd.DataFrame(rows), label_details


def main() -> None:
    print("[1/3] Parsing 8 official FDA CDER FAERS ASCII quarters (2024Q4-2026Q3)...")
    zips = {q: ensure_faers_zip(q) for q in QUARTERS}

    # Pass 1: Global DEMO deduplication across all 8 quarters + DELETED caseid collection
    # best_case[caseid] = (caseversion_int, fda_dt_int, primaryid_int, primaryid_str, quarter)
    best_case: dict[str, tuple[int, int, int, str, str]] = {}
    first_seen_q: dict[str, str] = {}
    deleted_caseids: set[str] = set()
    raw_demo_rows = 0

    for q in QUARTERS:
        with zipfile.ZipFile(zips[q], "r") as zf:
            del_mem = find_zip_member(zf, "DELETE")
            if del_mem:
                with zf.open(del_mem, "r") as raw:
                    for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
                        cid = line.strip()
                        if cid and cid.isdigit():
                            deleted_caseids.add(cid)
            demo_mem = find_zip_member(zf, "DEMO")
            assert demo_mem is not None, f"Missing DEMO in {q}"
            it = iter_dollar_rows(zf, demo_mem)
            cidx = next(it)
            i_pid = cidx["primaryid"]
            i_cid = cidx["caseid"]
            i_ver = cidx["caseversion"]
            i_dt = cidx["fda_dt"]
            for parts in it:
                raw_demo_rows += 1
                pid_s = parts[i_pid].strip()
                cid_s = parts[i_cid].strip()
                if not pid_s or not cid_s:
                    continue
                try:
                    ver_i = int(parts[i_ver].strip() or "0")
                except ValueError:
                    ver_i = 0
                try:
                    dt_i = int(parts[i_dt].strip() or "0")
                except ValueError:
                    dt_i = 0
                try:
                    pid_i = int(pid_s)
                except ValueError:
                    pid_i = 0
                key = (ver_i, dt_i, pid_i)
                if cid_s not in first_seen_q:
                    first_seen_q[cid_s] = q
                prev = best_case.get(cid_s)
                if prev is None or key > prev[:3]:
                    best_case[cid_s] = (ver_i, dt_i, pid_i, pid_s, q)

    n_unique_caseids_pre_del = len(best_case)
    n_deleted_total_list = len(deleted_caseids)
    deleted_in_window = deleted_caseids & set(best_case.keys())
    n_deleted_in_window = len(deleted_in_window)

    # Keep only active, non-deleted latest primaryids + map raw 2024Q4 primaryids to caseid for exact re-versioning audit
    active_pid_to_quarter: dict[str, str] = {}
    active_pid_to_first_q: dict[str, str] = {}
    active_pid_to_caseid: dict[str, str] = {}
    for cid, rec in best_case.items():
        if cid not in deleted_in_window:
            active_pid_to_quarter[rec[3]] = rec[4]
            active_pid_to_first_q[rec[3]] = first_seen_q[cid]
            active_pid_to_caseid[rec[3]] = cid
    # Also capture raw 2024Q4 primaryid -> caseid mapping for exact Osimertinib 2024Q4 re-versioning forensics
    q24q4_pid_to_cid: dict[str, str] = {}
    with zipfile.ZipFile(zips["2024Q4"], "r") as zf:
        demo_mem = find_zip_member(zf, "DEMO")
        assert demo_mem is not None
        it = iter_dollar_rows(zf, demo_mem)
        cidx = next(it)
        i_pid, i_cid = cidx["primaryid"], cidx["caseid"]
        for parts in it:
            p_s, c_s = parts[i_pid].strip(), parts[i_cid].strip()
            if p_s and c_s:
                q24q4_pid_to_cid[p_s] = c_s
    n_final_cases = len(active_pid_to_quarter)
    print(
        f"  DEMO raw={raw_demo_rows:,} -> unique caseids={n_unique_caseids_pre_del:,} "
        f"-> deleted list={n_deleted_total_list:,} (in-window={n_deleted_in_window:,}) "
        f"-> final deduplicated cases={n_final_cases:,}"
    )

    # Pass 2: Extract Primary Suspect (PS) drug hits, PS-linked NSCLC indications, and REAC preferred terms
    # For each active primaryid belonging to our 4 drugs:
    # ps_hits[pid] = (drug_canon, set_of_ps_drug_seqs)
    ps_hits: dict[str, tuple[str, set[str]]] = {}
    shp2_inv_ps: Counter[str] = Counter()
    osim_2024q4_raw_ps_caseids: set[str] = set()

    for q in QUARTERS:
        with zipfile.ZipFile(zips[q], "r") as zf:
            drug_mem = find_zip_member(zf, "DRUG")
            assert drug_mem is not None
            it = iter_dollar_rows(zf, drug_mem)
            cidx = next(it)
            i_pid = cidx["primaryid"]
            i_dseq = cidx["drug_seq"]
            i_role = cidx["role_cod"]
            i_dn = cidx["drugname"]
            i_pai = cidx.get("prod_ai", -1)
            for parts in it:
                if parts[i_role].strip().upper() != "PS":
                    continue
                pid = parts[i_pid].strip()
                dn = parts[i_dn].strip()
                pai = parts[i_pai].strip() if i_pai >= 0 else ""
                if q == "2024Q4":
                    canon_raw = match_target_drug(pai, dn)
                    if canon_raw == "OSIMERTINIB" and pid in q24q4_pid_to_cid:
                        osim_2024q4_raw_ps_caseids.add(q24q4_pid_to_cid[pid])
                if active_pid_to_quarter.get(pid) != q:
                    continue
                canon = match_target_drug(pai, dn)
                if canon:
                    dseq = parts[i_dseq].strip()
                    if pid not in ps_hits:
                        ps_hits[pid] = (canon, {dseq})
                    elif ps_hits[pid][0] == canon:
                        ps_hits[pid][1].add(dseq)
                else:
                    u_both = f"{pai.upper()} {dn.upper()}"
                    for tok in SHP2_INVESTIGATIONAL_TOKENS:
                        if tok in u_both:
                            shp2_inv_ps[tok] += 1
                            break

    # Now scan INDI (linked strictly on primaryid AND indi_drug_seq in ps_drug_seqs) and REAC
    nsclc_pids: set[str] = set()
    pid_clusters: dict[str, set[str]] = defaultdict(set)
    pid_supp_clusters: dict[str, set[str]] = defaultdict(set)
    pid_qtc_pts: dict[str, set[str]] = defaultdict(set)
    qtc_specific_pts = {"ELECTROCARDIOGRAM QT PROLONGED", "LONG QT SYNDROME", "TORSADE DE POINTES"}

    # Reverse lookup PT -> cluster names for O(1) matching
    pt_to_cluster: dict[str, list[str]] = defaultdict(list)
    for cname, pts in AE_CLUSTERS.items():
        for pt in pts:
            pt_to_cluster[pt].append(cname)
    pt_to_supp: dict[str, list[str]] = defaultdict(list)
    for cname, pts in SUPPLEMENTARY_CLUSTERS.items():
        for pt in pts:
            pt_to_supp[pt].append(cname)

    for q in QUARTERS:
        q_pids = {pid for pid in ps_hits if active_pid_to_quarter[pid] == q}
        if not q_pids:
            continue
        with zipfile.ZipFile(zips[q], "r") as zf:
            indi_mem = find_zip_member(zf, "INDI")
            if indi_mem:
                it = iter_dollar_rows(zf, indi_mem)
                cidx = next(it)
                i_pid = cidx["primaryid"]
                i_dseq = cidx["indi_drug_seq"]
                i_pt = cidx["indi_pt"]
                for parts in it:
                    pid = parts[i_pid].strip()
                    if pid not in q_pids:
                        continue
                    if parts[i_dseq].strip() in ps_hits[pid][1]:
                        if is_nsclc_indication(parts[i_pt]):
                            nsclc_pids.add(pid)
            reac_mem = find_zip_member(zf, "REAC")
            assert reac_mem is not None
            it = iter_dollar_rows(zf, reac_mem)
            cidx = next(it)
            i_pid = cidx["primaryid"]
            i_pt = cidx["pt"]
            for parts in it:
                pid = parts[i_pid].strip()
                if pid not in q_pids:
                    continue
                pt_u = parts[i_pt].strip().upper()
                if pt_u in pt_to_cluster:
                    for cn in pt_to_cluster[pt_u]:
                        pid_clusters[pid].add(cn)
                        if cn == "QTc_Prolongation_Arrhythmia":
                            pid_qtc_pts[pid].add(pt_u)
                if pt_u in pt_to_supp:
                    for cn in pt_to_supp[pt_u]:
                        pid_supp_clusters[pid].add(cn)

    print("[2/3] Computing symmetric 2x2 active-comparator disproportionality (All Indications & NSCLC_Only)...")
    # Build per-drug case sets and quarterly trends (both latest-version quarter & first-seen quarter)
    drug_pids_all: dict[str, set[str]] = defaultdict(set)
    drug_pids_nsclc: dict[str, set[str]] = defaultdict(set)
    quarterly_ps: dict[str, dict[str, int]] = {d: {q: 0 for q in QUARTERS} for d in DRUG_SYNONYMS}
    quarterly_ps_first: dict[str, dict[str, int]] = {d: {q: 0 for q in QUARTERS} for d in DRUG_SYNONYMS}

    for pid, (canon, _) in ps_hits.items():
        drug_pids_all[canon].add(pid)
        quarterly_ps[canon][active_pid_to_quarter[pid]] += 1
        quarterly_ps_first[canon][active_pid_to_first_q[pid]] += 1
        if pid in nsclc_pids:
            drug_pids_nsclc[canon].add(pid)

    # Evaluate all 4 contrasts x 2 strata x 7 clusters = 56 tests
    res_rows: list[dict[str, Any]] = []
    for stratum, pool_map in [("All_Indications", drug_pids_all), ("NSCLC_Only", drug_pids_nsclc)]:
        for cname_contrast, target_drugs, comp_drugs in CONTRASTS:
            tgt_set: set[str] = set()
            for td in target_drugs:
                tgt_set |= pool_map[td]
            cmp_set: set[str] = set()
            for cd in comp_drugs:
                cmp_set |= pool_map[cd]
            n_tgt = len(tgt_set)
            n_cmp = len(cmp_set)
            for cl_name in AE_CLUSTERS:
                a = sum(1 for pid in tgt_set if cl_name in pid_clusters[pid])
                b = n_tgt - a
                c = sum(1 for pid in cmp_set if cl_name in pid_clusters[pid])
                d = n_cmp - c
                st = compute_ror_fisher(a, b, c, d)
                res_rows.append({
                    "stratum": stratum,
                    "contrast": cname_contrast,
                    "target_group": "+".join(target_drugs),
                    "comparator_group": "+".join(comp_drugs),
                    "ae_cluster": cl_name,
                    "is_negative_control": int(cl_name.endswith("NegCtrl")),
                    "target_events_a": a,
                    "target_total": n_tgt,
                    "target_pct": round(a / float(n_tgt) * 100.0, 2) if n_tgt else 0.0,
                    "comp_events_c": c,
                    "comp_total": n_cmp,
                    "comp_pct": round(c / float(n_cmp) * 100.0, 2) if n_cmp else 0.0,
                    "ror": st["ror"],
                    "ci95_low": st["ci95_low"],
                    "ci95_high": st["ci95_high"],
                    "fisher_p": st["fisher_p"],
                    "haldane_applied": st["haldane_applied"],
                })

    df_res = pd.DataFrame(res_rows)
    # BH-FDR across ALL 56 tested contrasts (global) AND within each stratum (28 each)
    df_res["fdr_q_global56"] = bh_fdr(df_res["fisher_p"].tolist())
    q_strat = np.zeros(len(df_res), dtype=np.float64)
    for st_name in ("All_Indications", "NSCLC_Only"):
        idx = df_res.index[df_res["stratum"] == st_name].tolist()
        qs = bh_fdr(df_res.loc[idx, "fisher_p"].tolist())
        for i_row, qv in zip(idx, qs):
            q_strat[i_row] = qv
    df_res["fdr_q_within_stratum"] = q_strat

    # Drug-level descriptive profile (including supplementary LVEF & Cytopenia clusters)
    drug_summary = {}
    for d in DRUG_SYNONYMS:
        sa = drug_pids_all[d]
        sn = drug_pids_nsclc[d]
        drug_summary[d] = {
            "ps_all_indications": len(sa),
            "ps_nsclc_only": len(sn),
            "nsclc_share_pct": round(len(sn) / float(len(sa)) * 100.0, 1) if sa else 0.0,
            "quarterly_ps": quarterly_ps[d],
            "quarterly_ps_first_seen": quarterly_ps_first[d],
            "cluster_counts_all": {cl: sum(1 for p in sa if cl in pid_clusters[p]) for cl in AE_CLUSTERS},
            "cluster_counts_nsclc": {cl: sum(1 for p in sn if cl in pid_clusters[p]) for cl in AE_CLUSTERS},
            "supp_counts_all": {cl: sum(1 for p in sa if cl in pid_supp_clusters[p]) for cl in SUPPLEMENTARY_CLUSTERS},
            "supp_counts_nsclc": {cl: sum(1 for p in sn if cl in pid_supp_clusters[p]) for cl in SUPPLEMENTARY_CLUSTERS},
        }

    # Supplementary Trametinib vs Osimertinib LVEF & Sotorasib vs Osimertinib Cytopenia checks
    supp_checks = {}
    for stratum, pool_map in [("All_Indications", drug_pids_all), ("NSCLC_Only", drug_pids_nsclc)]:
        for cl in SUPPLEMENTARY_CLUSTERS:
            t_set, o_set = pool_map["TRAMETINIB"], pool_map["OSIMERTINIB"]
            a = sum(1 for p in t_set if cl in pid_supp_clusters[p])
            c = sum(1 for p in o_set if cl in pid_supp_clusters[p])
            supp_checks[f"{stratum}_TRAMETINIB_vs_OSIMERTINIB_{cl}"] = {
                "a": a, "n_t": len(t_set), "c": c, "n_o": len(o_set),
                **compute_ror_fisher(a, len(t_set) - a, c, len(o_set) - c),
            }

    # Exact Osimertinib 2024Q4 re-versioning forensics & QTc PT breakdown
    osim_first_24q4_latest_q: Counter[str] = Counter()
    for pid in drug_pids_all["OSIMERTINIB"]:
        if active_pid_to_first_q[pid] == "2024Q4":
            osim_first_24q4_latest_q[active_pid_to_quarter[pid]] += 1
    osim_raw_24q4_latest_q: Counter[str] = Counter()
    osim_raw_24q4_deleted = 0
    for cid in osim_2024q4_raw_ps_caseids:
        if cid in deleted_in_window:
            osim_raw_24q4_deleted += 1
        elif cid in best_case:
            osim_raw_24q4_latest_q[best_case[cid][4]] += 1
    n_osim_first_24q4 = sum(osim_first_24q4_latest_q.values())
    n_osim_first_24q4_to_25q3 = osim_first_24q4_latest_q.get("2025Q3", 0)
    n_osim_first_24q4_reversioned = n_osim_first_24q4 - osim_first_24q4_latest_q.get("2024Q4", 0)
    osim_reversioning_audit = {
        "raw_2024q4_ps_caseids": len(osim_2024q4_raw_ps_caseids),
        "raw_2024q4_ps_deleted_by_fda": osim_raw_24q4_deleted,
        "raw_2024q4_ps_latest_quarter_breakdown": dict(sorted(osim_raw_24q4_latest_q.items())),
        "active_ps_first_seen_2024q4_total": n_osim_first_24q4,
        "active_ps_first_seen_2024q4_remaining_in_2024q4": osim_first_24q4_latest_q.get("2024Q4", 0),
        "active_ps_first_seen_2024q4_reversioned_to_2025q3": n_osim_first_24q4_to_25q3,
        "active_ps_first_seen_2024q4_reversioned_to_2025q3_pct": round(n_osim_first_24q4_to_25q3 / float(n_osim_first_24q4) * 100.0, 1) if n_osim_first_24q4 else 0.0,
        "active_ps_first_seen_2024q4_reversioned_any_later_q": n_osim_first_24q4_reversioned,
        "active_ps_first_seen_2024q4_reversioned_any_later_q_pct": round(n_osim_first_24q4_reversioned / float(n_osim_first_24q4) * 100.0, 1) if n_osim_first_24q4 else 0.0,
        "active_ps_first_seen_2024q4_latest_quarter_breakdown": dict(sorted(osim_first_24q4_latest_q.items())),
    }

    qtc_pt_breakdown: dict[str, Any] = {}
    for d in DRUG_SYNONYMS:
        for s_lbl, pset in [("All_Indications", drug_pids_all[d]), ("NSCLC_Only", drug_pids_nsclc[d])]:
            q_pids_d = [p for p in pset if "QTc_Prolongation_Arrhythmia" in pid_clusters[p]]
            pt_c: Counter[str] = Counter()
            n_qt_spec = 0
            for p in q_pids_d:
                pts = pid_qtc_pts[p]
                for pt in pts:
                    pt_c[pt] += 1
                if pts & qtc_specific_pts:
                    n_qt_spec += 1
            qtc_pt_breakdown[f"{d}_{s_lbl}"] = {
                "cluster_cases": len(q_pids_d),
                "qt_specific_cases": n_qt_spec,
                "pt_counts": dict(pt_c.most_common()),
            }

    df_labels, label_details = audit_dailymed_and_fda_labels()

    df_res.to_csv(ROOT / "faers_shp2_context_results.csv", index=False)
    df_labels.to_csv(ROOT / "faers_shp2_label_audit.csv", index=False)

    audit = {
        "quarters": QUARTERS,
        "deduplication_audit": {
            "raw_demo_rows": raw_demo_rows,
            "unique_caseids_pre_delete": n_unique_caseids_pre_del,
            "fda_deleted_caseids_total_list": n_deleted_total_list,
            "fda_deleted_caseids_in_window": n_deleted_in_window,
            "final_deduplicated_cases": n_final_cases,
            "role_filter": "PS (Primary Suspect) only",
            "nsclc_linkage": "INDI joined strictly on (primaryid, indi_drug_seq == ps_drug_seq)",
        },
        "osimertinib_2024q4_reversioning_audit": osim_reversioning_audit,
        "qtc_cluster_pt_breakdown": qtc_pt_breakdown,
        "n_primary_contrasts_tested": int(len(df_res)),
        "investigational_shp2_ps_reports_found": dict(shp2_inv_ps),
        "drug_profiles": drug_summary,
        "supplementary_cardiac_cytopenia_checks": supp_checks,
        "dailymed_label_details": label_details,
        "epistemology_note": "FAERS disproportionality analyses are observational and hypothesis-generating; they lack patient-exposure denominators and cannot establish causality or clinical incidence.",
    }
    (ROOT / "faers_shp2_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("\n=== DRUG PS COHORT COUNTS ===")
    for d, info in drug_summary.items():
        print(f"  {d:12s} | All={info['ps_all_indications']:5d} | NSCLC={info['ps_nsclc_only']:5d} ({info['nsclc_share_pct']:5.1f}%) | LVEF(all)={info['supp_counts_all']['Cardiomyopathy_LVEF']} | Cyto(all)={info['supp_counts_all']['Thrombocytopenia_Cytopenia']}")

    print("\n=== NSCLC_Only PRIMARY ACTIVE-COMPARATOR CONTRASTS ===")
    sub_n = df_res[df_res["stratum"] == "NSCLC_Only"][
        ["contrast", "ae_cluster", "target_events_a", "target_total", "comp_events_c", "comp_total", "ror", "ci95_low", "ci95_high", "fdr_q_global56"]
    ]
    print(sub_n.to_string(index=False))

    print("\n=== DAILYMED LABEL AUDIT ===")
    print(df_labels.to_string(index=False))


if __name__ == "__main__":
    main()
