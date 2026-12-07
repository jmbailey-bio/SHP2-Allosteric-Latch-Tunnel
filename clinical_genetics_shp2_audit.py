#!/usr/bin/env python3
"""Live ClinicalTrials.gov v2 SHP2 Pipeline & Open Targets Platform v4 Constraint Audit.

Portable, zero-hardcoded-path script that queries:
  1. ClinicalTrials.gov API v2 across all clinical SHP2 allosteric inhibitor agents
     (TNO155/batoprotafib, RMC-4630/vociprotafib, JAB-3068, JAB-3312/sitneprotafib,
     RLY-1971/GDC-1971/migoprotafib, BBP-398/IACS-15509/BMS-986466, ERAS-601, BPI-442096,
     PF-07284892, ICP-189, SH3809, HBI-2376, ET0038, and generic "SHP2" interventional
     trial search) to audit Phase, Status, Enrollment, Monotherapy vs Combination
     (KRAS G12C, EGFR, MEK/ERK/RAF, CDK4/6, ICI, other), attrition/retention, and
     calendar-era confounding.
  2. Open Targets Platform v4 GraphQL for gnomAD genetic constraint (LOF o/e, missense Z,
     pLI/LOEUF), tractability, and target safety liabilities across the 10-gene
     SHP2-RAS-MAPK signaling axis (PTPN11, PTPN6, SOS1, KRAS, NRAS, BRAF, MAP2K1,
     MAP2K2, EGFR, GAB1).

Outputs:
  - shp2_clinical_trials.csv
  - shp2_clinical_trials_summary.json
  - shp2_opentargets_constraint.csv
  - shp2_opentargets_summary.json

Run via:
  uv run --python 3.12 --with numpy --with scipy --with pandas --with certifi --with requests \
      clinical_genetics_shp2_audit.py
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "clinical_ot"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SHP2-Allosteric-Latch-Tunnel/1.0 (academic-research)"})

CT_API = "https://clinicaltrials.gov/api/v2/studies"
OT_API = "https://api.platform.opentargets.org/api/v4/graphql"

# Canonical clinical SHP2 allosteric inhibitor synonyms -> standardized agent name
SHP2_AGENTS: dict[str, list[str]] = {
    "TNO155 (batoprotafib)": ["TNO155", "batoprotafib", "TNO-155"],
    "RMC-4630 (vociprotafib)": ["RMC-4630", "RMC4630", "vociprotafib"],
    "JAB-3312 (sitneprotafib)": ["JAB-3312", "JAB3312", "sitneprotafib"],
    "JAB-3068": ["JAB-3068", "JAB3068"],
    "GDC-1971 / RLY-1971 (migoprotafib)": ["RLY-1971", "RLY1971", "GDC-1971", "GDC1971", "migoprotafib"],
    "BBP-398 (IACS-15509 / BMS-986466)": ["BBP-398", "BBP398", "IACS-15509", "IACS15509", "BMS-986466", "BMS986466"],
    "ERAS-601": ["ERAS-601", "ERAS601"],
    "BPI-442096": ["BPI-442096", "BPI442096"],
    "PF-07284892": ["PF-07284892", "PF07284892", "ARRY-558"],
    "ICP-189": ["ICP-189", "ICP189"],
    "SH3809": ["SH3809", "SH-3809"],
    "HBI-2376": ["HBI-2376", "HBI2376"],
    "ET0038": ["ET0038", "ET-0038"],
    "HS-10381": ["HS-10381", "HS10381"],
    "GH21": ["GH21"],
    "NSD-101": ["NSD-101"],
}

# Literature-sourced structural binding-site disclosure status for clinical SHP2 inhibitors
# (explicitly distinguishes structurally disclosed Tunnel agents from early-stage agents without public structural disclosure)
AGENT_BINDING_SITE_CLASS: dict[str, str] = {
    "TNO155 (batoprotafib)": "Disclosed_Tunnel_Allosteric",
    "RMC-4630 (vociprotafib)": "Disclosed_Tunnel_Allosteric",
    "JAB-3312 (sitneprotafib)": "Disclosed_Tunnel_Allosteric",
    "JAB-3068": "Disclosed_Tunnel_Allosteric",
    "GDC-1971 / RLY-1971 (migoprotafib)": "Disclosed_Tunnel_Allosteric",
    "BBP-398 (IACS-15509 / BMS-986466)": "Disclosed_Tunnel_Allosteric",
    "PF-07284892": "Disclosed_Tunnel_Allosteric",
    "ERAS-601": "Disclosed_Tunnel_Allosteric",
    "BPI-442096": "Undisclosed_Clinical_Allosteric",
    "ICP-189": "Undisclosed_Clinical_Allosteric",
    "SH3809": "Undisclosed_Clinical_Allosteric",
    "HBI-2376": "Undisclosed_Clinical_Allosteric",
    "ET0038": "Undisclosed_Clinical_Allosteric",
    "HS-10381": "Undisclosed_Clinical_Allosteric",
    "GH21": "Undisclosed_Clinical_Allosteric",
    "NSD-101": "Undisclosed_Clinical_Allosteric",
}

PARTNER_PATTERNS: list[tuple[str, list[str]]] = [
    ("KRAS_G12C", [
        "sotorasib", "amg 510", "amg510", "adagrasib", "mrtx849", "mrtx-849",
        "glecirasib", "jab-21822", "jab21822", "divarasib", "gdc-6036", "gdc6036",
        "opnurasib", "jdq443", "jdq-443", "garsorasib", "d-1553", "d1553",
        "fulzerasib", "ibi351", "olomorasib", "ly3537982", "ly-3537982",
        "gfh925", "bpi-421286", "mk-1084", "rmc-6291", "elironrasib",
    ]),
    ("KRAS_RAS_Multi", [
        "rmc-6236", "daraxonrasib",
    ]),
    ("EGFR", [
        "osimertinib", "nazartinib", "egf816", "lazertinib", "furmonertinib",
        "almonertinib", "cetuximab", "panitumumab", "erlotinib", "gefitinib", "afatinib", "amivantamab",
    ]),
    ("MAPK_MEK_ERK_RAF", [
        "trametinib", "cobimetinib", "binimetinib", "selumetinib", "mirdametinib",
        "rineterkib", "ltt462", "ltt-462", "ulixertinib", "ly3214996", "eras-007",
        "naporafenib", "lxh254", "lxh-254", "dabrafenib", "encorafenib", "vemurafenib",
        "avutometinib", "gh55",
    ]),
    ("ICI_PD1_PDL1", [
        "spartalizumab", "pdr001", "pembrolizumab", "nivolumab", "atezolizumab",
        "tislelizumab", "sintilimab", "camrelizumab", "toripalimab", "durvalumab", "cemiplimab", "retifanlimab",
        "pd1 inhibitor", "pd-1 inhibitor", "pd-l1 inhibitor",
    ]),
    ("CDK4_6", ["ribociclib", "palbociclib", "abemaciclib"]),
    ("ALK_MET_RTK", ["lorlatinib", "alectinib", "crizotinib", "capmatinib", "tepotinib", "savolitinib", "infigratinib", "erdafitinib"]),
    ("FLT3", ["gilteritinib", "xospata"]),
]

PROBE_DRUG_TOKENS = (
    "placebo", "midazolam", "rabeprazole", "itraconazole", "rifampin",
    "omeprazole", "food", "high-fat", "rosuvastatin", "digoxin", "caffeine",
)
JUNK_IV_RE = re.compile(r"^(?:phase\s*[i12v]+(?:\s*[:\-]\s*.*|\s+dose\s+.*)?|dose\s+(?:escalation|expansion))$", re.I)

ACTIVE_STATUSES = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"}
DISCONTINUED_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED"}

AXIS_GENES = ["PTPN11", "PTPN6", "SOS1", "KRAS", "NRAS", "BRAF", "MAP2K1", "MAP2K2", "EGFR", "GAB1"]


def fetch_json_cached(url: str, params: dict[str, Any] | None, cache_name: str, method: str = "GET", json_body: dict[str, Any] | None = None) -> dict[str, Any]:
    cp = CACHE_DIR / cache_name
    if cp.exists() and cp.stat().st_size > 0:
        return json.loads(cp.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            if method == "POST":
                r = SESSION.post(url, json=json_body, timeout=40)
            else:
                r = SESSION.get(url, params=params, timeout=40)
            r.raise_for_status()
            data = r.json()
            cp.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.15)
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed request to {url}")


def query_ctgov_term(term: str, field: str = "query.intr") -> list[dict[str, Any]]:
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", f"ct_{field}_{term}") + ".json"
    cp = CACHE_DIR / safe_name
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    studies: list[dict[str, Any]] = []
    token = None
    while True:
        params: dict[str, Any] = {field: term, "pageSize": 100, "format": "json"}
        if token:
            params["pageToken"] = token
        for attempt in range(4):
            try:
                r = SESSION.get(CT_API, params=params, timeout=40)
                r.raise_for_status()
                js = r.json()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        studies.extend(js.get("studies", []))
        token = js.get("nextPageToken")
        if not token:
            break
        time.sleep(0.15)
    cp.write_text(json.dumps(studies), encoding="utf-8")
    return studies


def detect_shp2_agents(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for canon, syns in SHP2_AGENTS.items():
        for syn in syns:
            pat = r"(?<![a-z0-9])" + re.escape(syn.lower()) + r"(?![a-z0-9])"
            if re.search(pat, low):
                hits.append(canon)
                break
    return hits


def detect_partner_classes(text: str) -> list[str]:
    low = text.lower()
    classes = []
    for cls, terms in PARTNER_PATTERNS:
        for t in terms:
            pat = r"(?<![a-z0-9])" + re.escape(t.lower()) + r"(?![a-z0-9])"
            if re.search(pat, low):
                classes.append(cls)
                break
    return classes


def fisher_or_ci(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    _, pval = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    zero_flag = min(a, b, c, d) == 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if zero_flag else (float(a), float(b), float(c), float(d))
    or_val = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
    hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
    return {
        "table_2x2": [[a, b], [c, d]],
        "odds_ratio": round(or_val, 3),
        "ci95_low": round(lo, 3),
        "ci95_high": round(hi, 3),
        "fisher_p": float(pval),
        "haldane_correction": zero_flag,
    }


def run_clinical_trials_audit() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[1/2] Querying live ClinicalTrials.gov v2 across all SHP2 allosteric inhibitor agents...")
    all_raw: dict[str, dict[str, Any]] = {}

    # Query every known SHP2 inhibitor synonym + generic SHP2 drug search
    search_terms = [
        ("query.intr", "TNO155"), ("query.intr", "batoprotafib"),
        ("query.intr", "RMC-4630"), ("query.intr", "vociprotafib"),
        ("query.intr", "JAB-3312"), ("query.intr", "sitneprotafib"),
        ("query.intr", "JAB-3068"),
        ("query.intr", "RLY-1971"), ("query.intr", "GDC-1971"), ("query.intr", "migoprotafib"),
        ("query.intr", "BBP-398"), ("query.intr", "IACS-15509"), ("query.intr", "BMS-986466"),
        ("query.intr", "ERAS-601"), ("query.intr", "BPI-442096"),
        ("query.intr", "PF-07284892"), ("query.intr", "ARRY-558"),
        ("query.intr", "ICP-189"), ("query.intr", "SH3809"),
        ("query.intr", "HBI-2376"), ("query.intr", "ET0038"),
        ("query.intr", "HS-10381"),
        ("query.term", "SHP2 inhibitor"),
    ]
    for fld, term in search_terms:
        for st in query_ctgov_term(term, field=fld):
            nct = st.get("protocolSection", {}).get("identificationModule", {}).get("nctId")
            if nct:
                all_raw[nct] = st

    rows: list[dict[str, Any]] = []
    for nct, st in sorted(all_raw.items()):
        ps = st.get("protocolSection", {})
        design = ps.get("designModule", {})
        if design.get("studyType") != "INTERVENTIONAL":
            continue
        ident = ps.get("identificationModule", {})
        status_mod = ps.get("statusModule", {})
        sponsor_mod = ps.get("sponsorCollaboratorsModule", {})
        arms_mod = ps.get("armsInterventionsModule", {})
        cond_mod = ps.get("conditionsModule", {})

        title = ident.get("briefTitle") or ident.get("officialTitle") or ""
        interventions = arms_mod.get("interventions", []) or []
        arm_groups = arms_mod.get("armGroups", []) or []
        drug_names = [iv.get("name", "") for iv in interventions if iv.get("type") in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", None)]
        all_iv_text = " | ".join(
            [iv.get("name", "") + " " + " ".join(iv.get("otherNames", []) or []) for iv in interventions]
        )
        full_text = f"{title} || {all_iv_text}"

        # Confirm it actually evaluates a SHP2 allosteric inhibitor (match known agent OR explicit "SHP2" drug intervention)
        agents = detect_shp2_agents(all_iv_text + " " + title)
        if not agents:
            # Check if an actual DRUG intervention mentions SHP2 inhibitor
            if any("shp2" in d.lower() for d in drug_names):
                agents = ["Other_SHP2_Inhibitor"]
            else:
                continue

        # Build normalized lookup from interventionName strings -> full intervention metadata
        iv_lookup: dict[str, dict[str, Any]] = {}
        for iv in interventions:
            nm = (iv.get("name") or "").strip()
            tp = (iv.get("type") or "").strip().upper()
            iv_lookup[nm.lower()] = iv
            if tp:
                tp_title = tp.replace("_", " ").title()
                iv_lookup[f"{tp_title}: {nm}".lower()] = iv
                iv_lookup[f"{tp}: {nm}".lower()] = iv

        def clean_iv_display(raw_s: str) -> str:
            s = re.sub(r"^(?:Drug|Biological|Combination Product)\s*:\s*", "", raw_s.strip(), flags=re.I)
            s = re.sub(r"^(?:Drug|Biological|Combination Product)\s*:\s*", "", s.strip(), flags=re.I)
            return s.strip()

        def is_probe_or_junk(name_s: str) -> bool:
            low = name_s.strip().lower()
            if not low or JUNK_IV_RE.match(low):
                return True
            return any(tok in low for tok in PROBE_DRUG_TOKENS)

        # Strict arm-level parsing: restrict partner-class and mono/combo classification
        # STRICTLY to EXPERIMENTAL armGroups that contain a SHP2 agent!
        has_mono_arm = False
        has_combo_arm = False
        has_non_shp2_exp_arm = False
        shp2_arm_count = 0
        partner_classes_set: list[str] = []
        non_shp2_drugs: list[str] = []

        def add_partner_class(cls_name: str) -> None:
            if cls_name not in partner_classes_set:
                partner_classes_set.append(cls_name)

        def add_partner_drug(dname: str) -> None:
            dn_clean = clean_iv_display(dname)
            if dn_clean and not is_probe_or_junk(dn_clean) and dn_clean not in non_shp2_drugs:
                non_shp2_drugs.append(dn_clean)

        exp_arms = [ag for ag in arm_groups if (ag.get("type") or "").upper() in ("EXPERIMENTAL", "")]
        for ag in exp_arms:
            lbl_raw = (ag.get("label") or "").strip()
            ag_ivs = ag.get("interventionNames", []) or []

            # Expand each intervention in this arm with its otherNames from interventions[]
            expanded_entries: list[tuple[str, str, str]] = []  # (display_name, expanded_text, iv_type)
            for raw_iv in ag_ivs:
                disp = clean_iv_display(raw_iv)
                rec = iv_lookup.get(raw_iv.strip().lower()) or iv_lookup.get(disp.lower())
                iv_type = (rec.get("type") or "").upper() if rec else ""
                if not iv_type:
                    m_pref = re.match(r"^(Drug|Biological|Combination Product)\s*:", raw_iv.strip(), flags=re.I)
                    iv_type = m_pref.group(1).upper().replace(" ", "_") if m_pref else "DRUG"
                other_s = " ".join(rec.get("otherNames", []) or []) if rec else ""
                exp_txt = f"{disp} {other_s}".strip()
                expanded_entries.append((disp, exp_txt, iv_type))

            arm_iv_joined = " | ".join(e[1] for e in expanded_entries)
            arm_has_shp2 = (
                bool(detect_shp2_agents(arm_iv_joined))
                or ("shp2" in arm_iv_joined.lower())
                or bool(detect_shp2_agents(lbl_raw))
            )
            if not arm_has_shp2:
                has_non_shp2_exp_arm = True
                continue

            shp2_arm_count += 1
            arm_partners: list[str] = []
            arm_pclasses: list[str] = []
            non_junk_drug_ivs = 0

            for disp, exp_txt, iv_type in expanded_entries:
                if iv_type not in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", ""):
                    continue
                if is_probe_or_junk(disp):
                    continue
                non_junk_drug_ivs += 1
                if detect_shp2_agents(exp_txt) or "shp2" in exp_txt.lower():
                    # Handle bundled intervention strings like "BBP-398 with nivolumab" or "TNO155 in combination with EGF816 (nazartinib)"
                    bundled_cls = detect_partner_classes(exp_txt)
                    for bc in bundled_cls:
                        if bc not in arm_pclasses:
                            arm_pclasses.append(bc)
                        add_partner_class(bc)
                    if bundled_cls:
                        m_b = re.search(r"(?:in combination with|with|plus|\+)\s+(.+)$", disp, flags=re.I)
                        if m_b:
                            p_tok = m_b.group(1).strip()
                            arm_partners.append(p_tok)
                            add_partner_drug(p_tok)
                else:
                    arm_partners.append(disp)
                    add_partner_drug(disp)
                    for pc in detect_partner_classes(exp_txt):
                        if pc not in arm_pclasses:
                            arm_pclasses.append(pc)
                        add_partner_class(pc)

            # Fallback for sponsor junk intervention names (e.g., NCT07446725 where arm label = "GH55 Capsule in combination with GH21 Capsule"
            # while interventionNames contains "Drug: Phase I dose escalation")
            if non_junk_drug_ivs == 0 and lbl_raw:
                lbl_pclasses = detect_partner_classes(lbl_raw)
                for pc in lbl_pclasses:
                    if pc not in arm_pclasses:
                        arm_pclasses.append(pc)
                    add_partner_class(pc)
                # Extract non-SHP2 code token from label (e.g., GH55)
                for m_code in re.finditer(r"\b([A-Z]{2,5}-?\d{2,6})\b", lbl_raw):
                    tok = m_code.group(1)
                    if not detect_shp2_agents(tok):
                        arm_partners.append(tok)
                        add_partner_drug(tok)

            if arm_partners or arm_pclasses:
                has_combo_arm = True
            else:
                has_mono_arm = True

        # Fallback if a study registered zero armGroups
        if shp2_arm_count == 0:
            for iv in interventions:
                if iv.get("type") not in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT"):
                    continue
                disp = clean_iv_display(iv.get("name", ""))
                if is_probe_or_junk(disp):
                    continue
                iv_txt = disp + " " + " ".join(iv.get("otherNames", []) or [])
                if detect_shp2_agents(iv_txt) or "shp2" in iv_txt.lower():
                    for pc in detect_partner_classes(iv_txt):
                        add_partner_class(pc)
                else:
                    add_partner_drug(disp)
                    for pc in detect_partner_classes(iv_txt):
                        add_partner_class(pc)
            has_combo_arm = bool(non_shp2_drugs or partner_classes_set)
            has_mono_arm = not has_combo_arm

        partner_classes = partner_classes_set
        if not has_combo_arm:
            regimen = "Monotherapy"
            has_combo = False
        elif has_mono_arm and has_combo_arm:
            regimen = "Mono+Combo_Basket"
            has_combo = True
        else:
            regimen = "Combination"
            has_combo = True

        # Check DDI / PK / Healthy volunteer or organ-impairment PK study
        conds = cond_mod.get("conditions", []) or []
        cond_str = "; ".join(conds)
        is_healthy_pk = any(
            k in c.lower() for c in conds for k in ("healthy", "hepatic impairment", "renal impairment")
        )

        phases = design.get("phases", []) or ["NA"]
        phase_str = "/".join(phases)
        status = status_mod.get("overallStatus", "UNKNOWN")
        if status in ACTIVE_STATUSES:
            status_bucket = "Active"
        elif status == "COMPLETED":
            status_bucket = "Completed"
        elif status in DISCONTINUED_STATUSES:
            status_bucket = "Discontinued"
        else:
            status_bucket = "Unknown_Other"

        start_raw = (status_mod.get("startDateStruct") or {}).get("date", "")
        m_yr = re.match(r"(\d{4})", start_raw)
        start_year = int(m_yr.group(1)) if m_yr else None

        enr_info = design.get("enrollmentInfo") or {}
        enroll = enr_info.get("count")
        enroll_type = enr_info.get("type", "UNKNOWN")
        sponsor = (sponsor_mod.get("leadSponsor") or {}).get("name", "")
        sponsor_cls = (sponsor_mod.get("leadSponsor") or {}).get("class", "")
        why_stopped = (status_mod.get("whyStopped") or "").replace("\n", " ").strip()
        binding_site_cls = AGENT_BINDING_SITE_CLASS.get(agents[0], "Undisclosed_Clinical_Allosteric")

        rows.append({
            "nct_id": nct,
            "shp2_agent": "; ".join(agents),
            "primary_agent": agents[0],
            "binding_site_class": binding_site_cls,
            "phase": phase_str,
            "status": status,
            "status_bucket": status_bucket,
            "regimen_type": regimen,
            "includes_combination": int(has_combo),
            "is_multi_arm_master_protocol": int(has_non_shp2_exp_arm),
            "partner_classes": "; ".join(partner_classes) if partner_classes else ("None_Monotherapy" if not has_combo else "Other_Partner"),
            "non_shp2_drugs": "; ".join(non_shp2_drugs[:6]),
            "is_healthy_pk": int(is_healthy_pk),
            "enrollment": int(enroll) if enroll is not None else 0,
            "enrollment_type": enroll_type,
            "start_year": start_year,
            "sponsor": sponsor,
            "sponsor_class": sponsor_cls,
            "conditions": cond_str[:160],
            "why_stopped": why_stopped[:200],
            "title": title[:180],
        })

    df = pd.DataFrame(rows).sort_values(["primary_agent", "start_year", "nct_id"]).reset_index(drop=True)

    # Oncology therapeutic trials (exclude healthy-volunteer PK/food-effect studies for efficacy/attrition contrasts)
    onc = df[df["is_healthy_pk"] == 0].copy()
    mono_onc = onc[onc["includes_combination"] == 0]
    combo_onc = onc[onc["includes_combination"] == 1]

    # Active retention: Active vs Non-Active (Completed + Discontinued + Unknown)
    active_vs_non = fisher_or_ci(
        int((combo_onc["status_bucket"] == "Active").sum()),
        int((combo_onc["status_bucket"] != "Active").sum()),
        int((mono_onc["status_bucket"] == "Active").sum()),
        int((mono_onc["status_bucket"] != "Active").sum()),
    )
    # Discontinuation rate (Terminated/Withdrawn/Suspended vs Active/Completed)
    disc_vs_rest = fisher_or_ci(
        int((mono_onc["status_bucket"] == "Discontinued").sum()),
        int((mono_onc["status_bucket"] != "Discontinued").sum()),
        int((combo_onc["status_bucket"] == "Discontinued").sum()),
        int((combo_onc["status_bucket"] != "Discontinued").sum()),
    )

    # Partner class counts among oncology trials
    p_counter: Counter[str] = Counter()
    for pstr in onc["partner_classes"]:
        for tok in str(pstr).split("; "):
            p_counter[tok] += 1

    # Calendar-era check (start year of Mono vs Combo)
    mono_yrs = mono_onc["start_year"].dropna()
    combo_yrs = combo_onc["start_year"].dropna()
    _, yr_p = stats.mannwhitneyu(mono_yrs, combo_yrs, alternative="two-sided") if len(mono_yrs) > 0 and len(combo_yrs) > 0 else (0.0, 1.0)

    # Phase breakdown & agent breakdown
    agent_summary = []
    for ag, grp in onc.groupby("primary_agent"):
        agent_summary.append({
            "agent": ag,
            "n_oncology_trials": int(len(grp)),
            "active": int((grp["status_bucket"] == "Active").sum()),
            "completed": int((grp["status_bucket"] == "Completed").sum()),
            "discontinued": int((grp["status_bucket"] == "Discontinued").sum()),
            "unknown": int((grp["status_bucket"] == "Unknown_Other").sum()),
            "combo_trials": int((grp["includes_combination"] == 1).sum()),
            "total_enrollment": int(grp["enrollment"].sum()),
        })
    agent_summary.sort(key=lambda x: (-x["n_oncology_trials"], x["agent"]))

    # Phase 2/3 trials & multi-arm master protocols / enrollment-type breakdown
    p3_trials = onc[onc["phase"].str.contains("PHASE3", na=False)][["nct_id", "primary_agent", "phase", "status", "partner_classes", "enrollment"]].to_dict(orient="records")
    master_proto_rows = onc[onc["is_multi_arm_master_protocol"] == 1][["nct_id", "primary_agent", "enrollment", "enrollment_type", "partner_classes"]].to_dict(orient="records")
    enr_type_counts = {k: int(v) for k, v in onc["enrollment_type"].value_counts().items()}
    enr_type_sums = {k: int(v) for k, v in onc.groupby("enrollment_type")["enrollment"].sum().items()}
    bsite_counts = {k: int(v) for k, v in onc["binding_site_class"].value_counts().items()}

    summary = {
        "total_interventional_shp2_trials": int(len(df)),
        "healthy_volunteer_pk_trials": int((df["is_healthy_pk"] == 1).sum()),
        "oncology_therapeutic_trials": int(len(onc)),
        "total_oncology_enrollment": int(onc["enrollment"].sum()),
        "enrollment_type_trial_counts": enr_type_counts,
        "enrollment_type_participant_sums": enr_type_sums,
        "multi_arm_master_protocol_trials": master_proto_rows,
        "multi_arm_master_protocol_enrollment_sum": int(onc[onc["is_multi_arm_master_protocol"] == 1]["enrollment"].sum()),
        "binding_site_class_oncology": bsite_counts,
        "binding_site_note": "All structurally disclosed clinical SHP2 inhibitors target the interdomain Tunnel site; zero Latch or Groove modulators have entered clinical trials. Early Phase 1 agents without public chemical/structural disclosure are explicitly classified as Undisclosed_Clinical_Allosteric.",
        "icp189_registry_footnote": "NCT05370755 (ICP-189) mentions a planned anti-PD-1 combination in its brief title, but its sole registered experimental armGroup in ClinicalTrials.gov is Phase Ia ICP-189 monotherapy; classified strictly by registered armGroups as Monotherapy.",
        "status_counts_all": {k: int(v) for k, v in df["status"].value_counts().items()},
        "status_bucket_oncology": {k: int(v) for k, v in onc["status_bucket"].value_counts().items()},
        "phase_counts_oncology": {k: int(v) for k, v in onc["phase"].value_counts().items()},
        "regimen_counts_oncology": {k: int(v) for k, v in onc["regimen_type"].value_counts().items()},
        "monotherapy_oncology_n": int(len(mono_onc)),
        "monotherapy_active_n": int((mono_onc["status_bucket"] == "Active").sum()),
        "monotherapy_discontinued_n": int((mono_onc["status_bucket"] == "Discontinued").sum()),
        "monotherapy_completed_n": int((mono_onc["status_bucket"] == "Completed").sum()),
        "combination_oncology_n": int(len(combo_onc)),
        "combination_active_n": int((combo_onc["status_bucket"] == "Active").sum()),
        "combination_discontinued_n": int((combo_onc["status_bucket"] == "Discontinued").sum()),
        "combination_completed_n": int((combo_onc["status_bucket"] == "Completed").sum()),
        "combo_vs_mono_active_retention_fisher": active_vs_non,
        "mono_vs_combo_discontinuation_fisher": disc_vs_rest,
        "calendar_era_confounding": {
            "monotherapy_median_start_year": float(mono_yrs.median()) if len(mono_yrs) else None,
            "combination_median_start_year": float(combo_yrs.median()) if len(combo_yrs) else None,
            "start_year_mwu_p": float(yr_p),
            "note": "Earlier initiation of first-generation monotherapy cohorts contributes calendar-time confounding alongside biological escape/lack of single-agent durability.",
        },
        "partner_class_counts_oncology": dict(p_counter.most_common()),
        "phase3_trials": p3_trials,
        "agent_summary": agent_summary,
    }
    return df, summary


def run_opentargets_audit() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[2/2] Querying live Open Targets Platform v4 GraphQL for SHP2-RAS-MAPK constraint...")
    # Step 1: Resolve Ensembl IDs dynamically via mapIds
    map_q = """
    query MapGenes($terms: [String!]!) {
      mapIds(queryTerms: $terms, entityNames: ["target"]) {
        mappings {
          term
          hits {
            id
            name
            entity
          }
        }
      }
    }
    """
    m_res = fetch_json_cached(
        OT_API, None, "ot_map_genes.json", method="POST",
        json_body={"query": map_q, "variables": {"terms": AXIS_GENES}},
    )
    ens_map: dict[str, str] = {}
    for mp in m_res["data"]["mapIds"]["mappings"]:
        term = mp["term"]
        for h in mp["hits"]:
            if h["name"].upper() == term.upper():
                ens_map[term] = h["id"]
                break
        if term not in ens_map and mp["hits"]:
            ens_map[term] = mp["hits"][0]["id"]

    # Step 2: Query full target geneticConstraint, tractability & safetyLiabilities
    tgt_q = """
    query TargetAxis($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          exp
          obs
          oe
          oeLower
          oeUpper
          score
          upperRank
          upperBin6
        }
        tractability {
          label
          modality
          value
        }
        safetyLiabilities {
          event
          datasource
          effects {
            direction
            dosing
          }
        }
      }
    }
    """
    ids_ordered = [ens_map[g] for g in AXIS_GENES]
    t_res = fetch_json_cached(
        OT_API, None, "ot_target_axis.json", method="POST",
        json_body={"query": tgt_q, "variables": {"ids": ids_ordered}},
    )

    rows: list[dict[str, Any]] = []
    by_sym = {t["approvedSymbol"]: t for t in t_res["data"]["targets"]}
    safety_records: dict[str, list[str]] = {}

    for g in AXIS_GENES:
        t = by_sym[g]
        gc_map = {c["constraintType"]: c for c in (t.get("geneticConstraint") or [])}
        lof = gc_map.get("lof", {})
        mis = gc_map.get("mis", {})
        syn = gc_map.get("syn", {})

        sm_tract = [tr["label"] for tr in (t.get("tractability") or []) if tr.get("modality") == "SM" and tr.get("value")]
        saf = sorted({s["event"] for s in (t.get("safetyLiabilities") or []) if s.get("event")})
        safety_records[g] = saf

        rows.append({
            "gene": g,
            "ensembl_id": t["id"],
            "approved_name": t["approvedName"],
            "lof_oe": round(float(lof["oe"]), 4) if lof.get("oe") is not None else None,
            "lof_oe_lower": round(float(lof["oeLower"]), 4) if lof.get("oeLower") is not None else None,
            "lof_oe_upper_loeuf": round(float(lof["oeUpper"]), 4) if lof.get("oeUpper") is not None else None,
            "lof_pLI": round(float(lof["score"]), 4) if lof.get("score") is not None else None,
            "lof_obs": lof.get("obs"),
            "lof_exp": round(float(lof["exp"]), 1) if lof.get("exp") is not None else None,
            "lof_upper_bin6": lof.get("upperBin6"),
            "mis_oe": round(float(mis["oe"]), 4) if mis.get("oe") is not None else None,
            "mis_oe_upper": round(float(mis["oeUpper"]), 4) if mis.get("oeUpper") is not None else None,
            "mis_z_score": round(float(mis["score"]), 3) if mis.get("score") is not None else None,
            "syn_z_score": round(float(syn["score"]), 3) if syn.get("score") is not None else None,
            "sm_tractability_flags": "; ".join(sm_tract[:4]),
            "n_safety_liabilities": len(saf),
        })

    df_ot = pd.DataFrame(rows)
    summary = {
        "n_genes": len(df_ot),
        "ptpn11_vs_ptpn6": {
            "PTPN11": df_ot[df_ot["gene"] == "PTPN11"].iloc[0].to_dict(),
            "PTPN6": df_ot[df_ot["gene"] == "PTPN6"].iloc[0].to_dict(),
        },
        "most_constrained_by_loeuf": df_ot.sort_values("lof_oe_upper_loeuf")[["gene", "lof_oe", "lof_oe_upper_loeuf", "mis_z_score"]].to_dict(orient="records"),
        "safety_liabilities_by_gene": safety_records,
    }
    return df_ot, summary


def main() -> None:
    df_ct, ct_sum = run_clinical_trials_audit()
    df_ot, ot_sum = run_opentargets_audit()

    df_ct.to_csv(ROOT / "shp2_clinical_trials.csv", index=False)
    (ROOT / "shp2_clinical_trials_summary.json").write_text(json.dumps(ct_sum, indent=2) + "\n", encoding="utf-8")
    df_ot.to_csv(ROOT / "shp2_opentargets_constraint.csv", index=False)
    (ROOT / "shp2_opentargets_summary.json").write_text(json.dumps(ot_sum, indent=2) + "\n", encoding="utf-8")

    print("\n=== CLINICAL TRIALS SUMMARY ===")
    print(json.dumps({k: v for k, v in ct_sum.items() if k != "agent_summary"}, indent=2))
    print("\n=== TOP SHP2 AGENTS ===")
    print(pd.DataFrame(ct_sum["agent_summary"]).to_string(index=False))
    print("\n=== OPEN TARGETS v4 CONSTRAINT (SHP2-RAS-MAPK AXIS) ===")
    print(df_ot[["gene", "lof_oe", "lof_oe_upper_loeuf", "lof_pLI", "mis_oe", "mis_z_score", "n_safety_liabilities"]].to_string(index=False))


if __name__ == "__main__":
    main()
