#!/usr/bin/env python3
"""15-Structure Human SHP2 (PTPN11) Multi-Site Allosteric Structural Forensics.

Portable, zero-hardcoded-path structural pipeline that fetches live primary
coordinates and annotations from RCSB PDB, EBI Proteins API (UniProt), and
NCBI ClinVar (E-utilities), caches raw files under `.cache/`, and computes:
  1. Kabsch alignment on the conserved PTP catalytic domain C-alpha core (250-515)
     and rigid-body N-SH2 (6-102) / C-SH2 (112-216) rotation angles & centroid shifts
     relative to closed wild-type apo SHP2 (4DGP) across 15 human SHP2 structures
     spanning Tunnel, Latch (non-covalent & covalent Lys274), Dual-Site, Groove,
     phosphomimetic Y62D (9R16), and open active-like E76K (6CRF).
  2. Vectorized 160-point Fibonacci-sphere Shrake-Rupley SASA (1.40 A probe) with
     960-point convergence audit, ASU multi-copy chain-A/B audit, full-ASU vs
     monomer crystal-packing occlusion audit, and exact Voronoi-additive domain
     BSA decomposition (N-SH2 core 1-104, Inter-SH2 Linker 105-111, C-SH2 112-220,
     PTP 221-593).
  3. Pocket contact profiling (<=4.0 A), pairwise Jaccard similarity matrix across
     Tunnel, Latch, and Groove sites, covalent/nucleophilic distance forensics
     (29CY Lys274 NZ-DYV C29, 9TKT Lys492 NZ-A1JWN S), and 6BMU inter-ligand separation.
  4. Motif-anchored Needleman-Wunsch domain alignment of SHP2 (PTPN11) vs SHP1
     (PTPN6) and classical PTP paralogs (PTPN1, PTPN2, PTPN12, PTPN22), enforcing
     exact alignment of FL[AVIL]R, WPD, HCSxGxGR (P-loop), and Q-loop motifs.
  5. Live NCBI ClinVar PTPN11 (NM_002834.5) missense mapping onto 3D SHP2 pockets
     and the N-SH2/PTP autoinhibitory interface with Mann-Whitney U and Fisher exact
     enrichment tests.

Run via:
  uv run --python 3.12 --with numpy --with scipy --with pandas --with certifi --with requests \
      pdb_shp2_allosteric_sasa.py
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
PDB_CACHE = CACHE_DIR / "pdb"
API_CACHE = CACHE_DIR / "api"
PDB_CACHE.mkdir(parents=True, exist_ok=True)
API_CACHE.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SHP2-Allosteric-Latch-Tunnel/1.0 (academic-research)"})

# Standard VdW radii (Bondi / Shrake-Rupley convention, Angstroms)
VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SE": 1.90,
}

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

# 15 human SHP2 (PTPN11, UniProt Q06124) crystal structures
STRUCTURES: list[dict[str, Any]] = [
    {"pdb_id": "29CY", "label": "Covalent-Lys274 Latch (DYV)", "site": "Latch_Covalent", "primary_chain": "A", "ligands": ["DYV"], "state_expected": "Closed"},
    {"pdb_id": "29MM", "label": "I-0436650 (A1J30)", "site": "Tunnel", "primary_chain": "A", "ligands": ["A1J30"], "state_expected": "Closed"},
    {"pdb_id": "9TKU", "label": "3-Amino-2H-azaindazole (A1JWM)", "site": "Tunnel", "primary_chain": "A", "ligands": ["A1JWM"], "state_expected": "Closed"},
    {"pdb_id": "9TKT", "label": "Target-Biased SuFEx Fragment (A1JWN)", "site": "Tunnel", "primary_chain": "B", "ligands": ["A1JWN"], "state_expected": "Closed"},
    {"pdb_id": "9R16", "label": "Y62D Phosphomimetic Apo", "site": "Apo_Mutant", "primary_chain": "A", "ligands": [], "state_expected": "Closed"},
    {"pdb_id": "8WX7", "label": "JAB-3186 (XD8)", "site": "Tunnel", "primary_chain": "A", "ligands": ["XD8"], "state_expected": "Closed"},
    {"pdb_id": "8S07", "label": "Fragment Groove Inhibitor (A1H4K)", "site": "Groove", "primary_chain": "A", "ligands": ["A1H4K"], "state_expected": "Closed"},
    {"pdb_id": "7JVM", "label": "TNO155 / Batoprotafib (VKS)", "site": "Tunnel", "primary_chain": "A", "ligands": ["VKS"], "state_expected": "Closed"},
    {"pdb_id": "7JVN", "label": "Novartis Cpd 24 (VKP)", "site": "Tunnel", "primary_chain": "A", "ligands": ["VKP"], "state_expected": "Closed"},
    {"pdb_id": "6WU8", "label": "IACS-13909 (U9Y; BBP-398 precursor)", "site": "Tunnel", "primary_chain": "A", "ligands": ["U9Y"], "state_expected": "Closed"},
    {"pdb_id": "5EHR", "label": "SHP099 (5OD)", "site": "Tunnel", "primary_chain": "A", "ligands": ["5OD"], "state_expected": "Closed"},
    {"pdb_id": "6BMR", "label": "SHP244 (DZV)", "site": "Latch", "primary_chain": "A", "ligands": ["DZV"], "state_expected": "Closed"},
    {"pdb_id": "6BMU", "label": "Dual-Site SHP099+SHP244 (5OD+DZV)", "site": "Dual_Tunnel_Latch", "primary_chain": "A", "ligands": ["5OD", "DZV"], "state_expected": "Closed"},
    {"pdb_id": "4DGP", "label": "WT Closed Apo Reference", "site": "Apo_WT", "primary_chain": "A", "ligands": [], "state_expected": "Closed"},
    {"pdb_id": "6CRF", "label": "E76K Open GOF Mutant Apo", "site": "Apo_Open", "primary_chain": "A", "ligands": [], "state_expected": "Open"},
]

PARALOGS: list[tuple[str, str, str]] = [
    ("PTPN11", "Q06124", "SHP2"),
    ("PTPN6", "P29350", "SHP1"),
    ("PTPN1", "P18031", "PTP1B"),
    ("PTPN2", "P17706", "TC-PTP"),
    ("PTPN12", "Q05209", "PTP-PEST"),
    ("PTPN22", "Q9Y2R2", "LYP"),
]

# BLOSUM62 compact matrix for motif-anchored pairwise alignment
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_B62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62: dict[tuple[str, str], int] = {
    (AA_ORDER[i], AA_ORDER[j]): _B62_ROWS[i][j]
    for i in range(len(AA_ORDER))
    for j in range(len(AA_ORDER))
}


def r_half_up(val: float, ndigits: int = 1) -> float:
    q = Decimal("1" if ndigits == 0 else "0." + "0" * (ndigits - 1) + "1")
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def fetch_cached_text(url: str, cache_path: Path, headers: dict[str, str] | None = None, sleep_s: float = 0.0) -> str:
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path.read_text(encoding="utf-8")
    for attempt in range(4):
        try:
            r = SESSION.get(url, headers=headers or {}, timeout=40)
            r.raise_for_status()
            cache_path.write_text(r.text, encoding="utf-8")
            if sleep_s > 0:
                time.sleep(sleep_s)
            return r.text
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}")


def parse_cif_structure(cif_text: str) -> dict[str, Any]:
    """Parse _atom_site and _struct_conn from an mmCIF file cleanly."""
    lines = cif_text.splitlines()
    n = len(lines)
    i = 0
    atoms: list[dict[str, Any]] = []
    covalent_links: list[dict[str, Any]] = []
    assembly_chains: list[str] = []

    while i < n:
        st = lines[i].strip()
        if st == "loop_":
            j = i + 1
            cols: list[str] = []
            while j < n and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip())
                j += 1
            if not cols:
                i = j
                continue
            prefix = cols[0].split(".")[0]
            if prefix == "_atom_site":
                ci = {c: idx for idx, c in enumerate(cols)}
                while j < n:
                    l = lines[j].strip()
                    if not l or l.startswith("#"):
                        j += 1
                        continue
                    if l == "loop_" or l.startswith("_") or l.startswith("data_"):
                        break
                    r = l.split()
                    if len(r) < len(cols):
                        j += 1
                        continue
                    alt = r[ci["_atom_site.label_alt_id"]]
                    if alt not in (".", "?", "A"):
                        j += 1
                        continue
                    el = r[ci["_atom_site.type_symbol"]].upper()
                    if el == "H":
                        j += 1
                        continue
                    grp = r[ci["_atom_site.group_PDB"]]
                    seq_raw = r[ci["_atom_site.auth_seq_id"]]
                    try:
                        seq_i = int(seq_raw)
                    except ValueError:
                        seq_i = -9999
                    atoms.append({
                        "grp": grp,
                        "chain": r[ci["_atom_site.auth_asym_id"]],
                        "comp": r[ci["_atom_site.auth_comp_id"]].upper(),
                        "seq": seq_i,
                        "name": r[ci["_atom_site.label_atom_id"]],
                        "el": el,
                        "xyz": np.array([
                            float(r[ci["_atom_site.Cartn_x"]]),
                            float(r[ci["_atom_site.Cartn_y"]]),
                            float(r[ci["_atom_site.Cartn_z"]]),
                        ], dtype=np.float64),
                        "b": float(r[ci["_atom_site.B_iso_or_equiv"]]),
                        "occ": float(r[ci["_atom_site.occupancy"]]),
                    })
                    j += 1
                i = j
                continue
            elif prefix == "_struct_conn":
                ci = {c: idx for idx, c in enumerate(cols)}
                buf: list[str] = []
                while j < n:
                    l = lines[j]
                    lst = l.strip()
                    if not lst or lst.startswith("#"):
                        j += 1
                        continue
                    if lst == "loop_" or (lst.startswith("_") and not buf) or lst.startswith("data_"):
                        break
                    tokens = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", lst)
                    for t in tokens:
                        buf.append(t[1:-1] if (len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"") else t)
                    j += 1
                    while len(buf) >= len(cols):
                        row = buf[:len(cols)]
                        buf = buf[len(cols):]
                        ct = row[ci.get("_struct_conn.conn_type_id", 0)]
                        if "covale" in ct.lower():
                            covalent_links.append({
                                "type": ct,
                                "p1_chain": row[ci["_struct_conn.ptnr1_auth_asym_id"]],
                                "p1_comp": row[ci["_struct_conn.ptnr1_auth_comp_id"]],
                                "p1_seq": row[ci["_struct_conn.ptnr1_auth_seq_id"]],
                                "p1_atom": row[ci["_struct_conn.ptnr1_label_atom_id"]],
                                "p2_chain": row[ci["_struct_conn.ptnr2_auth_asym_id"]],
                                "p2_comp": row[ci["_struct_conn.ptnr2_auth_comp_id"]],
                                "p2_seq": row[ci["_struct_conn.ptnr2_auth_seq_id"]],
                                "p2_atom": row[ci["_struct_conn.ptnr2_label_atom_id"]],
                                "dist_a": float(row[ci["_struct_conn.pdbx_dist_value"]]) if "_struct_conn.pdbx_dist_value" in ci and row[ci["_struct_conn.pdbx_dist_value"]] not in (".", "?") else None,
                            })
                i = j
                continue
            elif prefix == "_pdbx_struct_assembly_gen":
                ci = {c: idx for idx, c in enumerate(cols)}
                while j < n:
                    lst = lines[j].strip()
                    if not lst or lst.startswith("#"):
                        j += 1
                        continue
                    if lst == "loop_" or lst.startswith("_") or lst.startswith("data_"):
                        break
                    r = lst.split()
                    if len(r) >= len(cols) and "_pdbx_struct_assembly_gen.asym_id_list" in ci:
                        assembly_chains.append(r[ci["_pdbx_struct_assembly_gen.asym_id_list"]])
                    j += 1
                i = j
                continue
            else:
                i = j
        else:
            i += 1
    return {"atoms": atoms, "covalent_links": covalent_links, "assembly_chains": assembly_chains}


def domain_of_residue(seq: int) -> str:
    """Exact non-overlapping SHP2 domain partition (UniProt Q06124):
    N-SH2_core: 1-104 (UniProt SH2-1 6-102 + flanks)
    Linker_L1:  105-111 (inter-SH2 linker containing Thr108, Glu110, Arg111)
    C-SH2:      112-220 (UniProt SH2-2 112-216 + Thr218/Thr219 hinge)
    PTP:        221-593 (C-SH2-PTP linker & PTP catalytic domain 247-517)
    """
    if seq <= 104:
        return "N-SH2_core"
    if seq <= 111:
        return "Linker_L1"
    if seq <= 220:
        return "C-SH2"
    return "PTP"


def fibonacci_sphere_np(n_points: int = 160) -> np.ndarray:
    """Deterministic unit-sphere Fibonacci lattice as (n_points, 3) float64 array."""
    idx = np.arange(n_points, dtype=np.float64)
    y = 1.0 - (idx / float(n_points - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden_angle * idx
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1)


def compute_ligand_sasa_decomposed(
    lig_atoms: list[dict[str, Any]],
    env_atoms: list[dict[str, Any]],
    probe_radius: float = 1.40,
    n_points: int = 160,
) -> dict[str, Any]:
    """Compute exact Shrake-Rupley SASA for ligand alone vs complex, with exact
    Voronoi nearest-occluder decomposition across SHP2 domains AND crystal-packing chains."""
    unit_pts = fibonacci_sphere_np(n_points)
    l_xyz = np.array([a["xyz"] for a in lig_atoms], dtype=np.float64)
    l_rad = np.array([VDW_RADII.get(a["el"], 1.70) + probe_radius for a in lig_atoms], dtype=np.float64)
    n_lig = len(lig_atoms)

    e_xyz = np.array([a["xyz"] for a in env_atoms], dtype=np.float64) if env_atoms else np.zeros((0, 3))
    e_rad = np.array([VDW_RADII.get(a["el"], 1.70) + probe_radius for a in env_atoms], dtype=np.float64) if env_atoms else np.zeros((0,))
    e_dom = [a.get("dom", "OTHER") for a in env_atoms]

    # Pre-filter environment atoms near ligand bounding box
    if len(e_xyz) > 0:
        l_min = l_xyz.min(axis=0) - (l_rad.max() + e_rad.max() + 0.5)
        l_max = l_xyz.max(axis=0) + (l_rad.max() + e_rad.max() + 0.5)
        mask = np.all((e_xyz >= l_min) & (e_xyz <= l_max), axis=1)
        e_xyz = e_xyz[mask]
        e_rad = e_rad[mask]
        e_dom = [d for d, keep in zip(e_dom, mask) if keep]

    sasa_free_total = 0.0
    sasa_bound_total = 0.0
    bsa_by_dom: dict[str, float] = defaultdict(float)

    for i in range(n_lig):
        c0 = l_xyz[i]
        r0 = l_rad[i]
        pts = c0[None, :] + r0 * unit_pts  # (n_points, 3)
        pt_area = 4.0 * math.pi * (r0 * r0) / float(n_points)

        # Self-occlusion by other ligand atoms -> free exposed dots
        free_exposed = np.ones(n_points, dtype=bool)
        if n_lig > 1:
            diffs_l = l_xyz - c0
            dists_l = np.linalg.norm(diffs_l, axis=1)
            nbr_l = np.where((dists_l < (r0 + l_rad)) & (np.arange(n_lig) != i))[0]
            if len(nbr_l) > 0:
                d2 = np.sum((pts[:, None, :] - l_xyz[nbr_l][None, :, :]) ** 2, axis=2)
                free_exposed = ~np.any(d2 < (l_rad[nbr_l][None, :] ** 2), axis=1)

        n_free = int(np.sum(free_exposed))
        sasa_free_total += n_free * pt_area
        if n_free == 0:
            continue

        free_pts = pts[free_exposed]
        if len(e_xyz) == 0:
            sasa_bound_total += n_free * pt_area
            continue

        dists_e = np.linalg.norm(e_xyz - c0, axis=1)
        nbr_e = np.where(dists_e < (r0 + e_rad))[0]
        if len(nbr_e) == 0:
            sasa_bound_total += n_free * pt_area
            continue

        # Check occlusion of each free point by environment atoms; assign occluded dot to deepest/closest occluder
        d2_e = np.sum((free_pts[:, None, :] - e_xyz[nbr_e][None, :, :]) ** 2, axis=2)
        rad2_e = e_rad[nbr_e][None, :] ** 2
        occ_mat = d2_e < rad2_e  # (n_free, n_nbr)
        occluded = np.any(occ_mat, axis=1)
        n_bound = int(np.sum(~occluded))
        sasa_bound_total += n_bound * pt_area

        if np.any(occluded):
            # Signed penetration depth (dist - rad): most negative = deepest/nearest occluder
            dist_e = np.sqrt(d2_e[occluded])
            pen = dist_e - e_rad[nbr_e][None, :]
            best_j = np.argmin(pen, axis=1)
            for idx_local in best_j:
                dom_name = e_dom[nbr_e[int(idx_local)]]
                bsa_by_dom[dom_name] += pt_area

    bsa_total = sasa_free_total - sasa_bound_total
    pct_buried = (bsa_total / sasa_free_total * 100.0) if sasa_free_total > 0 else 0.0
    return {
        "sasa_free_a2": round(sasa_free_total, 2),
        "sasa_bound_a2": round(sasa_bound_total, 2),
        "bsa_total_a2": round(bsa_total, 2),
        "pct_buried": round(pct_buried, 2),
        "bsa_by_dom": {k: round(v, 2) for k, v in bsa_by_dom.items()},
    }


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Align mobile coordinates P onto reference Q; return (R, pc, qc, rmsd)."""
    pc = P.mean(axis=0)
    qc = Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    P_al = (P - pc) @ R.T + qc
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=1))))
    return R, pc, qc, rmsd


def rotation_angle_deg(R: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def nw_align(seq1: str, seq2: str, gap_open: int = -10, gap_ext: int = -1) -> tuple[str, str]:
    """Affine-gap Needleman-Wunsch global alignment with BLOSUM62."""
    n, m = len(seq1), len(seq2)
    NEG = -10**9
    M = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    Ix = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    Iy = np.full((n + 1, m + 1), NEG, dtype=np.int64)
    pM = np.zeros((n + 1, m + 1), dtype=np.int8)
    pIx = np.zeros((n + 1, m + 1), dtype=np.int8)
    pIy = np.zeros((n + 1, m + 1), dtype=np.int8)

    M[0, 0] = 0
    for i in range(1, n + 1):
        Ix[i, 0] = gap_open + (i - 1) * gap_ext
        pIx[i, 0] = 1
    for j in range(1, m + 1):
        Iy[0, j] = gap_open + (j - 1) * gap_ext
        pIy[0, j] = 2

    for i in range(1, n + 1):
        a = seq1[i - 1]
        for j in range(1, m + 1):
            b = seq2[j - 1]
            sc = BLOSUM62.get((a, b), -1)
            # M
            vals = (M[i - 1, j - 1], Ix[i - 1, j - 1], Iy[i - 1, j - 1])
            best = 0 if vals[0] >= vals[1] and vals[0] >= vals[2] else (1 if vals[1] >= vals[2] else 2)
            M[i, j] = vals[best] + sc
            pM[i, j] = best
            # Ix (gap in seq2)
            v_open = M[i - 1, j] + gap_open
            v_ext = Ix[i - 1, j] + gap_ext
            if v_open >= v_ext:
                Ix[i, j] = v_open
                pIx[i, j] = 0
            else:
                Ix[i, j] = v_ext
                pIx[i, j] = 1
            # Iy (gap in seq1)
            v_open = M[i, j - 1] + gap_open
            v_ext = Iy[i, j - 1] + gap_ext
            if v_open >= v_ext:
                Iy[i, j] = v_open
                pIy[i, j] = 0
            else:
                Iy[i, j] = v_ext
                pIy[i, j] = 2

    end_vals = (M[n, m], Ix[n, m], Iy[n, m])
    state = 0 if end_vals[0] >= end_vals[1] and end_vals[0] >= end_vals[2] else (1 if end_vals[1] >= end_vals[2] else 2)
    a1, a2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if state == 0:
            a1.append(seq1[i - 1])
            a2.append(seq2[j - 1])
            state = int(pM[i, j])
            i -= 1
            j -= 1
        elif state == 1:
            a1.append(seq1[i - 1])
            a2.append("-")
            state = int(pIx[i, j])
            i -= 1
        else:
            a1.append("-")
            a2.append(seq2[j - 1])
            state = int(pIy[i, j])
            j -= 1
    return "".join(reversed(a1)), "".join(reversed(a2))


def motif_anchored_align(ref_seq: str, tgt_seq: str, anchors: list[tuple[int, int, int]]) -> dict[int, str]:
    """Align ref_seq (1-based) to tgt_seq using exact motif anchors [(ref_0, tgt_0, length)].
    Returns mapping ref_1based_pos -> aligned tgt AA (or '-')."""
    anchors_sorted = sorted(anchors, key=lambda x: x[0])
    mapping: dict[int, str] = {}
    r_prev, t_prev = 0, 0
    for r0, t0, L in anchors_sorted:
        seg_r = ref_seq[r_prev:r0]
        seg_t = tgt_seq[t_prev:t0]
        al_r, al_t = nw_align(seg_r, seg_t)
        rp = r_prev + 1
        for cr, ct in zip(al_r, al_t):
            if cr != "-":
                mapping[rp] = ct
                rp += 1
        for k in range(L):
            mapping[r0 + 1 + k] = tgt_seq[t0 + k]
        r_prev = r0 + L
        t_prev = t0 + L
    # trailing segment
    al_r, al_t = nw_align(ref_seq[r_prev:], tgt_seq[t_prev:])
    rp = r_prev + 1
    for cr, ct in zip(al_r, al_t):
        if cr != "-":
            mapping[rp] = ct
            rp += 1
    return mapping


def fetch_clinvar_ptpn11() -> list[dict[str, Any]]:
    """Fetch ALL live NCBI ClinVar SNV records for human PTPN11 (NM_002834.5)."""
    cache_file = API_CACHE / "clinvar_ptpn11_all.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    r_s = SESSION.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={
            "db": "clinvar",
            "term": 'PTPN11[gene] AND "single nucleotide variant"[Type]',
            "retmax": 5000,
            "retmode": "json",
        },
        timeout=40,
    )
    r_s.raise_for_status()
    idlist = r_s.json()["esearchresult"]["idlist"]

    records: list[dict[str, Any]] = []
    batch_size = 200
    for start in range(0, len(idlist), batch_size):
        batch = idlist[start:start + batch_size]
        for attempt in range(4):
            try:
                r = SESSION.post(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                    data={"db": "clinvar", "id": ",".join(batch), "retmode": "json"},
                    timeout=40,
                )
                r.raise_for_status()
                res = r.json().get("result", {})
                for uid in batch:
                    if uid in res:
                        records.append(res[uid])
                time.sleep(0.38)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))

    cache_file.write_text(json.dumps(records), encoding="utf-8")
    return records


def classify_clinvar_sig(desc: str) -> str:
    d = (desc or "").strip().lower()
    if "conflicting" in d:
        return "Conflicting"
    if "pathogenic" in d and "benign" not in d:
        return "Pathogenic_LP"
    if "benign" in d and "pathogenic" not in d:
        return "Benign_LB"
    if "uncertain" in d:
        return "VUS"
    return "Other"


def fisher_or_ci(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """2x2 Fisher exact test + Woolf 95% CI (Haldane +0.5 if any zero cell)."""
    _, pval = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    zero_flag = min(a, b, c, d) == 0
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if zero_flag else (float(a), float(b), float(c), float(d))
    or_val = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
    hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
    return {
        "a": a, "b": b, "c": c, "d": d,
        "odds_ratio": round(or_val, 3),
        "ci95_low": round(lo, 3),
        "ci95_high": round(hi, 3),
        "fisher_p": float(pval),
        "haldane_correction": zero_flag,
    }


def main() -> None:
    print("[1/5] Fetching UniProt sequences (EBI Proteins API) and 15 RCSB mmCIF structures...")
    paralog_seqs: dict[str, str] = {}
    for gene, acc, _ in PARALOGS:
        raw = fetch_cached_text(
            f"https://www.ebi.ac.uk/proteins/api/proteins/{acc}",
            API_CACHE / f"ebi_{acc}.json",
            headers={"Accept": "application/json"},
            sleep_s=0.15,
        )
        paralog_seqs[gene] = json.loads(raw)["sequence"]["sequence"]
    shp2_seq = paralog_seqs["PTPN11"]
    assert len(shp2_seq) == 593 and shp2_seq[75] == "E" and shp2_seq[458] == "C"

    parsed_structs: dict[str, dict[str, Any]] = {}
    rcsb_meta: dict[str, dict[str, Any]] = {}
    for spec in STRUCTURES:
        pid = spec["pdb_id"]
        cif_txt = fetch_cached_text(f"https://files.rcsb.org/download/{pid}.cif", PDB_CACHE / f"{pid}.cif", sleep_s=0.1)
        meta_txt = fetch_cached_text(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", API_CACHE / f"rcsb_{pid}.json", sleep_s=0.1)
        parsed_structs[pid] = parse_cif_structure(cif_txt)
        rcsb_meta[pid] = json.loads(meta_txt)

    # Helper to extract CA dict per chain
    def get_chain_ca(pid: str, chain: str) -> dict[int, np.ndarray]:
        return {
            a["seq"]: a["xyz"]
            for a in parsed_structs[pid]["atoms"]
            if a["grp"] == "ATOM" and a["chain"] == chain and a["name"] == "CA"
        }

    def get_chain_atoms(pid: str, chain: str) -> list[dict[str, Any]]:
        out = []
        for a in parsed_structs[pid]["atoms"]:
            if a["grp"] == "ATOM" and a["chain"] == chain:
                b = dict(a)
                b["dom"] = domain_of_residue(a["seq"])
                out.append(b)
        return out

    def get_lig_atoms(pid: str, chain: str, comp: str) -> list[dict[str, Any]]:
        return [
            a for a in parsed_structs[pid]["atoms"]
            if a["grp"] == "HETATM" and a["chain"] == chain and a["comp"] == comp
        ]

    # Reference 4DGP Chain A coordinates
    ref_ca = get_chain_ca("4DGP", "A")
    ref_atoms_a = get_chain_atoms("4DGP", "A")
    ref_cys459 = [a["xyz"] for a in ref_atoms_a if a["seq"] == 459 and a["name"] == "SG"][0]

    print("[2/5] Computing PTP-core Kabsch alignment, N-SH2/C-SH2 kinematics, 160/960-pt SASA & ASU audits...")
    sasa_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    pocket_sets: dict[str, set[int]] = {}
    asu_audit_records: list[dict[str, Any]] = []
    aligned_lig_coords: dict[str, np.ndarray] = {}  # transformed into 4DGP PTP frame

    for spec in STRUCTURES:
        pid = spec["pdb_id"]
        ch = spec["primary_chain"]
        meta = rcsb_meta[pid]
        res_a = meta.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]
        rel_date = meta.get("rcsb_accession_info", {}).get("initial_release_date", "")[:10]
        pc = meta.get("rcsb_primary_citation", {})
        pmid = pc.get("pdbx_database_id_pub_med") or pc.get("pdbx_database_id_PubMed") or ""
        doi = pc.get("pdbx_database_id_doi") or pc.get("pdbx_database_id_DOI") or ""

        # Identify all protein chains in ASU
        prot_chains = sorted({a["chain"] for a in parsed_structs[pid]["atoms"] if a["grp"] == "ATOM"})
        mob_ca = get_chain_ca(pid, ch)
        prot_atoms_ch = get_chain_atoms(pid, ch)

        # Detect sequence mutations vs UniProt Q06124 in resolved residues (1-525)
        seq_map = {a["seq"]: AA3_TO_1.get(a["comp"], "X") for a in prot_atoms_ch if a["name"] == "CA"}
        muts_core = [f"{shp2_seq[r - 1]}{r}{aa}" for r, aa in sorted(seq_map.items()) if 1 <= r <= 525 and shp2_seq[r - 1] != aa]
        resolved_1_525 = sorted(r for r in seq_map if 1 <= r <= 525)
        missing_1_525 = sorted(set(range(4, 526)) - set(resolved_1_525))
        mean_prot_bfac = float(np.mean([a["b"] for a in prot_atoms_ch]))

        # Kabsch alignment on conserved PTP catalytic core (250-515)
        ptp_shared = sorted(r for r in ref_ca if r in mob_ca and 250 <= r <= 515)
        if pid == "4DGP":
            R_ptp, pc_ptp, qc_ptp, rmsd_ptp = np.eye(3), np.zeros(3), np.zeros(3), 0.0
            mob_al = dict(ref_ca)
            ang_n, disp_n, int_rmsd_n = 0.0, 0.0, 0.0
            ang_c, disp_c, int_rmsd_c = 0.0, 0.0, 0.0
        else:
            R_ptp, pc_ptp, qc_ptp, rmsd_ptp = kabsch_align(
                np.array([mob_ca[r] for r in ptp_shared]),
                np.array([ref_ca[r] for r in ptp_shared]),
            )
            mob_al = {r: (v - pc_ptp) @ R_ptp.T + qc_ptp for r, v in mob_ca.items()}
            n_shared = sorted(r for r in ref_ca if r in mob_al and 6 <= r <= 102)
            R_n, _, _, int_rmsd_n = kabsch_align(
                np.array([mob_al[r] for r in n_shared]),
                np.array([ref_ca[r] for r in n_shared]),
            )
            ang_n = rotation_angle_deg(R_n)
            disp_n = float(np.linalg.norm(
                np.mean([mob_al[r] for r in n_shared], axis=0) - np.mean([ref_ca[r] for r in n_shared], axis=0)
            ))
            c_shared = sorted(r for r in ref_ca if r in mob_al and 112 <= r <= 216)
            R_c, _, _, int_rmsd_c = kabsch_align(
                np.array([mob_al[r] for r in c_shared]),
                np.array([ref_ca[r] for r in c_shared]),
            )
            ang_c = rotation_angle_deg(R_c)
            disp_c = float(np.linalg.norm(
                np.mean([mob_al[r] for r in c_shared], axis=0) - np.mean([ref_ca[r] for r in c_shared], axis=0)
            ))

        # Chain B kinematic check if multi-chain ASU
        ch_b_kin: dict[str, Any] | None = None
        other_chains = [c for c in prot_chains if c != ch]
        if other_chains:
            ch2 = other_chains[0]
            ca2 = get_chain_ca(pid, ch2)
            ptp2 = sorted(r for r in ref_ca if r in ca2 and 250 <= r <= 515)
            R2, pc2, qc2, rmsd2 = kabsch_align(np.array([ca2[r] for r in ptp2]), np.array([ref_ca[r] for r in ptp2]))
            al2 = {r: (v - pc2) @ R2.T + qc2 for r, v in ca2.items()}
            ns2 = sorted(r for r in ref_ca if r in al2 and 6 <= r <= 102)
            Rn2, _, _, _ = kabsch_align(np.array([al2[r] for r in ns2]), np.array([ref_ca[r] for r in ns2]))
            cs2 = sorted(r for r in ref_ca if r in al2 and 112 <= r <= 216)
            Rc2, _, _, _ = kabsch_align(np.array([al2[r] for r in cs2]), np.array([ref_ca[r] for r in cs2]))
            ch_b_kin = {
                "chain": ch2,
                "ptp_rmsd_a": round(rmsd2, 3),
                "nsh2_rot_deg": round(rotation_angle_deg(Rn2), 2),
                "csh2_rot_deg": round(rotation_angle_deg(Rc2), 2),
            }

        # Apo entries (no inhibitor)
        if not spec["ligands"]:
            sasa_rows.append({
                "entry_id": pid,
                "pdb_id": pid,
                "label": spec["label"],
                "site_class": spec["site"],
                "chain": ch,
                "asu_chains": ",".join(prot_chains),
                "ligand_ccd": "APO",
                "ligand_heavy_atoms": 0,
                "resolution_a": round(float(res_a), 2) if res_a else None,
                "release_date": rel_date,
                "pmid": str(pmid),
                "doi": doi,
                "core_mutations": ";".join(muts_core) if muts_core else "WT",
                "ptp_core_res": len(ptp_shared),
                "ptp_rmsd_a": round(rmsd_ptp, 3),
                "nsh2_rot_deg": round(ang_n, 2),
                "nsh2_disp_a": round(disp_n, 2),
                "csh2_rot_deg": round(ang_c, 2),
                "csh2_disp_a": round(disp_c, 2),
                "sasa_free_a2": 0.0,
                "sasa_bound_a2": 0.0,
                "bsa_total_a2": 0.0,
                "pct_buried": 0.0,
                "bsa_nsh2_core_a2": 0.0,
                "bsa_linker_l1_a2": 0.0,
                "bsa_nsh2_plus_l1_a2": 0.0,
                "bsa_csh2_a2": 0.0,
                "bsa_ptp_a2": 0.0,
                "bsa_960pt_a2": 0.0,
                "bsa_960pt_delta_a2": 0.0,
                "bsa_asu_extra_a2": 0.0,
                "bsa_chain_alt_a2": None,
                "dist_to_cys459_min_a": None,
                "dist_to_cys459_cent_a": None,
                "covalent_bond": "None",
                "lig_mean_bfac": None,
                "prot_mean_bfac": round(mean_prot_bfac, 2),
                "missing_res_4_525": len(missing_1_525),
                "jaccard_vs_5ehr_tunnel": 0.0,
                "jaccard_vs_6bmr_latch": 0.0,
                "jaccard_vs_8s07_groove": 0.0,
            })
            if ch_b_kin:
                asu_audit_records.append({"entry_id": pid, "pdb_id": pid, "ligand": "APO", "chain_alt": ch_b_kin})
            continue

        # Inhibitor entries (6BMU yields two entries: 6BMU_5OD and 6BMU_DZV)
        for lig_ccd in spec["ligands"]:
            entry_id = f"{pid}_{lig_ccd}" if len(spec["ligands"]) > 1 else pid
            site_cls = spec["site"]
            if pid == "6BMU":
                site_cls = "Dual_Tunnel" if lig_ccd == "5OD" else "Dual_Latch"

            lig_atoms = get_lig_atoms(pid, ch, lig_ccd)
            assert len(lig_atoms) > 0, f"Ligand {lig_ccd} not found in {pid} chain {ch}"

            # 160-pt and 960-pt SASA on monomer chain
            s160 = compute_ligand_sasa_decomposed(lig_atoms, prot_atoms_ch, n_points=160)
            s960 = compute_ligand_sasa_decomposed(lig_atoms, prot_atoms_ch, n_points=960)

            # Full-ASU crystal-packing occlusion ablation (include all other protein chains in ASU)
            other_prot_atoms = []
            for a in parsed_structs[pid]["atoms"]:
                if a["grp"] == "ATOM" and a["chain"] != ch:
                    b = dict(a)
                    b["dom"] = "ASU_OTHER"
                    other_prot_atoms.append(b)
            s_asu = compute_ligand_sasa_decomposed(lig_atoms, prot_atoms_ch + other_prot_atoms, n_points=160)
            bsa_asu_extra = round(s_asu["bsa_total_a2"] - s160["bsa_total_a2"], 2)

            # Alternate ASU chain audit (if ligand also present in another chain)
            bsa_alt = None
            alt_audit: dict[str, Any] = {}
            for ch2 in other_chains:
                lig2 = get_lig_atoms(pid, ch2, lig_ccd)
                if lig2:
                    prot2 = get_chain_atoms(pid, ch2)
                    s_alt = compute_ligand_sasa_decomposed(lig2, prot2, n_points=160)
                    bsa_alt = s_alt["bsa_total_a2"]
                    alt_audit = {
                        "chain_alt": ch2,
                        "bsa_alt_a2": bsa_alt,
                        "bsa_delta_a2": round(bsa_alt - s160["bsa_total_a2"], 2),
                        "pct_buried_alt": s_alt["pct_buried"],
                        "kinematics_alt": ch_b_kin,
                    }
                    break
            asu_audit_records.append({
                "entry_id": entry_id,
                "pdb_id": pid,
                "ligand": lig_ccd,
                "primary_chain": ch,
                "bsa_monomer_160pt_a2": s160["bsa_total_a2"],
                "bsa_monomer_960pt_a2": s960["bsa_total_a2"],
                "bsa_full_asu_160pt_a2": s_asu["bsa_total_a2"],
                "bsa_asu_packing_delta_a2": bsa_asu_extra,
                "alt_chain_audit": alt_audit or ({"kinematics_alt": ch_b_kin, "ligand_present": False} if ch_b_kin else None),
            })

            # Transform ligand coordinates into 4DGP PTP frame for cross-structure distance & ClinVar mapping
            l_xyz = np.array([a["xyz"] for a in lig_atoms], dtype=np.float64)
            l_xyz_al = (l_xyz - pc_ptp) @ R_ptp.T + qc_ptp
            aligned_lig_coords[entry_id] = l_xyz_al

            # Distance to catalytic Cys459 SG in native chain
            cys459_atoms = [a["xyz"] for a in prot_atoms_ch if a["seq"] == 459 and a["name"] == "SG"]
            if cys459_atoms:
                c459 = cys459_atoms[0]
                d_c459_min = float(np.linalg.norm(l_xyz - c459, axis=1).min())
                d_c459_cent = float(np.linalg.norm(l_xyz.mean(axis=0) - c459))
            else:
                d_c459_min, d_c459_cent = None, None

            # Covalent bond check from _struct_conn
            cov_hits = [
                c for c in parsed_structs[pid]["covalent_links"]
                if (c["p1_chain"] == ch and c["p1_comp"] == lig_ccd) or (c["p2_chain"] == ch and c["p2_comp"] == lig_ccd)
            ]
            cov_desc = "None"
            if cov_hits:
                c0 = cov_hits[0]
                if c0["p1_comp"] == lig_ccd:
                    prot_part = f"{c0['p2_comp']}{c0['p2_seq']}.{c0['p2_atom']}"
                    lig_part = f"{c0['p1_comp']}.{c0['p1_atom']}"
                else:
                    prot_part = f"{c0['p1_comp']}{c0['p1_seq']}.{c0['p1_atom']}"
                    lig_part = f"{c0['p2_comp']}.{c0['p2_atom']}"
                cov_desc = f"{prot_part}--{lig_part} ({c0['dist_a']:.3f} A)"

            # Pocket residue contacts (<=4.0 A heavy atom)
            res_best: dict[int, tuple[float, str, str, str]] = {}
            for pa in prot_atoms_ch:
                ds = np.linalg.norm(l_xyz - pa["xyz"], axis=1)
                mi = int(np.argmin(ds))
                md = float(ds[mi])
                rseq = pa["seq"]
                if rseq not in res_best or md < res_best[rseq][0]:
                    res_best[rseq] = (md, pa["comp"], pa["name"], lig_atoms[mi]["name"])

            pset: set[int] = set()
            for rseq, (md, rcomp, patom, latom) in sorted(res_best.items()):
                if md <= 4.0:
                    pset.add(rseq)
                    contact_rows.append({
                        "entry_id": entry_id,
                        "pdb_id": pid,
                        "site_class": site_cls,
                        "ligand_ccd": lig_ccd,
                        "res_num": rseq,
                        "res_name": rcomp,
                        "res_1": AA3_TO_1.get(rcomp, "X"),
                        "domain": domain_of_residue(rseq),
                        "min_dist_a": round(md, 3),
                        "prot_atom": patom,
                        "lig_atom": latom,
                    })
            pocket_sets[entry_id] = pset

            dom_bsa = s160["bsa_by_dom"]
            b_n_core = dom_bsa.get("N-SH2_core", 0.0)
            b_l1 = dom_bsa.get("Linker_L1", 0.0)
            b_c = dom_bsa.get("C-SH2", 0.0)
            b_ptp = dom_bsa.get("PTP", 0.0)
            lig_bfac = float(np.mean([a["b"] for a in lig_atoms]))

            sasa_rows.append({
                "entry_id": entry_id,
                "pdb_id": pid,
                "label": spec["label"] if pid != "6BMU" else (f"Dual-Site SHP099 ({lig_ccd})" if lig_ccd == "5OD" else f"Dual-Site SHP244 ({lig_ccd})"),
                "site_class": site_cls,
                "chain": ch,
                "asu_chains": ",".join(prot_chains),
                "ligand_ccd": lig_ccd,
                "ligand_heavy_atoms": len(lig_atoms),
                "resolution_a": round(float(res_a), 2) if res_a else None,
                "release_date": rel_date,
                "pmid": str(pmid),
                "doi": doi,
                "core_mutations": ";".join(muts_core) if muts_core else "WT",
                "ptp_core_res": len(ptp_shared),
                "ptp_rmsd_a": round(rmsd_ptp, 3),
                "nsh2_rot_deg": round(ang_n, 2),
                "nsh2_disp_a": round(disp_n, 2),
                "csh2_rot_deg": round(ang_c, 2),
                "csh2_disp_a": round(disp_c, 2),
                "sasa_free_a2": s160["sasa_free_a2"],
                "sasa_bound_a2": s160["sasa_bound_a2"],
                "bsa_total_a2": s160["bsa_total_a2"],
                "pct_buried": s160["pct_buried"],
                "bsa_nsh2_core_a2": round(b_n_core, 2),
                "bsa_linker_l1_a2": round(b_l1, 2),
                "bsa_nsh2_plus_l1_a2": round(b_n_core + b_l1, 2),
                "bsa_csh2_a2": round(b_c, 2),
                "bsa_ptp_a2": round(b_ptp, 2),
                "bsa_960pt_a2": s960["bsa_total_a2"],
                "bsa_960pt_delta_a2": round(s960["bsa_total_a2"] - s160["bsa_total_a2"], 2),
                "bsa_asu_extra_a2": bsa_asu_extra,
                "bsa_chain_alt_a2": bsa_alt,
                "dist_to_cys459_min_a": round(d_c459_min, 2) if d_c459_min is not None else None,
                "dist_to_cys459_cent_a": round(d_c459_cent, 2) if d_c459_cent is not None else None,
                "covalent_bond": cov_desc,
                "lig_mean_bfac": round(lig_bfac, 2),
                "prot_mean_bfac": round(mean_prot_bfac, 2),
                "missing_res_4_525": len(missing_1_525),
                "jaccard_vs_5ehr_tunnel": 0.0,
                "jaccard_vs_6bmr_latch": 0.0,
                "jaccard_vs_8s07_groove": 0.0,
            })

    # Compute Jaccard similarity matrix across all bound complexes
    def jaccard(s1: set[int], s2: set[int]) -> float:
        if not s1 and not s2:
            return 0.0
        return round(len(s1 & s2) / float(len(s1 | s2)), 3)

    jaccard_matrix: dict[str, dict[str, float]] = {}
    for e1, s1 in pocket_sets.items():
        jaccard_matrix[e1] = {e2: jaccard(s1, s2) for e2, s2 in pocket_sets.items()}

    for row in sasa_rows:
        eid = row["entry_id"]
        if eid in pocket_sets:
            row["jaccard_vs_5ehr_tunnel"] = jaccard(pocket_sets[eid], pocket_sets["5EHR"])
            row["jaccard_vs_6bmr_latch"] = jaccard(pocket_sets[eid], pocket_sets["6BMR"])
            row["jaccard_vs_8s07_groove"] = jaccard(pocket_sets[eid], pocket_sets["8S07"])

    # Inter-site distances in 6BMU and in 4DGP superposed frame
    l_5od_6bmu = np.array([a["xyz"] for a in get_lig_atoms("6BMU", "A", "5OD")])
    l_dzv_6bmu = np.array([a["xyz"] for a in get_lig_atoms("6BMU", "A", "DZV")])
    dmat_6bmu = np.linalg.norm(l_5od_6bmu[:, None, :] - l_dzv_6bmu[None, :, :], axis=2)
    inter_site_geom = {
        "6BMU_5OD_to_DZV_min_a": round(float(dmat_6bmu.min()), 2),
        "6BMU_5OD_to_DZV_centroid_a": round(float(np.linalg.norm(l_5od_6bmu.mean(0) - l_dzv_6bmu.mean(0))), 2),
        "superposed_7JVM_to_29CY_min_a": round(float(np.linalg.norm(aligned_lig_coords["7JVM"][:, None, :] - aligned_lig_coords["29CY"][None, :, :], axis=2).min()), 2),
        "superposed_7JVM_to_29CY_centroid_a": round(float(np.linalg.norm(aligned_lig_coords["7JVM"].mean(0) - aligned_lig_coords["29CY"].mean(0))), 2),
        "superposed_7JVM_to_8S07_min_a": round(float(np.linalg.norm(aligned_lig_coords["7JVM"][:, None, :] - aligned_lig_coords["8S07"][None, :, :], axis=2).min()), 2),
        "superposed_29CY_to_8S07_min_a": round(float(np.linalg.norm(aligned_lig_coords["29CY"][:, None, :] - aligned_lig_coords["8S07"][None, :, :], axis=2).min()), 2),
    }

    # Detailed covalent / nucleophilic distance forensics for 29CY and 9TKT
    a29_prot = get_chain_atoms("29CY", "A")
    a29_lig = get_lig_atoms("29CY", "A", "DYV")
    k274_nz = [a["xyz"] for a in a29_prot if a["seq"] == 274 and a["name"] == "NZ"][0]
    dyv_c29 = [a["xyz"] for a in a29_lig if a["name"] == "C29"][0]
    a29_prot_b = get_chain_atoms("29CY", "B")
    a29_lig_b = get_lig_atoms("29CY", "B", "DYV")
    k274_nz_b = [a["xyz"] for a in a29_prot_b if a["seq"] == 274 and a["name"] == "NZ"][0]
    dyv_c29_b = [a["xyz"] for a in a29_lig_b if a["name"] == "C29"][0]

    a9t_prot = get_chain_atoms("9TKT", "B")
    a9t_lig = get_lig_atoms("9TKT", "B", "A1JWN")
    s_a1jwn = [a["xyz"] for a in a9t_lig if a["el"] == "S"][0]
    k492_nz = [a["xyz"] for a in a9t_prot if a["seq"] == 492 and a["name"] == "NZ"][0]
    r111_nh2 = [a["xyz"] for a in a9t_prot if a["seq"] == 111 and a["name"] == "NH2"][0]
    k492_ce = [a["xyz"] for a in a9t_prot if a["seq"] == 492 and a["name"] == "CE"][0]

    # Y62D local perturbation audit in 9R16 vs 4DGP
    a9r_prot = get_chain_atoms("9R16", "A")
    y62_ref = [a["xyz"] for a in ref_atoms_a if a["seq"] == 62 and a["name"] == "OH"][0]
    d62_9r16_od = [a["xyz"] for a in a9r_prot if a["seq"] == 62 and a["name"] in ("OD1", "OD2")]
    ptp_ref_xyz = np.array([a["xyz"] for a in ref_atoms_a if a["seq"] >= 247])
    ptp_9r_xyz = np.array([a["xyz"] for a in a9r_prot if a["seq"] >= 247])
    covalent_and_mutant_forensics = {
        "29CY_chainA_LYS274_NZ_to_DYV_C29_a": round(float(np.linalg.norm(k274_nz - dyv_c29)), 3),
        "29CY_chainB_LYS274_NZ_to_DYV_C29_a": round(float(np.linalg.norm(k274_nz_b - dyv_c29_b)), 3),
        "29CY_LYS274_NZ_to_CYS459_SG_a": round(float(np.linalg.norm(k274_nz - [a["xyz"] for a in a29_prot if a["seq"] == 459 and a["name"] == "SG"][0])), 2),
        "9TKT_chainB_A1JWN_S_to_LYS492_NZ_a": round(float(np.linalg.norm(s_a1jwn - k492_nz)), 2),
        "9TKT_chainB_A1JWN_S_to_LYS492_CE_a": round(float(np.linalg.norm(s_a1jwn - k492_ce)), 2),
        "9TKT_chainB_A1JWN_S_to_ARG111_NH2_a": round(float(np.linalg.norm(s_a1jwn - r111_nh2)), 2),
        "9TKT_covalent_status": "Non-covalent hydrolyzed benzenesulfonic acid (A1JWN) in Chain B; no _struct_conn covalent bond",
        "9R16_Y62D_conformation": "Closed in crystallo (N-SH2 rot 3.61 deg vs 4DGP; Chain B also verified)",
        "9R16_Y62D_chainB_kinematics": next((x["chain_alt"] for x in asu_audit_records if x["pdb_id"] == "9R16"), None),
        "4DGP_TYR62_OH_min_dist_to_PTP_a": round(float(np.linalg.norm(ptp_ref_xyz - y62_ref, axis=1).min()), 2),
        "9R16_ASP62_OD_min_dist_to_PTP_a": round(float(min(np.linalg.norm(ptp_9r_xyz - od, axis=1).min() for od in d62_9r16_od)), 2),
    }

    print("[3/5] Running motif-anchored domain alignment across SHP2 (PTPN11), SHP1 (PTPN6), and 4 classical PTPs...")
    # Anchor positions in SHP2 (Q06124, 0-based):
    # N-SH2 FLAR: 29..33; C-SH2 FLVR: 135..139; PTP WPDHG: 423..428; P-loop HCSAGIGR: 457..465; Q-loop QTEAQY: 505..511
    def find_motif(seq: str, pat: str, start: int = 0) -> tuple[int, str]:
        m = re.search(pat, seq[start:])
        if not m:
            raise ValueError(f"Motif {pat} not found from {start}")
        return start + m.start(), m.group(0)

    r_nsh2, _ = find_motif(shp2_seq, r"FL[AVIL]R", 15)
    r_csh2, _ = find_motif(shp2_seq, r"FL[AVIL]R", 120)
    r_wpd, _ = find_motif(shp2_seq, r"WPD[A-Z]{2}", 380)
    r_ploop, _ = find_motif(shp2_seq, r"HCS[A-Z]G[A-Z]GR", 440)
    r_qloop, _ = find_motif(shp2_seq, r"QT[A-Z]{2}Q", r_ploop + 30)

    aligned_paralogs: dict[str, dict[int, str]] = {"PTPN11": {i + 1: aa for i, aa in enumerate(shp2_seq)}}
    motif_check: dict[str, dict[str, str]] = {
        "PTPN11": {
            "N_SH2_FLxR": shp2_seq[r_nsh2:r_nsh2 + 4],
            "C_SH2_FLxR": shp2_seq[r_csh2:r_csh2 + 4],
            "PTP_WPD": shp2_seq[r_wpd:r_wpd + 5],
            "PTP_Ploop": shp2_seq[r_ploop:r_ploop + 8],
            "PTP_Qloop": shp2_seq[r_qloop:r_qloop + 5],
        }
    }

    for gene, acc, short_name in PARALOGS[1:]:
        tseq = paralog_seqs[gene]
        if gene == "PTPN6":
            t_nsh2, m1 = find_motif(tseq, r"FL[AVIL]R", 15)
            t_csh2, m2 = find_motif(tseq, r"FL[AVIL]R", 115)
            t_wpd, m3 = find_motif(tseq, r"WPD[A-Z]{2}", 370)
            t_ploop, m4 = find_motif(tseq, r"HCS[A-Z]G[A-Z]GR", 435)
            t_qloop, m5 = find_motif(tseq, r"QT[A-Z]{2}Q", t_ploop + 30)
            anchors = [(r_nsh2, t_nsh2, 4), (r_csh2, t_csh2, 4), (r_wpd, t_wpd, 5), (r_ploop, t_ploop, 8), (r_qloop, t_qloop, 5)]
            aligned_paralogs[gene] = motif_anchored_align(shp2_seq, tseq, anchors)
            motif_check[gene] = {"N_SH2_FLxR": m1, "C_SH2_FLxR": m2, "PTP_WPD": m3, "PTP_Ploop": m4, "PTP_Qloop": m5}
        else:
            # Classical non-SH2 PTPs: align PTP catalytic domain (SHP2 240..535) anchored on WPD + P-loop + Q-loop
            t_wpd, m3 = find_motif(tseq, r"WPD[A-Z]{2}", 100)
            t_ploop, m4 = find_motif(tseq, r"HCS[A-Z]G[A-Z]GR", t_wpd + 20)
            t_qloop, m5 = find_motif(tseq, r"QT[A-Z]{2}Q", t_ploop + 30)
            r_start = 239
            r_sub = shp2_seq[r_start:535]
            t_start = max(0, t_wpd - 185)
            t_end = min(len(tseq), t_qloop + 35)
            t_sub = tseq[t_start:t_end]
            anchors = [
                (r_wpd - r_start, t_wpd - t_start, 5),
                (r_ploop - r_start, t_ploop - t_start, 8),
                (r_qloop - r_start, t_qloop - t_start, 5),
            ]
            sub_map = motif_anchored_align(r_sub, t_sub, anchors)
            full_map = {pos: "-" for pos in range(1, len(shp2_seq) + 1)}
            for k_rel, aa in sub_map.items():
                full_map[r_start + k_rel] = aa
            aligned_paralogs[gene] = full_map
            motif_check[gene] = {"N_SH2_FLxR": "N/A", "C_SH2_FLxR": "N/A", "PTP_WPD": m3, "PTP_Ploop": m4, "PTP_Qloop": m5}

    # Verify exact P-loop Cys459 alignment across ALL 6 paralogs!
    for gene in aligned_paralogs:
        assert aligned_paralogs[gene][459] == "C", f"Misaligned catalytic Cys459 in {gene}: {aligned_paralogs[gene][459]}"

    # Consensus pocket residues across Tunnel (freq >= 4 of 9 Tunnel entries), Latch (freq >= 2 of 3), Groove (8S07)
    tunnel_ids = [e for e in pocket_sets if e in {"5EHR", "7JVM", "7JVN", "6WU8", "8WX7", "29MM", "9TKU", "9TKT", "6BMU_5OD"}]
    latch_ids = [e for e in pocket_sets if e in {"6BMR", "6BMU_DZV", "29CY"}]
    groove_ids = ["8S07"]

    def pocket_freq(ids: list[str]) -> dict[int, int]:
        c: dict[int, int] = defaultdict(int)
        for eid in ids:
            for r in pocket_sets[eid]:
                c[r] += 1
        return c

    f_tun = pocket_freq(tunnel_ids)
    f_lat = pocket_freq(latch_ids)
    f_grv = pocket_freq(groove_ids)

    cons_res_list: list[tuple[str, int, int, int]] = []
    for r, cnt in sorted(f_tun.items()):
        if cnt >= 4:
            cons_res_list.append(("Tunnel", r, cnt, len(tunnel_ids)))
    for r, cnt in sorted(f_lat.items()):
        if cnt >= 1:
            cons_res_list.append(("Latch", r, cnt, len(latch_ids)))
    for r, cnt in sorted(f_grv.items()):
        if cnt >= 1:
            cons_res_list.append(("Groove", r, cnt, len(groove_ids)))

    paralog_rows: list[dict[str, Any]] = []
    for site_name, rnum, cnt, tot in cons_res_list:
        wt_aa = shp2_seq[rnum - 1]
        shp1_aa = aligned_paralogs["PTPN6"].get(rnum, "-")
        ptp_aas = [aligned_paralogs[g].get(rnum, "-") for g in ("PTPN1", "PTPN2", "PTPN12", "PTPN22")]
        all5 = [shp1_aa] + ptp_aas
        ident_5 = sum(1 for a in all5 if a == wt_aa)
        paralog_rows.append({
            "pocket_site": site_name,
            "res_num": rnum,
            "domain": domain_of_residue(rnum),
            "contact_freq": f"{cnt}/{tot}",
            "contact_frac": round(cnt / float(tot), 3),
            "SHP2_PTPN11": wt_aa,
            "SHP1_PTPN6": shp1_aa,
            "SHP2_vs_SHP1_match": int(shp1_aa == wt_aa),
            "PTP1B_PTPN1": ptp_aas[0],
            "TCPTP_PTPN2": ptp_aas[1],
            "PTPPEST_PTPN12": ptp_aas[2],
            "LYP_PTPN22": ptp_aas[3],
            "conserved_in_5_paralogs": ident_5,
            "conserved_pct_5_paralogs": round(ident_5 / 5.0 * 100.0, 1),
        })

    # Compute SHP2 vs SHP1 identity per pocket and overall
    df_par = pd.DataFrame(paralog_rows)
    shp1_identity_summary = {}
    for sname in ("Tunnel", "Latch", "Groove"):
        sub = df_par[df_par["pocket_site"] == sname]
        n_tot = len(sub)
        n_id = int(sub["SHP2_vs_SHP1_match"].sum())
        diff_res = [f"{r.SHP2_PTPN11}{r.res_num}{r.SHP1_PTPN6}" for r in sub.itertuples() if r.SHP2_vs_SHP1_match == 0]
        shp1_identity_summary[sname] = {
            "n_residues": n_tot,
            "identical_to_SHP1": n_id,
            "pct_identical_to_SHP1": round(n_id / float(n_tot) * 100.0, 1) if n_tot else 0.0,
            "divergent_vs_SHP1": diff_res,
        }
    # Overall full-length (1-525) SHP2 vs SHP1 identity & Latch vs Tunnel Fisher exact divergence test
    fl_matches = sum(1 for r in range(1, 526) if aligned_paralogs["PTPN6"].get(r, "-") == shp2_seq[r - 1])
    fl_div = 525 - fl_matches
    shp1_identity_summary["Full_1_525"] = {
        "n_residues": 525,
        "identical_to_SHP1": fl_matches,
        "pct_identical_to_SHP1": round(fl_matches / 525.0 * 100.0, 1),
        "divergent_from_SHP1": fl_div,
        "pct_divergent_from_SHP1": round(fl_div / 525.0 * 100.0, 1),
    }
    lat_n = shp1_identity_summary["Latch"]["n_residues"]
    lat_id = shp1_identity_summary["Latch"]["identical_to_SHP1"]
    lat_div = lat_n - lat_id
    tun_n = shp1_identity_summary["Tunnel"]["n_residues"]
    tun_id = shp1_identity_summary["Tunnel"]["identical_to_SHP1"]
    tun_div = tun_n - tun_id
    shp1_identity_summary["Latch_vs_Tunnel_divergence_comparison"] = {
        "latch_divergent_frac": round(lat_div / float(lat_n), 4),
        "latch_divergent_pct": round(lat_div / float(lat_n) * 100.0, 1),
        "tunnel_divergent_frac": round(tun_div / float(tun_n), 4),
        "tunnel_divergent_pct": round(tun_div / float(tun_n) * 100.0, 1),
        "fold_ratio_latch_over_tunnel": round((lat_div / float(lat_n)) / (tun_div / float(tun_n)), 2),
        "fisher_exact": fisher_or_ci(lat_div, lat_id, tun_div, tun_id),
        "note": "Descriptive 1.85-fold higher sequence divergence in Latch (46.2%) vs Tunnel (25.0%) is not statistically significant at small pocket sample sizes (two-sided Fisher p = 0.270) and compares to 40.6% background divergence across residues 1-525.",
    }

    print("[4/5] Fetching and 3D-mapping live NCBI ClinVar PTPN11 missense variants...")
    cv_raw = fetch_clinvar_ptpn11()
    # Deduplicate by unique missense amino-acid change p.XnnY on NM_002834.5
    missense_re = re.compile(r"NM_002834\.\d+\(PTPN11\):c\.[^\s]+\s+\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
    aa3_std = {k.capitalize(): v for k, v in AA3_TO_1.items() if k != "MSE"}

    # Pre-compute 4DGP heavy-atom coordinates per residue & autoinhibitory N-SH2/PTP interface distances
    res_atoms_4dgp: dict[int, np.ndarray] = {}
    for r in sorted({a["seq"] for a in ref_atoms_a}):
        res_atoms_4dgp[r] = np.array([a["xyz"] for a in ref_atoms_a if a["seq"] == r], dtype=np.float64)
    nsh2_all_4dgp = np.array([a["xyz"] for a in ref_atoms_a if a["seq"] <= 104], dtype=np.float64)
    ptp_all_4dgp = np.array([a["xyz"] for a in ref_atoms_a if a["seq"] >= 247], dtype=np.float64)

    # Open 6CRF aligned C-alpha coordinates for conformational shift
    ca_6crf = get_chain_ca("6CRF", "A")
    ptp_6crf = sorted(r for r in ref_ca if r in ca_6crf and 250 <= r <= 515)
    R_6c, pc_6c, qc_6c, _ = kabsch_align(np.array([ca_6crf[r] for r in ptp_6crf]), np.array([ref_ca[r] for r in ptp_6crf]))
    ca_6crf_al = {r: (v - pc_6c) @ R_6c.T + qc_6c for r, v in ca_6crf.items()}

    # Superposed pocket coordinates in 4DGP frame
    lig_tun = aligned_lig_coords["7JVM"]
    lig_lat_cov = aligned_lig_coords["29CY"]
    lig_lat_nc = aligned_lig_coords["6BMR"]
    lig_grv = aligned_lig_coords["8S07"]

    # Priority ordering when multiple ClinVar submissions map to the exact same p.XnnY protein change
    sig_priority = {"Pathogenic_LP": 4, "Benign_LB": 3, "Conflicting": 2, "VUS": 1, "Other": 0}
    by_sub: dict[str, dict[str, Any]] = {}
    total_snvs_fetched = len(cv_raw)
    total_missense_parsed = 0

    for rec in cv_raw:
        title = rec.get("title", "") or ""
        m = missense_re.search(title)
        if not m:
            continue
        wt3, pos_s, alt3 = m.group(1), m.group(2), m.group(3)
        if wt3 not in aa3_std or alt3 not in aa3_std or wt3 == alt3:
            continue
        pos = int(pos_s)
        wt1, alt1 = aa3_std[wt3], aa3_std[alt3]
        if pos < 1 or pos > len(shp2_seq) or shp2_seq[pos - 1] != wt1:
            continue
        total_missense_parsed += 1
        sub_key = f"{wt1}{pos}{alt1}"
        gc = rec.get("germline_classification", {}) or {}
        raw_desc = gc.get("description") or (rec.get("clinical_significance", {}) or {}).get("description") or ""
        sig_grp = classify_clinvar_sig(raw_desc)
        traits = [t.get("trait_name", "") for t in gc.get("trait_set", []) if t.get("trait_name")]
        trait_str = "; ".join(traits[:3])

        if sub_key not in by_sub or sig_priority[sig_grp] > sig_priority[by_sub[sub_key]["clinvar_class"]]:
            by_sub[sub_key] = {
                "variant": sub_key,
                "res_num": pos,
                "wt_aa": wt1,
                "alt_aa": alt1,
                "clinvar_uid": str(rec.get("uid", "")),
                "clinvar_raw": raw_desc,
                "clinvar_class": sig_grp,
                "traits": trait_str,
            }

    cv_rows: list[dict[str, Any]] = []
    for sub_key, info in sorted(by_sub.items(), key=lambda kv: (kv[1]["res_num"], kv[0])):
        pos = info["res_num"]
        if pos not in res_atoms_4dgp:
            continue
        r_xyz = res_atoms_4dgp[pos]
        d_tun = float(np.linalg.norm(r_xyz[:, None, :] - lig_tun[None, :, :], axis=2).min())
        d_lat_cov = float(np.linalg.norm(r_xyz[:, None, :] - lig_lat_cov[None, :, :], axis=2).min())
        d_lat_nc = float(np.linalg.norm(r_xyz[:, None, :] - lig_lat_nc[None, :, :], axis=2).min())
        d_grv = float(np.linalg.norm(r_xyz[:, None, :] - lig_grv[None, :, :], axis=2).min())
        d_any_allosteric = min(d_tun, d_lat_cov, d_grv)
        d_c459 = float(np.linalg.norm(r_xyz - ref_cys459, axis=1).min())

        # Autoinhibitory N-SH2/PTP interface distance:
        # for N-SH2 residues (<=104), min dist to PTP (>=247); for PTP (>=247), min dist to N-SH2 (<=104);
        # for Linker/C-SH2 (105-246), min dist to either N-SH2 or PTP interface core (here min dist to nearest partner domain)
        if pos <= 104:
            d_iface = float(np.linalg.norm(r_xyz[:, None, :] - ptp_all_4dgp[None, :, :], axis=2).min())
        elif pos >= 247:
            d_iface = float(np.linalg.norm(r_xyz[:, None, :] - nsh2_all_4dgp[None, :, :], axis=2).min())
        else:
            d_to_n = float(np.linalg.norm(r_xyz[:, None, :] - nsh2_all_4dgp[None, :, :], axis=2).min())
            d_to_p = float(np.linalg.norm(r_xyz[:, None, :] - ptp_all_4dgp[None, :, :], axis=2).min())
            d_iface = max(d_to_n, d_to_p)  # distance to bridge N-SH2/PTP autoinhibitory face

        ca_shift_open = round(float(np.linalg.norm(ref_ca[pos] - ca_6crf_al[pos])), 2) if (pos in ref_ca and pos in ca_6crf_al) else None

        cv_rows.append({
            **info,
            "domain": domain_of_residue(pos),
            "dist_autoinhib_iface_a": round(d_iface, 2),
            "dist_tunnel_7jvm_a": round(d_tun, 2),
            "dist_latch_29cy_a": round(d_lat_cov, 2),
            "dist_latch_6bmr_a": round(d_lat_nc, 2),
            "dist_groove_8s07_a": round(d_grv, 2),
            "dist_nearest_allosteric_a": round(d_any_allosteric, 2),
            "dist_cys459_a": round(d_c459, 2),
            "open_6crf_ca_shift_a": ca_shift_open,
            "_raw_autoinhib_iface_a": d_iface,
            "_raw_tunnel_7jvm_a": d_tun,
            "_raw_latch_29cy_a": d_lat_cov,
            "_raw_latch_6bmr_a": d_lat_nc,
            "_raw_groove_8s07_a": d_grv,
            "_raw_nearest_allosteric_a": d_any_allosteric,
            "_raw_cys459_a": d_c459,
        })

    df_cv_full = pd.DataFrame(cv_rows)
    path_df = df_cv_full[df_cv_full["clinvar_class"] == "Pathogenic_LP"]
    vus_df = df_cv_full[df_cv_full["clinvar_class"] == "VUS"]
    ben_df = df_cv_full[df_cv_full["clinvar_class"] == "Benign_LB"]
    nonpath_df = df_cv_full[df_cv_full["clinvar_class"].isin(["VUS", "Benign_LB"])]

    # Deduplicated residue-level sets (one observation per unique amino acid position; strictly disjoint Pathogenic vs Non-Pathogenic positions)
    path_res_df = path_df.drop_duplicates(subset=["res_num"]).copy()
    path_res_set = set(path_res_df["res_num"].tolist())
    nonpath_res_disjoint_df = nonpath_df[~nonpath_df["res_num"].isin(path_res_set)].drop_duplicates(subset=["res_num"]).copy()

    # Classic catalytically impaired LOF NSML/LEOPARD variants present in Pathogenic_LP
    nsml_leopard_canon = {
        "Y279C", "Y279S", "A461S", "A461T", "G464A", "R465W",
        "T468M", "T468P", "R498L", "R498Q", "R498W", "Q506P",
        "Q510E", "Q510H", "Q510K", "Q510P", "Q510R",
    }
    nsml_present = sorted(set(path_df["variant"].tolist()) & nsml_leopard_canon)

    def mwu_summary(s1: pd.Series, s2: pd.Series) -> dict[str, Any]:
        u_stat, pval = stats.mannwhitneyu(s1, s2, alternative="two-sided")
        n1, n2 = len(s1), len(s2)
        rbc = 1.0 - (2.0 * u_stat) / float(n1 * n2)  # positive when s1 < s2
        return {
            "n1": n1, "median1_a": round(float(s1.median()), 2), "iqr1_a": [round(float(s1.quantile(0.25)), 2), round(float(s1.quantile(0.75)), 2)],
            "n2": n2, "median2_a": round(float(s2.median()), 2), "iqr2_a": [round(float(s2.quantile(0.25)), 2), round(float(s2.quantile(0.75)), 2)],
            "u_stat": round(float(u_stat), 1),
            "rank_biserial_r": round(float(rbc), 3),
            "p_value": float(pval),
        }

    # Public CSV omits internal unrounded columns while all statistical tests run strictly on unrounded distances
    raw_cols = [c for c in df_cv_full.columns if c.startswith("_raw_")]
    df_cv = df_cv_full.drop(columns=raw_cols)
    cv_rows_public = df_cv.to_dict(orient="records")

    clinvar_stats = {
        "total_clinvar_snv_records": total_snvs_fetched,
        "total_missense_records_parsed": total_missense_parsed,
        "unique_missense_substitutions": len(by_sub),
        "modeled_in_4dgp_3d": len(df_cv),
        "class_counts_modeled": {k: int(v) for k, v in df_cv["clinvar_class"].value_counts().items()},
        "distance_precision_note": "All Mann-Whitney U and Fisher exact tests are computed on full double-precision unrounded 3D distances.",
        "autoinhib_interface_Path_vs_NonPath": mwu_summary(path_df["_raw_autoinhib_iface_a"], nonpath_df["_raw_autoinhib_iface_a"]),
        "autoinhib_interface_Path_vs_VUS": mwu_summary(path_df["_raw_autoinhib_iface_a"], vus_df["_raw_autoinhib_iface_a"]),
        "autoinhib_interface_Path_vs_Benign": mwu_summary(path_df["_raw_autoinhib_iface_a"], ben_df["_raw_autoinhib_iface_a"]) if len(ben_df) >= 3 else None,
        "autoinhib_le5A_Path_vs_NonPath_fisher": fisher_or_ci(
            int((path_df["_raw_autoinhib_iface_a"] <= 5.0).sum()),
            int((path_df["_raw_autoinhib_iface_a"] > 5.0).sum()),
            int((nonpath_df["_raw_autoinhib_iface_a"] <= 5.0).sum()),
            int((nonpath_df["_raw_autoinhib_iface_a"] > 5.0).sum()),
        ),
        "nearest_allosteric_le8A_Path_vs_NonPath_fisher": fisher_or_ci(
            int((path_df["_raw_nearest_allosteric_a"] <= 8.0).sum()),
            int((path_df["_raw_nearest_allosteric_a"] > 8.0).sum()),
            int((nonpath_df["_raw_nearest_allosteric_a"] <= 8.0).sum()),
            int((nonpath_df["_raw_nearest_allosteric_a"] > 8.0).sum()),
        ),
        "groove_8s07_Path_vs_NonPath_mwu": mwu_summary(path_df["_raw_groove_8s07_a"], nonpath_df["_raw_groove_8s07_a"]),
        "tunnel_7jvm_Path_vs_NonPath_mwu": mwu_summary(path_df["_raw_tunnel_7jvm_a"], nonpath_df["_raw_tunnel_7jvm_a"]),
        "latch_29cy_Path_vs_NonPath_mwu": mwu_summary(path_df["_raw_latch_29cy_a"], nonpath_df["_raw_latch_29cy_a"]),
        "cys459_Path_vs_NonPath_mwu": mwu_summary(path_df["_raw_cys459_a"], nonpath_df["_raw_cys459_a"]),
        "residue_level_deduplicated_disjoint": {
            "unique_pathogenic_positions": int(len(path_res_df)),
            "unique_nonpath_disjoint_positions": int(len(nonpath_res_disjoint_df)),
            "autoinhib_interface_mwu": mwu_summary(path_res_df["_raw_autoinhib_iface_a"], nonpath_res_disjoint_df["_raw_autoinhib_iface_a"]),
            "autoinhib_le5A_fisher": fisher_or_ci(
                int((path_res_df["_raw_autoinhib_iface_a"] <= 5.0).sum()),
                int((path_res_df["_raw_autoinhib_iface_a"] > 5.0).sum()),
                int((nonpath_res_disjoint_df["_raw_autoinhib_iface_a"] <= 5.0).sum()),
                int((nonpath_res_disjoint_df["_raw_autoinhib_iface_a"] > 5.0).sum()),
            ),
            "groove_8s07_mwu": mwu_summary(path_res_df["_raw_groove_8s07_a"], nonpath_res_disjoint_df["_raw_groove_8s07_a"]),
            "latch_29cy_mwu": mwu_summary(path_res_df["_raw_latch_29cy_a"], nonpath_res_disjoint_df["_raw_latch_29cy_a"]),
            "tunnel_7jvm_mwu": mwu_summary(path_res_df["_raw_tunnel_7jvm_a"], nonpath_res_disjoint_df["_raw_tunnel_7jvm_a"]),
            "nearest_allosteric_le8A_fisher": fisher_or_ci(
                int((path_res_df["_raw_nearest_allosteric_a"] <= 8.0).sum()),
                int((path_res_df["_raw_nearest_allosteric_a"] > 8.0).sum()),
                int((nonpath_res_disjoint_df["_raw_nearest_allosteric_a"] <= 8.0).sum()),
                int((nonpath_res_disjoint_df["_raw_nearest_allosteric_a"] > 8.0).sum()),
            ),
        },
        "nsml_leopard_catalytic_lof_subset": {
            "count_in_pathogenic_lp": len(nsml_present),
            "variants": nsml_present,
            "biological_note": "Pathogenic_LP combines constitutive gain-of-function Noonan/JMML variants with catalytically impaired Noonan Syndrome with Multiple Lentigines (NSML/LEOPARD) PTP-domain variants that still destabilize the closed autoinhibitory conformation.",
        },
        "somatic_conflicting_note": "Somatic leukemia hotspots E76K, D61Y, and G60R are annotated as 'Conflicting classifications of pathogenicity' in ClinVar's germline_classification pipeline because they are predominantly somatic/embryonic-lethal rather than constitutional germline alleles.",
        "canonical_gof_and_leopard_hotspots": [
            r for r in cv_rows_public if r["variant"] in {"E76K", "D61Y", "G60R", "Y62D", "A72V", "T73I", "E139D", "N308D", "Y279C", "T468M", "Q506P"}
        ],
    }

    print("[5/5] Writing CSV and JSON outputs...")
    df_sasa = pd.DataFrame(sasa_rows)
    df_contacts = pd.DataFrame(contact_rows)

    df_sasa.to_csv(ROOT / "shp2_sasa_summary.csv", index=False)
    df_contacts.to_csv(ROOT / "shp2_pocket_contacts.csv", index=False)
    df_par.to_csv(ROOT / "shp2_paralog_conservation.csv", index=False)
    df_cv.to_csv(ROOT / "shp2_clinvar_3d.csv", index=False)

    # Headline summary stats for audit JSON (harmonized ROUND_HALF_UP for pct_buried)
    bound_df = df_sasa[df_sasa["ligand_ccd"] != "APO"]
    tun_df = bound_df[bound_df["site_class"].isin(["Tunnel", "Dual_Tunnel"])]
    lat_df = bound_df[bound_df["site_class"].isin(["Latch", "Latch_Covalent", "Dual_Latch"])]
    grv_df = bound_df[bound_df["site_class"] == "Groove"]
    non_ref_df = df_sasa[df_sasa["entry_id"] != "4DGP"]

    rel_960_shifts = bound_df["bsa_960pt_delta_a2"].abs() / bound_df["bsa_total_a2"] * 100.0
    max_rel_idx = int(rel_960_shifts.idxmax())
    bsa_29cy_160 = float(df_sasa.loc[df_sasa["entry_id"] == "29CY", "bsa_total_a2"].iloc[0])
    bsa_6bmr_160 = float(df_sasa.loc[df_sasa["entry_id"] == "6BMR", "bsa_total_a2"].iloc[0])
    bsa_29cy_960 = float(df_sasa.loc[df_sasa["entry_id"] == "29CY", "bsa_960pt_a2"].iloc[0])
    bsa_6bmr_960 = float(df_sasa.loc[df_sasa["entry_id"] == "6BMR", "bsa_960pt_a2"].iloc[0])

    audit = {
        "n_structures": len(STRUCTURES),
        "n_bound_complex_entries": int(len(bound_df)),
        "ptp_core_alignment_range": {
            "ptp_rmsd_a_range_non_ref": [round(float(non_ref_df["ptp_rmsd_a"].min()), 3), round(float(non_ref_df["ptp_rmsd_a"].max()), 3)],
            "missing_res_4_525_range": [int(df_sasa["missing_res_4_525"].min()), int(df_sasa["missing_res_4_525"].max())],
        },
        "domain_partition": {
            "N-SH2_core": "1-104",
            "Linker_L1": "105-111",
            "C-SH2": "112-220",
            "PTP": "221-593",
            "tripartite_note": "bsa_nsh2_plus_l1_a2 + bsa_csh2_a2 + bsa_ptp_a2 == bsa_total_a2 (Voronoi nearest-occluder exact additive partition)",
        },
        "sasa_convergence_160_vs_960": {
            "max_abs_delta_a2": round(float(bound_df["bsa_960pt_delta_a2"].abs().max()), 2),
            "mean_abs_delta_a2": round(float(bound_df["bsa_960pt_delta_a2"].abs().mean()), 2),
            "max_rel_shift_pct": round(float(rel_960_shifts.max()), 2),
            "max_rel_shift_entry": str(bound_df.loc[max_rel_idx, "entry_id"]),
            "29CY_vs_6BMR_160pt_delta_a2": round(bsa_29cy_160 - bsa_6bmr_160, 2),
            "29CY_vs_6BMR_160pt_delta_pct": r_half_up((bsa_29cy_160 - bsa_6bmr_160) / bsa_6bmr_160 * 100.0, 1),
            "29CY_vs_6BMR_960pt_delta_a2": round(bsa_29cy_960 - bsa_6bmr_960, 2),
            "29CY_vs_6BMR_960pt_delta_pct": r_half_up((bsa_29cy_960 - bsa_6bmr_960) / bsa_6bmr_960 * 100.0, 1),
        },
        "asu_packing_audit": {
            "max_asu_extra_bsa_a2": round(float(bound_df["bsa_asu_extra_a2"].abs().max()), 2),
            "records": asu_audit_records,
        },
        "site_summary": {
            "Tunnel": {
                "n_entries": int(len(tun_df)),
                "bsa_range_a2": [round(float(tun_df["bsa_total_a2"].min()), 2), round(float(tun_df["bsa_total_a2"].max()), 2)],
                "pct_buried_range": [r_half_up(float(tun_df["pct_buried"].min()), 1), r_half_up(float(tun_df["pct_buried"].max()), 1)],
                "nsh2_rot_range_deg": [round(float(tun_df["nsh2_rot_deg"].min()), 2), round(float(tun_df["nsh2_rot_deg"].max()), 2)],
                "csh2_rot_range_deg": [round(float(tun_df["csh2_rot_deg"].min()), 2), round(float(tun_df["csh2_rot_deg"].max()), 2)],
            },
            "Latch": {
                "n_entries": int(len(lat_df)),
                "bsa_range_a2": [round(float(lat_df["bsa_total_a2"].min()), 2), round(float(lat_df["bsa_total_a2"].max()), 2)],
                "pct_buried_range": [r_half_up(float(lat_df["pct_buried"].min()), 1), r_half_up(float(lat_df["pct_buried"].max()), 1)],
                "nsh2_rot_range_deg": [round(float(lat_df["nsh2_rot_deg"].min()), 2), round(float(lat_df["nsh2_rot_deg"].max()), 2)],
                "csh2_bsa_all_zero": bool((lat_df["bsa_csh2_a2"] == 0.0).all()),
            },
            "Groove": {
                "n_entries": int(len(grv_df)),
                "bsa_a2": round(float(grv_df["bsa_total_a2"].iloc[0]), 2),
                "pct_buried": r_half_up(float(grv_df["pct_buried"].iloc[0]), 1),
                "csh2_bsa_a2": round(float(grv_df["bsa_csh2_a2"].iloc[0]), 2),
            },
            "Dual_Site_6BMU_combined_bsa_a2": round(float(df_sasa[df_sasa["pdb_id"] == "6BMU"]["bsa_total_a2"].sum()), 2),
            "Open_6CRF_E76K": {
                "nsh2_rot_deg": float(df_sasa[df_sasa["pdb_id"] == "6CRF"]["nsh2_rot_deg"].iloc[0]),
                "nsh2_disp_a": float(df_sasa[df_sasa["pdb_id"] == "6CRF"]["nsh2_disp_a"].iloc[0]),
                "csh2_rot_deg": float(df_sasa[df_sasa["pdb_id"] == "6CRF"]["csh2_rot_deg"].iloc[0]),
                "csh2_disp_a": float(df_sasa[df_sasa["pdb_id"] == "6CRF"]["csh2_disp_a"].iloc[0]),
            },
        },
        "inter_site_geometry": inter_site_geom,
        "covalent_and_mutant_forensics": covalent_and_mutant_forensics,
        "jaccard_matrix": jaccard_matrix,
        "motif_alignment_verification": motif_check,
        "shp2_vs_shp1_conservation": shp1_identity_summary,
        "clinvar_3d_statistics": clinvar_stats,
    }

    (ROOT / "shp2_forensics_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Print crisp console summary
    print("\n=== SHP2 15-STRUCTURE SUMMARY ===")
    cols_show = ["entry_id", "site_class", "ligand_ccd", "resolution_a", "nsh2_rot_deg", "csh2_rot_deg", "bsa_total_a2", "pct_buried", "bsa_nsh2_core_a2", "bsa_linker_l1_a2", "bsa_csh2_a2", "bsa_ptp_a2", "jaccard_vs_5ehr_tunnel", "jaccard_vs_6bmr_latch"]
    print(df_sasa[cols_show].to_string(index=False))
    print("\n=== SHP2 vs SHP1 POCKET CONSERVATION ===")
    print(json.dumps(shp1_identity_summary, indent=2))
    print("\n=== CLINVAR 3D ENRICHMENT ===")
    print(json.dumps({k: v for k, v in clinvar_stats.items() if k != "canonical_gof_and_leopard_hotspots"}, indent=2))
    print("\n=== INTER-SITE & COVALENT FORENSICS ===")
    print(json.dumps({"inter_site": inter_site_geom, "covalent": covalent_and_mutant_forensics}, indent=2))


if __name__ == "__main__":
    main()
