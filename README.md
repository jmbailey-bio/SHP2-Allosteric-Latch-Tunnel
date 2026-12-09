# Tripartite Allosteric Mapping, Genetic Constraint, and Combination-Partner Pharmacovigilance of Human SHP2

Not yet passed internal AI review.

[![Verified Reproducible](https://github.com/jmbailey-bio/SHP2-Allosteric-Latch-Tunnel/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/SHP2-Allosteric-Latch-Tunnel/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24945966.svg)](https://doi.org/10.5281/zenodo.24945966)

**Author:** Jacob M. Bailey (Independent Researcher, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Date:** December 7, 2026  
**Zenodo Preprint DOI:** [10.5281/zenodo.24945966](https://doi.org/10.5281/zenodo.24945966)  

## Overview

This repository contains the complete reproducible computational pipeline, primary empirical datasets, 300-DPI figures, and typeset preprint ([SHP2_Allosteric_Latch_Tunnel_Preprint.pdf](SHP2_Allosteric_Latch_Tunnel_Preprint.pdf)) integrating:

1. **15-Structure Human SHP2 (*PTPN11*) 3D Structural Forensics (`pdb_shp2_allosteric_sasa.py`):** PTP-core Kabsch alignment (non-reference core Cα RMSD `0.310–0.627 Å`), N-SH2/C-SH2 rigid-body kinematics (closed locked complexes `2.86–6.12°` vs open oncogenic E76K `134.17°`), exact Voronoi-additive 160-point Shrake–Rupley SASA with 960-point convergence (`≤ 2.03%` relative shift; `29CY` vs `6BMR` `+99.70 Å²` at 160 pts / `+91.20 Å²` at 960 pts) and full-ASU multimer ablation (`0.00 Å²` crystal-packing occlusion) across Tunnel, Latch (non-covalent PDB `6BMR` & 2026 covalent-Lys274 PDB `29CY`), Dual-Site (`6BMU`), and Groove (`8S07`) sites, motif-anchored SHP2/SHP1/classical-PTP paralog conservation (`53.8%` Latch vs `75.0%` Tunnel SHP1 identity; `1.85-fold` higher divergence, Fisher *p* = `0.270`), and 3D mapping of 543 live NCBI ClinVar *PTPN11* missense variants at both variant (`n = 123 vs 378`, *p* = `1.78 × 10⁻³⁸`) and deduplicated residue (`n = 57 vs 233`, *p* = `8.61 × 10⁻¹⁸`) levels.
2. **14-Ligand Benchmark Audit & 8 Unsynthesized 3D-Validated Analog Hypotheses (`validate_shp2_analogs_rdkit.py`):** RDKit physicochemical, canonical-SMILES-indexed CIP stereochemistry, and basic-amine hERG heuristic profiling across 11 unique co-crystallized SHP2 chemotypes (`8/8` Tunnel basic-amine vs `0/2` Latch and `0/1` Groove), MCS-tethered MMFF94s plus bounded 6-DOF coordinate-relaxation controls, strictly typed uncalibrated static contact proxy scoring (`typed_contact_proxy_au`), and eight unsynthesized, stereochemically explicit Tunnel (`SHP2-TUN-1..4`) and non-basic Latch (`SHP2-LAT-1..4`) matched pairs (`PAINS = 0`, `Brenk = 0`, `0` heavy-atom clashes `< 2.50 Å`).
3. **Live ClinicalTrials.gov v2 Arm-Level Pipeline & Open Targets Platform v4 Genetics (`clinical_genetics_shp2_audit.py`):** Exhaustive audit of 48 interventional SHP2 trials (46 oncology trials across 15 agents; 38 structurally disclosed Tunnel trials, 8 structurally undisclosed early Phase 1 trials, 0 Latch/Groove trials; 1 Phase 3 trial `NCT06416410`; strict SHP2-containing experimental arm partner parsing; clinical `BBP-398` strictly labeled `IACS-15509 / BMS-986466`) and 10-gene SHP2–RAS–MAPK gnomAD constraint (`PTPN11` leads on LOEUF `0.1503` and missense Z `5.607`).
4. **8-Quarter Official FDA CDER FAERS (`2024Q4–2026Q3`) & DailyMed SPL Safety Audit (`faers_mapk_rtk_safety.py`):** Globally deduplicated `2,881,294` official FDA FAERS cases with symmetric active-comparator testing across seven MedDRA clusters (including negative-control UTI) in `All_Indications` and PS-linked `NSCLC_Only` strata for trametinib, sotorasib, adagrasib, and osimertinib, paired with structured Section 5 subheader and word-bounded regex auditing of 2026-revised FDA DailyMed SPL XMLs.

> **Epistemological Boundaries:** FAERS disproportionality analyses are observational and hypothesis-generating; they lack patient-exposure denominators and cannot establish causality or clinical incidence. All eight designed analogs are unsynthesized, unassayed computational hypotheses, and `typed_contact_proxy_au` is an uncalibrated static contact score (not AutoDock Vina ΔG).

## Standalone Reproduction

All scripts are 100% portable with zero hardcoded user paths and cache live downloads locally under `.cache/`:

```bash
uv run --python 3.12 --with rdkit --with numpy --with scipy --with pandas \
  --with certifi --with requests pdb_shp2_allosteric_sasa.py

uv run --python 3.12 --with rdkit --with numpy --with scipy --with pandas \
  --with certifi --with requests validate_shp2_analogs_rdkit.py

uv run --python 3.12 --with numpy --with scipy --with pandas \
  --with certifi --with requests clinical_genetics_shp2_audit.py

uv run --python 3.12 --with numpy --with scipy --with pandas \
  --with certifi --with requests faers_mapk_rtk_safety.py

uv run --python 3.12 --with rdkit --with numpy --with scipy --with pandas \
  --with matplotlib --with pillow make_shp2_figures.py

uv run --python 3.12 --with markdown --with pymupdf build_pdf.py
```

## License

MIT License — see [LICENSE](LICENSE).
