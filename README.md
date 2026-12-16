# Protein Representations Under Controlled Evaluation

Author: Athina Kanellatou | kanellatouathina@gmail.com | https://github.com/athena-kanellatou

A small, bounded audit of **frozen ESM-2 (8M)** on exclusive nucleus vs cytoplasm annotations from the published DeepLoc 2.0 SwissProt training/validation data. The aim is readout dependence, not demonstrated native function understanding or biosecurity protection.

## Reproduce

Python 3.12, CPU; allow approximately 1 GB disk for dependencies and downloaded files beyond the base Python environment (PyTorch may require more transiently). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python study.py download
python study.py prepare
python study.py pilot
python pilot_checks.py
python study.py embed
python study.py evaluate
python study.py figures
python -m unittest discover -s tests -v
python verify_results.py
python make_report.py
```

On Windows use PowerShell activation or WSL. Network access is needed for downloads only. Full evaluation reads only the stored cohort/splits and aligned pooled features; no GPU or API is required. Results are saved under `results/`; figures under `figures/`. Full reruns overwrite generated files; preserve existing results if exploring. The cohort CSV and raw embeddings are not distributed; accession IDs, split assignments, source hash, metrics and prediction summaries are included. Input data and weights are fetched independently.

## Protocol

Protocol frozen locally before evaluation; not external preregistration. See protocol.json and METHODS.md. Nucleus=1, cytoplasm=0; exactly one of ten DeepLoc localisation labels observed. This is classification of exclusive annotations, not proof of actual exclusive biological localisation. Length 50–350, canonical residues only, up to 40 randomly selected records per label/official partition. No truncation. All three baselines and both ESM layers evaluated on identical examples within a split. Standard split is diagnostic and has different test examples; use no paired inferential claim across splits.

## Status and scope

Consult `results/status.json` and the research note for what actually ran. Unit tests use explicit synthetic fixtures; their outcomes are not biological evidence. The primary intervention is in the standardized pooled final-layer embedding space after frozen extraction. It is not activation patching or intervention inside the native LM. No retraining occurs during interventions. Intermediate forward-pass intervention is not part of this study.

Development assistance: an AI assistant helped design, implement, run, analyse, and draft the study. The named investigator should review the code, rerun it and verify all claims before publishing; the assistant is not an author.

The intervention prediction `test_index` is the zero-based row position in the grouped test subset of `cohort_manifest.csv`, retaining manifest order. Random direction rows are repeated views of the same examples, not independent samples. The included test-log and pilot-check file record independently executed integrity checks.

## Findings from the executed study

398 real proteins; 373 alignment-audit components. The primary grouped test contains 80 proteins in 72 components. Layer 6 macro-F1 0.723, composition 0.672; paired difference +0.052 (95% component-bootstrap interval -0.036 to +0.154), **inconclusive incremental performance**. Layer 3 scored 0.687. Random-test layer 3/6 scored 0.749/0.712; test cohorts differ, so no paired split conclusion. At strength 0.5, targeted vs mean matched random macro-F1 0.722/0.723 (difference -0.001, interval -0.039 to +0.036). Mean absolute probability change 0.0545/0.0022; 2.5%/0% flip rate. Full target projection forces the learned intercept and F1 0.333; this is expected by construction. See report and raw outputs, including null/inconclusive findings.
