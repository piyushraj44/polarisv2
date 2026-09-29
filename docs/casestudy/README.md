# POLARIS technical case study

`POLARIS_Technical_Case_Study.pdf`, 55 pages, A4.

A hybrid document: an Antarctic case study, an engineering dossier, a research
write-up, an architecture document and a deployment roadmap. Written for
hackathon judges, professors, technical reviewers and future contributors.

## Rebuilding

```bash
python figures.py      # 12 data figures -> fig/*.png
python build_pdf.py    # the PDF
```

`build_pdf.py` regenerates only the document; run `figures.py` first if the
model artefacts have changed.

## Why it cannot drift from the code

Every quantitative claim is read at build time from

- `exports/model_registry.csv`
- `exports/seaice_evaluation_by_lead.csv`, `seaice_skill_by_lead.csv`,
  `seaice_ensemble_spread.csv`
- `exports/iceberg_drift_summary.csv`, `iceberg_drift_feature_importance.csv`
- `exports/route_scenarios.csv`
- `frontend/data/presentation.json`

Nothing is typed in by hand. Retrain the models, re-run `scripts.export_csv`
and `scripts.export_presentation`, rebuild, and the document updates itself.

## Files

| File | What it is |
|---|---|
| `build_pdf.py` | Document content. Prose plus structural calls. |
| `layout.py` | Typography, page furniture, flowables, the cover. |
| `diagrams.py` | 13 vector diagrams drawn with `reportlab.graphics`. |
| `figures.py` | 12 matplotlib data figures, all from real artefacts. |
| `fig/` | Generated 300 dpi PNGs. Regenerable. |

## Conventions the document enforces

**Provenance.** Every claim that could be mistaken for something it is not
carries one of three labels: HISTORICAL FACT, MODEL-DERIVED or HYPOTHETICAL.

**Current against future.** CURRENTLY IMPLEMENTED, PROTOTYPE CAPABILITY,
EXPERIMENTAL, PLANNED / FUTURE and CURRENT LIMITATION are used consistently.
Diagrams describing unbuilt architecture carry a PLANNED banner in the artwork
itself, not only in the caption.

**No invented numbers.** No accuracy figure, dataset size, latency, cost or
saving appears unless it was produced by a run of this project's code or taken
from a cited source. That is why the document contains no fuel-saving
percentage, no cost-of-delay figure and no market sizing.

**No em dashes**, matching the rest of the project's written material.

## Dependencies beyond the project requirements

```bash
pip install reportlab pyphen
```

`pyphen` is optional; without it justified text still sets, just with looser
word spacing. Fonts are Cambria, Calibri and Consolas, read from
`C:/Windows/Fonts`. On a non-Windows machine, edit `_FACES` in `layout.py`.
