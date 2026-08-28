# HealthConnect Clinic: Patient No-Show Prediction

Machine Learning Engineering track work for the **AnalystLab Africa Experience Lab**.

HealthConnect Clinic is a fictional healthcare provider losing appointment capacity to missed appointments. This repository holds the design and, from Week 5 onwards, the implementation of a system that predicts which upcoming appointments are at risk of being missed, so the clinic can direct its limited outreach capacity where it will make the most difference.

The system is a prioritisation aid. It makes no clinical judgement and it never influences whether a patient can book.

---

## Current status

| Week | Stage | Status |
| --- | --- | --- |
| 4 | Problem understanding and system design | Complete |
| 5 | Analysis and solution design | Not started |
| 6 | Development | Not started |
| 7 | Testing and refinement | Not started |
| 8 | Final presentation | Not started |

### Week 4 deliverables

- [ML System Design Document](docs/ML_System_Design_Document.md) ([PDF](docs/ML_System_Design_Document.pdf))
- [Week 4 Project Summary](docs/Week4_Project_Summary.md) ([PDF](docs/Week4_Project_Summary.pdf))
- [System architecture diagram](docs/diagrams/architecture.png)
- [ML workflow diagram](docs/diagrams/ml_workflow.png)
- [Data profiling script](src/profile_data.py)

No model has been trained. Week 4 is the foundation stage.

---

# Raw project resources
 
Supplied by AnalystLab Africa for the HealthConnect Experience Lab.
 
| File | Description |
| --- | --- |
| HealthConnect_Appointment_Data.csv | 5,000 fictional appointment records, 18 columns |
| HealthConnect_Data_Dictionary.xlsx | Variable definitions for the appointment dataset |
 
These files are read only and are never modified, per the Week 4 brief. Anything
derived from them is written to `data/processed/`.
 
The HealthConnect Clinic Knowledge Base is not held here. It is a Generative AI
track resource and falls outside the scope of this track.

---

## Problem framing

Supervised binary classification, one prediction per appointment, scored nightly for appointments in the next 14 days.

```
no_show = 1  where appointment_outcome == "No-Show"
no_show = 0  where appointment_outcome == "Attended"
```

The 263 cancelled appointments are excluded from training. A cancellation gives the clinic notice and the slot can be refilled, so it is a different event with a different cost. That leaves 4,737 labelled records with a no-show rate of 51.15 percent.

The output is a probability, not a label. No threshold is baked into the model artefact, so the clinic can change how much outreach it does without retraining anything. What staff consume is a daily worklist ranked by that probability and truncated at whatever outreach capacity exists.

---

## Key Week 4 findings

**The file is clean at the row level.** Five consistency rules hold across all 5,000 records, including that `booking_lead_days` matches the date arithmetic exactly and that `reminder_channel` is null if and only if no reminder was sent. Those rules became the specification for the pipeline's validation gate.

**The patient history columns do not hold up.** `previous_appointments` and `previous_no_shows` are documented as historical counts, but sorted within a patient by date they decrease in 1,397 of 3,304 transitions, and their correlation with a patient's chronological position is 0.004. They are drawn per row rather than accumulated per patient. This is why the architecture specifies one feature module shared by the training and scoring paths rather than two implementations that will eventually diverge.

**Patients repeat.** 5,000 appointments belong to 1,696 patients, so a random split would place the same patient on both sides. Evaluation uses a temporal holdout with patient-grouped cross-validation inside the training window.

**The signal is narrow.** Only `booking_lead_days` at 0.287 and `previous_no_shows` at 0.123 correlate meaningfully with the target. A feasibility probe reached roughly 0.68 ROC-AUC against 0.53 for a stratified dummy. Enough for a useful ranked worklist, not enough for confident statements about an individual patient.

Full detail, including the risk register and the ethical boundaries the system operates under, is in the [design document](docs/ML_System_Design_Document.md).

---

## Repository layout

```
HealthConnect/
├── data/
│   ├── raw/                      Original project resources, read only, never modified
│   └── processed/                Derived datasets (populated from Week 5)
├── docs/
│   ├── ML_System_Design_Document.md    Week 4 track deliverable
│   ├── ML_System_Design_Document.pdf
│   ├── Week4_Project_Summary.md        Week 4 summary deliverable
│   ├── Week4_Project_Summary.pdf
│   ├── build_pdf.py                    Rebuilds the PDFs from the markdown sources
│   ├── print.css                       Print stylesheet
│   └── diagrams/
│       ├── architecture.dot            Diagram sources
│       ├── architecture.png
│       ├── ml_workflow.dot
│       └── ml_workflow.png
├── notebooks/                    Exploration (from Week 5)
├── src/
│   └── profile_data.py           Reproduces every figure quoted in the design document
├── requirements.txt
└── README.md
```

Markdown is the source of truth for both documents. The PDFs are generated artefacts.

---

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Reproduce every figure quoted in the design document
python3 src/profile_data.py

# Rebuild the PDF deliverables from their markdown sources
# (also needs pandoc, wkhtmltopdf and graphviz on the system)
python3 docs/build_pdf.py
```

To regenerate the diagrams after editing a `.dot` source:

```bash
cd docs/diagrams
dot -Tpng -Gdpi=180 architecture.dot -o architecture.png
dot -Tpng -Gdpi=180 ml_workflow.dot -o ml_workflow.png
```

---

## Data

The dataset is fictional and anonymised, supplied as a project resource. 5,000 appointment records across 1,696 patients, spanning 1 January 2025 to 30 June 2026.

Original files in `data/raw/` are never modified. Anything derived is written to `data/processed/`.

A note on interpreting results: the data is synthetic, and its 51.15 percent no-show rate is roughly double the upper end of published clinic figures. The engineering transfers to a real setting; the numbers do not.

---

## Week 5 focus

1. Full exploratory analysis on the 4,737 labelled records, including the monthly volume distribution needed to confirm the temporal split date.
2. As-of recomputation of the history features, with the gap against the supplied columns quantified.
3. Temporal holdout and patient-grouped cross-validation folds built and verified.
4. Both mandatory baselines established: random ordering, and ranking by prior no-shows alone.
5. Logistic regression fitted end to end through a single saved pipeline object, plus the feature parity test.
6. First fairness report across age band and gender.

---

## Author

Gabriel Effangha
Machine Learning Engineering track, AnalystLab Africa Experience Lab
