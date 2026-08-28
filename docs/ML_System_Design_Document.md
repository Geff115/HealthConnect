# ML System Design Document

## HealthConnect Clinic: Patient No-Show Prediction System

- **Programme:** AnalystLab Africa Experience Lab, Week 4
- **Track:** Machine Learning Engineering
- **Author:** Gabriel Effangha
- **Version:** 1.0
- **Date:** 28 August 2026

---

## 1. Document Control

| Item | Detail |
| --- | --- |
| Project | HealthConnect Clinic Experience Lab |
| Project title | Improving Patient Appointment Attendance and Healthcare Support Using Data and AI |
| Week | 4, Problem Understanding |
| Track | Machine Learning Engineering |
| Deliverable | ML System Design Document |
| Resources used | HealthConnect_Appointment_Data.csv, HealthConnect_Data_Dictionary.xlsx |
| Status | Design only. No model is trained, tuned or deployed at this stage. |

### Scope of this document

Week 4 is the foundation stage. This document defines the machine learning problem, the input and output contract, the system architecture, the workflow, the dependencies, and the constraints that will shape development from Week 5 onwards. It does not present a finished model.

One measurement is included that goes slightly beyond pure design. Section 4.6 reports a small feasibility probe run against the supplied data. It is included because a system design that asserts a solution is buildable, without first checking that the data can support one, is an unverified claim. The probe is a check on the design, not a modelling result.

---

## 2. ML Problem Overview

### 2.1 Business context

HealthConnect Clinic operates appointment-based services and is losing capacity to missed appointments. The operational consequences named in the project brief are unused appointment slots, weak visibility into why patients miss appointments, and administrative load from repetitive patient enquiries.

The central project question is how the clinic can use data and AI to reduce missed appointments and improve the patient support experience. That question spans several tracks. The Generative AI track addresses the enquiry load through a Healthcare Information Assistant. This document addresses the first half only: producing a reliable, reproducible prediction of which upcoming appointments are at risk of being missed, so that the clinic can direct its limited outreach effort where it is most likely to change the outcome.

### 2.2 What the machine learning component is responsible for

The system is a ranking and prioritisation tool. It does not decide anything on its own.

In scope:

- Estimating, for each scheduled appointment, the probability that the patient will not attend.
- Producing a daily ranked worklist of upcoming appointments ordered by that probability.
- Recording every prediction alongside the model version that produced it, so that decisions can be audited afterwards.

Out of scope:

- Any clinical judgement. The system says nothing about a patient's condition, treatment or urgency.
- Any decision to refuse, deprioritise or delay a booking. Section 13 covers why this boundary is non-negotiable.
- Automated messaging. The system produces a worklist. A person or an existing reminder service acts on it.

### 2.3 Problem framing

Supervised binary classification, one prediction per appointment, made at or after booking and before the appointment date.

Framing it as a ranking problem rather than a hard classification problem is a deliberate choice. The clinic has a finite number of staff hours for reminder calls and follow-up. A model that labels 51 percent of all appointments as high risk is operationally useless, because that is more outreach than any clinic can perform. What the clinic can use is an ordering, so that whatever outreach capacity exists on a given day is spent on the appointments most likely to be missed. This choice drives the evaluation plan in Section 6.3.

### 2.4 Target variable and outcome handling

The source column is `appointment_outcome`, which takes three values.

| Outcome | Records | Share of file |
| --- | --- | --- |
| No-Show | 2,423 | 48.46% |
| Attended | 2,314 | 46.28% |
| Cancelled | 263 | 5.26% |
| **Total** | **5,000** | **100%** |

The target is defined as:

```
no_show = 1  where appointment_outcome == "No-Show"
no_show = 0  where appointment_outcome == "Attended"
```

**Cancellations are excluded from training and evaluation.** The reasoning is operational rather than statistical. A cancellation gives the clinic notice, which means the slot can be released and refilled. A no-show does not, and the slot is lost. Those are different events with different costs, and collapsing a cancellation into either class would misrepresent it. Modelling all three as a multi-class problem was considered and rejected: the cancelled class is 5.26 percent of records, so a three-class model would spend capacity on a small class while diluting the metric that matters.

Excluding cancellations leaves **4,737 labelled records with a no-show rate of 51.15 percent**.

Cancellations still have to be handled by the system, and the design handles them at two points. At labelling time, the pipeline filters them out of the training set. At serving time, the question does not arise: the prediction is generated while the appointment is still open, before any outcome exists. If the patient subsequently cancels, the appointment is removed from the outreach worklist and the prediction is retired unused. This is recorded rather than discarded, because the rate at which predictions are retired by cancellation is itself something the monitoring layer should watch.

### 2.5 Prediction timing

Predictions are generated by a nightly batch job covering appointments scheduled in the next 14 days. Each appointment is scored once per night until it is either attended, missed or cancelled, so a prediction refreshes as the appointment date approaches and as the patient's history changes.

Batch scoring rather than a real-time API is a considered choice for this problem. Outreach is a scheduled clinic activity, not an interactive one, so there is no user waiting on a response. Batch scoring is simpler to operate, simpler to reproduce, and simpler to audit, and it removes an entire class of latency and availability requirements that this use case does not have. A real-time endpoint would only be justified if the clinic later wanted a risk score displayed inside the booking screen at the moment of booking, and Section 9 notes that as a possible extension rather than a starting point.

### 2.6 Success criteria

Model level:

- The ranking must beat two baselines by a clear margin: a random ordering, and a simple rule that ranks by `previous_no_shows` alone. Beating a random ordering shows the model works. Beating the single-feature rule shows the model is worth building at all, and this is a genuine risk given the signal concentration described in Section 4.5.
- Performance must hold on a temporal holdout, not just on a random split.
- Performance must be stable across age bands and gender categories, monitored as a fairness check.

Business level, stated as measurable criteria rather than as targets, because setting a numeric target would require cost and capacity data the clinic has not supplied:

- The share of actual no-shows that appear in the top-ranked appointments the clinic actually contacts.
- The change in the no-show rate among contacted patients relative to a comparable group who were not contacted.

The second criterion needs a holdout group at deployment time. That is a design requirement, not an afterthought, and it is recorded in the dependency list in Section 7.

---

## 3. Input and Output Definition

### 3.1 Input contract

One record per appointment. The `Available at prediction time` column is the governing constraint: a field can only be used as a model input if its value is known before the appointment takes place.

| Field | Type | Source | Available at prediction time | Role |
| --- | --- | --- | --- | --- |
| appointment_id | string | Booking system | Yes | Identifier, not a feature |
| patient_id | string | Booking system | Yes | Join key and grouping key, not a feature |
| age | integer | Patient registry | Yes | Feature |
| gender | category | Patient registry | Yes | Fairness monitoring only, not a feature |
| appointment_type | category | Booking system | Yes | Feature |
| booking_date | date | Booking system | Yes | Derivation source |
| appointment_date | date | Booking system | Yes | Derivation source |
| appointment_day | category | Derived | Yes | Feature |
| appointment_time | category | Booking system | Yes | Feature |
| booking_lead_days | integer | Derived | Yes | Feature |
| previous_appointments | integer | Patient history service | Yes, with the caveat in 4.4 | Feature |
| previous_no_shows | integer | Patient history service | Yes, with the caveat in 4.4 | Feature |
| reminder_sent | category | Reminder service | Conditional, see note | Feature |
| reminder_channel | category | Reminder service | Conditional, see note | Feature |
| distance_to_clinic_km | float | Patient registry | Yes | Feature |
| waiting_time_minutes | float | Booking system | Assumed yes, see 10.2 | Feature |
| appointment_outcome | category | Booking system | No, this is the label | Target |

Note on reminder fields: whether a reminder has been sent depends on when the prediction is made. If the clinic sends reminders 48 hours in advance and the model scores an appointment 10 days out, `reminder_sent` will be No simply because the reminder is not due yet, not because the patient will not receive one. Using the field naively teaches the model that appointments far in the future are unreminded, which is an artefact of timing rather than a real effect. The training pipeline must therefore construct these fields as of the scoring date, and this is flagged as a risk in Section 12.

### 3.2 Fields excluded from the feature set, and why

| Field | Reason for exclusion |
| --- | --- |
| appointment_id | Unique per row. Carries no signal and invites memorisation. |
| patient_id | Retained as the grouping key for splitting and the join key for history lookup, but never fed to the model. As a feature it would let the model memorise individual patients rather than learn transferable patterns. |
| booking_date, appointment_date | Raw dates are not used directly. They are the source for `booking_lead_days`, `appointment_day` and any future seasonality features. Feeding raw dates would let the model fit to a specific calendar window that will not recur. |
| age_group | Fully determined by `age`, verified across all 5,000 records. Redundant, and the banded version discards information that the continuous version keeps. Retained for reporting and fairness slicing. |
| gender | Excluded on two grounds. Empirically it carries essentially no signal: the no-show rate is 51.10 percent for female patients and 51.50 percent for male patients, a gap of 0.4 percentage points. Ethically, a healthcare prioritisation system should not condition its outputs on a protected attribute when that attribute adds nothing. The field is retained outside the feature set so that fairness across gender can still be measured. |

### 3.3 Output contract

One record per scored appointment, written to the prediction store.

```json
{
  "appointment_id": "HC-04217",
  "patient_id": "P-1031",
  "appointment_date": "2026-07-14",
  "scored_at": "2026-07-01T02:15:00Z",
  "no_show_probability": 0.7412,
  "rank_within_day": 8,
  "model_version": "no-show-clf-v1.2.0",
  "feature_snapshot_id": "fs-2026-07-01",
  "data_version": "curated-2026-06-30"
}
```

Three points about this schema are load bearing.

`no_show_probability` is a continuous score, not a label. No threshold is baked into the model artefact. The cut-off is an operational parameter owned by the clinic and applied downstream, which means the clinic can change how much outreach it does without retraining anything.

`rank_within_day` is what the outreach worklist actually consumes. It is the operational output; the probability is the supporting detail.

`model_version`, `feature_snapshot_id` and `data_version` are stored on every single prediction. Without them, a prediction cannot be reproduced after the fact, and a system that cannot explain why it said what it said six months ago is not one a healthcare provider should rely on.

### 3.4 How the output is consumed

The worklist is ordered by descending probability and truncated at the clinic's stated daily outreach capacity. Staff work down the list. The intervention is supportive: a reminder, a confirmation call, an offer to reschedule, or an offer of a telehealth alternative where the service allows it. Section 13 sets out what the intervention must never be.

---

## 4. Initial Data Assessment

### 4.1 Dataset overview

| Property | Value |
| --- | --- |
| Records | 5,000 |
| Columns | 18 |
| Unique patients | 1,696 |
| Appointments per patient | 1 to 9, mean 2.95, median 3 |
| Appointment date range | 1 January 2025 to 30 June 2026 |
| Booking date range | 7 November 2024 to 27 June 2026 |
| Duplicate rows | 0 |
| Duplicate appointment_id | 0 |
| Labelled records after removing cancellations | 4,737 |
| No-show rate on the labelled set | 51.15% |

The repeated-patient structure is the first thing with architectural consequences. With 5,000 appointments across 1,696 patients, a naive random train and test split places the same patient on both sides of the split. The model can then learn a patient's individual tendency during training and be rewarded for recalling it at test time, producing an evaluation score that will not survive contact with a new patient. The splitting strategy in Section 6.2 exists to prevent this.

### 4.2 Completeness

| Column | Missing | Share | Assessment |
| --- | --- | --- | --- |
| reminder_channel | 1,366 | 27.3% | Not missing data. These are exactly the 1,366 records where `reminder_sent` is No, verified with no exceptions in either direction. The absence carries meaning. |
| distance_to_clinic_km | 90 | 1.8% | Genuinely missing. Spread proportionally across outcomes, consistent with missing at random. |
| waiting_time_minutes | 60 | 1.2% | Genuinely missing. Same pattern. |

All other columns are complete.

The `reminder_channel` case has a concrete engineering consequence. Imputing it would be wrong, because there is no true value to recover: no reminder was sent, so no channel exists. The correct handling is to encode the absence as an explicit `None` category and let the model use it. Treating this as ordinary missingness and imputing the most frequent channel would fabricate 1,366 reminders that were never sent.

For the two genuinely missing columns, median imputation fitted on the training split only is adequate at these rates. The imputer is part of the pipeline object, not a preprocessing step run beforehand, so that the same fitted values are applied identically at training and at scoring time.

### 4.3 Internal consistency

Five consistency rules were checked against all 5,000 records. All five hold without exception.

| Rule | Result |
| --- | --- |
| `booking_lead_days` equals `appointment_date` minus `booking_date` | 5,000 of 5,000 match, no negative values |
| `appointment_day` equals the weekday of `appointment_date` | 5,000 of 5,000 match |
| `age_group` is the correct band for `age` | 5,000 of 5,000 match |
| `previous_no_shows` never exceeds `previous_appointments` | 0 violations |
| `reminder_channel` is null if and only if `reminder_sent` is No | 0 violations |

This is a well-formed file at the row level, and the derived columns are trustworthy. These same five rules become the validation gate described in Section 5, applied to every future extract.

### 4.4 Integrity finding: the patient history columns

The one serious data problem is not visible at the row level.

`previous_appointments` and `previous_no_shows` are described in the data dictionary as historical counts for the patient. If they were, then sorting a patient's appointments by date should show `previous_appointments` increasing, or at least never decreasing. It does not.

- Across 3,304 within-patient chronological transitions, `previous_appointments` **decreases in 1,397 of them**, or 42.3 percent.
- The correlation between a patient's chronological position in their own appointment sequence and their `previous_appointments` value is **0.004**, where a genuine cumulative count would be strongly positive.

A worked example. Patient P-1399 has nine appointments. In date order, `previous_appointments` reads 1, 4, 2, 2, 5, 4, 0, 2, 1.

These values are drawn per row rather than accumulated per patient. They are an artefact of how the synthetic dataset was generated.

This matters more for this track than it would for an analysis track, because it creates a training and serving skew problem. At training time the values come from the file. At serving time, the only honest source for a patient's history is a query against the appointment history table. Those recomputed values will not match the training values, so a model trained on the file's version of history would receive systematically different inputs the moment it went live.

The design response has three parts.

1. **A single feature computation path.** The patient history service in the architecture computes these features from the curated appointment table using one implementation, used by both the training pipeline and the scoring job. Neither path reads the history columns from a raw extract.
2. **Recompute rather than trust.** For Week 5 onwards, the recommendation is to derive `previous_appointments` and `previous_no_shows` from the appointment log using an as-of cut-off at the booking date of the appointment being predicted, and to compare the recomputed values against the supplied ones. The comparison is worth documenting, because it quantifies exactly how far the supplied values are from a defensible history feature.
3. **Report the supplied version as a limitation.** If the recomputation is done, Week 5 results will not be directly comparable to any baseline built on the raw columns. That discontinuity should be stated rather than smoothed over.

There is a second-order consequence worth naming. Because these columns were generated alongside the outcome rather than derived from it, they still correlate with the target in this file, and any model trained on them will look like it is using patient history when it is not. The apparent predictive value is a property of the data generator, not of patient behaviour.

### 4.5 Signal assessment

Point-biserial correlation with the binary no-show target, cancellations excluded.

| Feature | Correlation |
| --- | --- |
| booking_lead_days | 0.287 |
| previous_no_shows | 0.123 |
| distance_to_clinic_km | 0.065 |
| previous_appointments | 0.042 |
| age | -0.028 |
| waiting_time_minutes | -0.004 |

No-show rate by categorical field:

| Field | Breakdown |
| --- | --- |
| reminder_sent | No 54.63% (n=1,285), Yes 49.86% (n=3,452) |
| reminder_channel | SMS 47.98% (n=1,907), Email 50.99% (n=506), WhatsApp 52.74% (n=1,039), none sent 54.63% (n=1,285) |
| appointment_type | Follow-up 54.17%, Diagnostic Test 52.03%, Specialist Consultation 50.47%, General Consultation 49.14% |
| appointment_time | Evening 52.65%, Afternoon 51.19%, Morning 50.66% |
| age_group | 55-64 53.00%, 25-34 52.93%, 18-24 52.41%, 35-44 51.43%, 45-54 51.07%, 65+ 48.07% |

`previous_no_shows` is monotonic, which is the most behaviourally plausible relationship in the dataset:

| previous_no_shows | No-show rate | n |
| --- | --- | --- |
| 0 | 46.30% | 2,745 |
| 1 | 55.87% | 1,482 |
| 2 | 62.05% | 419 |
| 3 | 69.74% | 76 |
| 4 | 66.67% | 12 |
| 5 | 100.00% | 3 |

Two conclusions follow.

First, the usable signal is concentrated in two features. `booking_lead_days` dominates, `previous_no_shows` contributes, and everything else sits close to noise. This makes the single-feature baseline in Section 2.6 a serious comparison rather than a formality.

Second, the reminder effect points in the expected direction and SMS performs best, which is directly relevant to the clinic's stated goal. It is also confounded, because the decision to send a reminder was not random. This dataset can suggest that reminders help; it cannot establish that they cause attendance. That distinction belongs in the Week 5 analysis, not in a claim to the client.

### 4.6 Feasibility probe

A short check was run to establish whether the data supports a useful model before committing to an architecture. Patient-grouped 80/20 split, seed 42, cancellations excluded, no tuning, default scikit-learn settings, preprocessing fitted on the training split only.

| Model | ROC-AUC | PR-AUC | Recall | F1 |
| --- | --- | --- | --- | --- |
| Stratified dummy | 0.531 | 0.517 | 0.551 | 0.540 |
| Logistic Regression | 0.682 | 0.660 | 0.663 | 0.642 |
| Gradient Boosting | 0.676 | 0.653 | 0.661 | 0.644 |

Test set of 966 appointments, base rate 50.0 percent.

The reading is that a genuine but modest signal exists. Roughly 0.68 ROC-AUC is enough to build a ranked worklist that is meaningfully better than working through appointments in booking order, and it is nowhere near enough to make confident statements about an individual patient. The system design reflects that honestly: a prioritisation aid, not an authority.

It is also notable that gradient boosting does not beat logistic regression here. With signal concentrated in two features and no strong interactions, added model capacity has little to work with. Week 5 should therefore start from a linear baseline and require any more complex model to earn its place.

---

## 5. High-Level System Architecture

<img src="diagrams/architecture.png" alt="HealthConnect no-show prediction system architecture" width="640">

### 5.1 Component walkthrough

**1. Source systems.** The booking system holds appointments and patient demographics. The reminder service holds channel and send status. The project brief instructs that clinic information must not be invented, so these are described generically as the systems the supplied columns must have come from. Their real names, interfaces and refresh behaviour are open dependencies listed in Section 7.

**2. Data layer.** A scheduled ingestion job pulls an extract. Every extract passes a schema and quality validation gate before it is admitted, applying the five consistency rules from Section 4.3 plus column presence, type and range checks. An extract that fails is quarantined and raises an alert rather than being silently repaired. The curated appointment table is append only and versioned, so any training run can be reproduced against the exact data that produced it.

**3. Feature layer.** One transformation module, used by both the training pipeline and the scoring job. This is the direct architectural answer to the finding in Section 4.4, and the reason it is a single module rather than two matching implementations is that two implementations will eventually stop matching. The patient history service sits alongside it and computes history features from the curated table with an as-of cut-off, so that a feature describing a patient's past never includes information from after the appointment being predicted.

**4. Training.** Runs offline on a schedule or on demand. It splits, fits, evaluates, and runs fairness checks. A model reaches the registry only if it meets the promotion criteria in Section 8. The registry stores the artefact together with its metrics, its data version and its seed.

**5. Serving.** A nightly job scores appointments in the next 14 days, writes them to the prediction store, and produces the ranked worklist. The scoring job loads an approved model version from the registry; it never loads whatever was trained most recently.

**6. Monitoring and feedback.** Input drift, score distribution drift and, once appointments resolve, realised performance. Outcomes flow back into the curated table, which is what makes retraining possible and also what makes performance measurable. Retraining is triggered on a schedule or when a monitored threshold is breached.

### 5.2 The feedback loop needs stating explicitly

Once the clinic acts on the predictions, the outcomes it observes are no longer outcomes the model was trained on. High-risk patients get called; some of them attend because they were called. The model's own predictions change the data it will later be retrained on.

Left unhandled, the model appears to get worse over time precisely because the intervention is working. Section 2.6 requires a holdout group of unprocessed appointments at deployment, and this is why: without it, model performance and intervention effectiveness cannot be separated. This is a design requirement carried into Week 5, not a detail to resolve later.

---

## 6. Proposed ML Workflow

<img src="diagrams/ml_workflow.png" alt="ML workflow stages" width="330">

### 6.1 Stage detail

| Stage | Input | Output | Notes |
| --- | --- | --- | --- |
| 1. Ingest | Source extract | Immutable raw copy with a content hash | Originals are never modified, per the brief's resource instructions |
| 2. Validate | Raw copy | Pass or quarantine, plus a validation report | Section 4.3 rules, enforced automatically |
| 3. Label | Validated extract | Labelled set of 4,737 records | Cancellations filtered here, count logged |
| 4. Split | Labelled set | Train, validation and temporal test sets | Section 6.2 |
| 5. Transform | Split sets | Fitted pipeline plus feature matrices | Fitted on training data only |
| 6. Train | Feature matrices | Candidate models | Baselines first |
| 7. Evaluate | Candidates plus holdout | Metrics and fairness report | Section 6.3 |
| 8. Register | Selected model | Versioned artefact with full metadata | Section 8 |
| 9. Score | Approved model plus upcoming appointments | Predictions and ranked worklist | Nightly |
| 10. Monitor | Predictions plus realised outcomes | Drift and performance reports | Feeds the retraining trigger |

### 6.2 Splitting strategy

Two forms of leakage are possible here and they pull in different directions.

Patient leakage comes from the same patient appearing in both training and test, which the repeated-patient structure in Section 4.1 makes likely under a random split. Temporal leakage comes from training on appointments that occurred after the ones being tested, which flatters the model relative to production, where only the past is available.

The proposal is a temporal holdout as the primary evaluation, with patient-grouped cross-validation inside the training window for model selection.

The temporal holdout takes priority because it is the honest simulation of production: the system will always be predicting forward from a fixed point. Patient-grouped cross-validation inside the training period handles identity leakage during model selection, where the temporal ordering matters less. The two mechanisms together cover both risks without either one being compromised.

A concrete cut is proposed for Week 5: train on appointments up to 31 December 2025 and hold out the January to June 2026 appointments. That gives roughly a twelve-month training window and a six-month forward test. The exact cut should be confirmed against the monthly volume distribution once it is examined, and the seed for all grouped splits is fixed at 42.

### 6.3 Evaluation plan

The metric set follows from the ranking framing in Section 2.3.

**Primary selection metric: PR-AUC.** It summarises ranking quality across all operating points without requiring a threshold, which suits a system where the threshold is an operational parameter the clinic controls.

**Primary operational metric: recall at capacity.** Given that the clinic can contact K appointments per day, this is the share of actual no-shows that appear in the top K. Actual staff capacity is not known and inventing it would breach the brief's instruction not to fabricate clinic information, so this will be reported across a range of plausible capacities expressed as a percentage of daily appointment volume, for example the top 10, 20 and 30 percent. The clinic can then read off the value that matches its real capacity.

**Supporting metrics.** ROC-AUC for comparison against published work and against the feasibility probe. Brier score for calibration, which matters if the clinic ever wants to reason about the probabilities themselves rather than just the ordering. Recall and precision reported at whichever thresholds are shortlisted.

**Accuracy is excluded from decision making.** At a 51.15 percent base rate, always predicting no-show scores 51 percent accuracy while being useless. It may be reported for completeness but will not be used to select a model.

**Mandatory baselines.** Random ordering, and ranking by `previous_no_shows` alone. Given the signal concentration in Section 4.5, if the trained model cannot clearly beat the single-feature rule, the correct recommendation to the client is the rule, and the design should be honest enough to say so.

**Fairness slices.** Every reported metric is also broken out by age band and gender. Gender is not a model input, but performance disparity across gender can still occur through correlated features, and it can only be caught by measuring it.

---

## 7. Key Dependencies

### Data dependencies

| Dependency | Status | Impact if unmet |
| --- | --- | --- |
| Ongoing extract from the booking system | Assumed, not confirmed | Without a refresh path, the system is a one-off analysis and cannot be retrained |
| Access to the full appointment history for as-of feature computation | Required, not confirmed | The fix for Section 4.4 is not implementable; history features stay unreliable |
| Reminder send timestamps, not just send status | Not present in the supplied data | The timing artefact in Section 3.1 cannot be corrected |
| Realised outcomes fed back after appointments | Required | No monitoring, no retraining, no measurement of business impact |

### Model dependencies

| Dependency | Note |
| --- | --- |
| Python 3.11, pandas, scikit-learn, joblib | Pinned in requirements.txt with exact versions |
| The fitted pipeline object | Preprocessing and estimator saved as one artefact. Saving the estimator alone is the most common cause of training and serving skew |
| Fixed random seeds | 42 throughout, consistent with earlier work in this programme |

### System dependencies

| Dependency | Note |
| --- | --- |
| A scheduler for the nightly job | Cron is sufficient at this volume |
| Storage for the curated table, registry and prediction store | Any versioned store. Volume is small enough that this is not a constraint |
| A destination for the ranked worklist | The interface staff actually use. Not yet defined |

### Organisational dependencies

| Dependency | Note |
| --- | --- |
| Stated daily outreach capacity | Needed to set the operating threshold. Currently unknown |
| Agreement on the intervention policy | Section 13. Needed before any deployment |
| A holdout group of uncontacted appointments | Needed to measure business impact at all |

---

## 8. Reproducibility, Version Control and Model Management

The requirement is that any prediction the system ever made can be reproduced from stored artefacts.

**Code.** Git, one repository, conventional commits. Notebooks are used for exploration; anything that runs in a pipeline lives in `src/` as a module with tests. No pipeline step depends on a notebook having been run in a particular order.

**Data.** Raw extracts are immutable and content-hashed. The curated table is append only. Every training run records the data version it consumed. Original project resources are never modified, per the brief.

**Environment.** `requirements.txt` with pinned exact versions, and the Python version recorded alongside.

**Configuration.** Split dates, seeds, feature lists and thresholds live in a version-controlled config file, not scattered through the code. A change in how the model is trained should be a visible diff.

**Experiments.** Each run writes a JSON record containing the config, the data version, the metrics, the seed and the git commit. A tracking tool such as MLflow is a reasonable upgrade, but at this scale a structured file per run is enough and adds no operational dependency. Choosing the smaller tool deliberately is part of the design.

**Model registry.** Each registered version stores the pipeline artefact, its metrics on the temporal holdout, its fairness report, the data version, the seed, the git commit, and a short model card covering intended use and known limitations.

**Promotion criteria.** A new version reaches production only if it beats the incumbent on PR-AUC on the temporal holdout, shows no fairness regression beyond an agreed tolerance on any monitored slice, and passes the pipeline test suite. Failing any one of these blocks promotion. Since the current incumbent is nothing, the first model must beat both baselines from Section 6.3 to be promoted at all.

**Rollback.** Because every prediction stores its `model_version`, reverting is a matter of pointing the scoring job at the previous registered version. No retraining is required to roll back.

---

## 9. Initial Implementation Approach

The sequence is deliberately conservative: get a correct, reproducible pipeline working end to end on a weak model before trying to improve the model. A better model inside a pipeline that cannot be reproduced is worth less than a weak model inside one that can.

**Phase 1, Week 5, Analysis and Solution Design.** Full exploratory analysis on the labelled set. Implement the as-of history recomputation from Section 4.4 and quantify the gap against the supplied columns. Build the temporal split and confirm the cut date against monthly volumes. Establish both baselines. Fit a logistic regression end to end through a saved pipeline object.

**Phase 2, Week 6, Development.** Feature work driven by the Week 5 findings, focused on the reminder timing correction and on any interaction with `booking_lead_days`. Candidate models compared under the evaluation plan in Section 6.3. Fairness reporting produced as standard output rather than as a separate exercise.

**Phase 3, Week 7, Testing and Refinement.** Package the pipeline as runnable modules with a CLI. Tests for the validation gate, the feature module and the scoring path, including a specific test that training-time and serving-time features match for the same input. Threshold analysis across the capacity range. Model card and registry entry.

**Phase 4, Week 8, Final Presentation.** Monitoring specification, deployment runbook, and the final write-up.

**Stack.** Python, pandas, scikit-learn, joblib, pytest, Git and GitHub, YAML config, cron for scheduling.

**What is deliberately not in the stack.** No feature store, no orchestration framework, no container platform, no real-time serving. The workload is 5,000 historical records and a nightly batch of a few hundred appointments. Every one of those tools would add operational surface area that this problem does not need, and specifying them would be designing for an imagined scale rather than the actual one. The architecture in Section 5 is structured so that any of them can be substituted in later if volume grows, because the boundaries between ingestion, features, training and serving are already drawn.

**Possible extension.** If the clinic later wants a risk indicator inside the booking screen at the moment of booking, the shared feature module makes a real-time endpoint a small addition rather than a rebuild. It is noted as an option, not proposed for this project.

---

## 10. Assumptions

| # | Assumption | If wrong |
| --- | --- | --- |
| 10.1 | The supplied file is representative of the population the model would serve | The 51.15 percent no-show rate is far above published clinic rates of roughly 15 to 30 percent. Thresholds and capacity analysis tuned on this data would need full recalibration on real data |
| 10.2 | `waiting_time_minutes` is an expected wait for the slot, known at booking, rather than an observed wait | If it is observed, it is unavailable at prediction time and must be dropped. Low impact either way: its correlation with the target is -0.004 |
| 10.3 | The clinic can act on a ranked worklist within its existing staffing | If not, the model produces a list nobody works and delivers nothing |
| 10.4 | Missing distance and waiting time values are missing at random | Median imputation would introduce bias. The 1.8 and 1.2 percent rates limit the damage |
| 10.5 | The three appointment categories and other category sets are stable | New categories at serving time need handling. The pipeline uses `handle_unknown="ignore"` so they degrade rather than crash |
| 10.6 | Patient identifiers are stable across appointments | If they are reissued, history features silently break |
| 10.7 | The clinic will supply its outreach capacity before deployment | Without it, no operating threshold can be set and only capacity ranges can be reported |

---

## 11. Limitations

**The data is synthetic.** The brief states this. It means the relationships in it were designed rather than observed, and no finding here is evidence about real patient behaviour. The engineering is transferable; the coefficients are not.

**The base rate is not realistic.** A 51.15 percent no-show rate is roughly double the upper end of published clinic figures. Any cost or capacity reasoning built on it is illustrative only.

**Volume is small.** 4,737 labelled records with a six-month temporal holdout leaves a modest test set. Confidence intervals will be wide and small metric differences between models will not be meaningful. This is one more reason to prefer the simpler model when the gap is inside the noise.

**Signal is concentrated in two features.** Section 4.5. This limits the achievable ceiling and makes the single-feature baseline genuinely competitive.

**The history features are unreliable as supplied.** Section 4.4, the most serious limitation in this dataset.

**No cost data.** Unlike a commercial project where the cost of a wasted slot can be quantified, no cost figures have been supplied and the brief forbids inventing clinic information. This is why the evaluation plan uses capacity ranges rather than an expected-cost objective.

**No causal claim is available.** The reminder effect in Section 4.5 is observational and confounded by whatever process decided who received a reminder. The dataset cannot support a claim that reminders cause attendance.

---

## 12. Risk Register

| # | Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- | --- |
| R1 | Training and serving skew via the history features | High | High | One shared feature module; as-of recomputation; a test asserting feature parity between the two paths |
| R2 | Patient leakage inflating evaluation scores | High if unaddressed | High | Patient-grouped cross-validation and a temporal holdout, Section 6.2 |
| R3 | The reminder timing artefact in Section 3.1 teaches a false relationship | Medium | Medium | Construct reminder fields as of the scoring date; request send timestamps from the clinic |
| R4 | The model fails to beat the single-feature baseline | Medium | Medium | Made an explicit promotion gate. If it happens, recommend the rule and say so plainly |
| R5 | Feedback loop makes a working intervention look like model decay | High once deployed | Medium | Holdout group of uncontacted appointments, Section 5.2 |
| R6 | Thresholds tuned on a 51 percent base rate fail on real data | High | High | Report capacity ranges rather than a fixed threshold; recalibrate on real data before any live use |
| R7 | Predictions used to deny or deprioritise care | Low with policy, severe without | Severe | Written intervention policy agreed before deployment, Section 13 |
| R8 | Performance disparity across age or gender slices | Medium | High | Fairness reporting as a standard output and a promotion gate, not an audit run once |
| R9 | Source schema changes break the pipeline silently | Medium | Medium | Validation gate quarantines and alerts rather than repairing |
| R10 | Patient data handling in a healthcare context | Medium | High | Identifiers are already pseudonymised. Real deployment requires a data protection review outside this project's scope |

---

## 13. Ethical and Safety Considerations

This is a healthcare system, and the failure modes are not symmetric with a commercial one.

**The prediction must never restrict access to care.** A high no-show probability is a signal to offer more support, not less. It must not be used to refuse a booking, place a patient at the back of a queue, require prepayment, or flag a patient in any way visible to clinical staff as a reason to treat them differently. Written into the design because a ranked list of patients is a small step away from a ranked list of patients worth bothering with, and that step has to be closed deliberately.

**Overbooking needs a policy before it is considered.** Double-booking slots predicted to be missed is the obvious efficiency move and it transfers the cost of a wrong prediction onto the patient who did attend and now waits. If the clinic wants it, it needs an explicit policy with a cap and monitoring on realised wait times. It is not proposed here.

**The people the model finds hardest to predict may need the most help.** Patients with no appointment history have no history features, so the model has least to work with for exactly the patients who are newest to the clinic. Performance on the no-history group should be reported separately.

**Protected attributes.** Gender is excluded as an input for the reasons in Section 3.2. Age is retained because it is clinically meaningful for appointment behaviour and its correlation with the target is negligible at -0.028, so removing it costs nothing and it should be reviewed again if that changes. Both are monitored for disparity regardless of whether they are inputs.

**Transparency.** Staff acting on the worklist should be told the ranking is a statistical prioritisation aid with modest accuracy, not a prediction about a specific person. Presenting a 0.68 ROC-AUC model as if it knows who will not turn up would be a misrepresentation.

---

## 14. Proposed Focus for Week 5

1. Full exploratory analysis on the 4,737 labelled records, including the monthly volume distribution needed to confirm the temporal split date.
2. Implement as-of recomputation of the history features and quantify the gap against the supplied columns.
3. Build and verify the temporal split and the patient-grouped cross-validation folds.
4. Establish both mandatory baselines.
5. Fit a logistic regression end to end through a single saved pipeline object, and write the feature parity test.
6. First fairness report across age band and gender.

---

## Appendix A: Column Reference

| # | Column | Type | Complete | Distinct values or range | Disposition |
| --- | --- | --- | --- | --- | --- |
| 1 | appointment_id | string | 5,000 | 5,000 unique | Identifier |
| 2 | patient_id | string | 5,000 | 1,696 unique | Grouping and join key |
| 3 | gender | category | 5,000 | Female 2,488, Male 2,404, Prefer not to say 108 | Fairness monitoring only |
| 4 | age | integer | 5,000 | 18 to 80, mean 48.8 | Feature |
| 5 | age_group | category | 5,000 | 6 bands, 65+ largest at 1,241 | Reporting only |
| 6 | appointment_type | category | 5,000 | General 2,086, Follow-up 1,421, Specialist 900, Diagnostic 593 | Feature |
| 7 | booking_date | date | 5,000 | 2024-11-07 to 2026-06-27 | Derivation source |
| 8 | appointment_date | date | 5,000 | 2025-01-01 to 2026-06-30 | Derivation source |
| 9 | appointment_day | category | 5,000 | 7 days, evenly spread | Feature |
| 10 | appointment_time | category | 5,000 | Morning 2,227, Afternoon 2,094, Evening 679 | Feature |
| 11 | booking_lead_days | integer | 5,000 | 0 to 60, mean 29.6 | Feature, strongest signal |
| 12 | previous_appointments | integer | 5,000 | 0 to 11, mean 3.01 | Feature, recompute required |
| 13 | previous_no_shows | integer | 5,000 | 0 to 5, mean 0.54 | Feature, recompute required |
| 14 | reminder_sent | category | 5,000 | Yes 3,634, No 1,366 | Feature, timing correction required |
| 15 | reminder_channel | category | 3,634 | SMS 2,000, WhatsApp 1,101, Email 533 | Feature, absence encoded as a category |
| 16 | distance_to_clinic_km | float | 4,910 | 0.5 to 45.0, mean 10.1 | Feature |
| 17 | waiting_time_minutes | float | 4,940 | 2 to 68, mean 24.2 | Feature, subject to assumption 10.2 |
| 18 | appointment_outcome | category | 5,000 | No-Show 2,423, Attended 2,314, Cancelled 263 | Target |

---

*Prepared for the AnalystLab Africa Experience Lab, Week 4. All figures in this document were computed directly from HealthConnect_Appointment_Data.csv. The original project resources were not modified.*
