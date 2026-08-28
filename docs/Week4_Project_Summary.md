# Week 4 Project Summary

## HealthConnect Clinic Experience Lab

- **Programme:** AnalystLab Africa Experience Lab, Week 4
- **Track:** Machine Learning Engineering
- **Author:** Gabriel Effangha
- **Date:** 28 August 2026

This summary is a companion to the ML System Design Document. It records what was decided and why, and points to that document for the detail rather than repeating it.

---

## 1. The problem this track addresses

The Machine Learning Engineering track is responsible for the structure of a reliable and reproducible system that predicts which scheduled appointments are likely to be missed, so that HealthConnect Clinic can direct its limited outreach capacity to the appointments where it will make the most difference.

The framing chosen is a ranking problem rather than a hard classification problem. The clinic can only contact so many patients in a day, so what it needs is an ordering of upcoming appointments, not a label on every one of them. That single decision shapes the output contract, the evaluation plan and the way the worklist is consumed.

The system is a prioritisation aid. It makes no clinical judgement and it never influences whether a patient can book.

---

## 2. Resources used

| Resource | Use |
| --- | --- |
| HealthConnect_Appointment_Data.csv | Profiled in full. All figures in both Week 4 documents were computed directly from it |
| HealthConnect_Data_Dictionary.xlsx | Used to establish intended column meaning, which is what made the history column problem in section 3 detectable |
| Week 4 assignment brief | Scope, track responsibilities, and the instruction not to invent clinic information |

The Clinic Knowledge Base was not used. It is a Generative AI track resource and falls outside this track's scope.

The original files were not modified. No processed data was produced this week, since Week 4 is a design stage.

---

## 3. Key observations from Week 4

**The file is clean at the row level.** Five consistency rules were checked against all 5,000 records and all five hold without exception, including that `booking_lead_days` matches the date arithmetic exactly and that `reminder_channel` is null if and only if no reminder was sent. Those same rules became the specification for the pipeline's validation gate.

**The patient history columns do not hold up.** `previous_appointments` and `previous_no_shows` are described as historical counts, but sorted within a patient by date they decrease in 1,397 of 3,304 transitions, and their correlation with a patient's chronological position is 0.004. They are drawn per row rather than accumulated per patient. This is the most consequential finding of the week for this track, because it means the values available at training time cannot be reproduced at serving time. It is the direct reason the architecture specifies one shared feature module rather than separate training and serving code.

**Patients repeat, so splitting matters.** 5,000 appointments belong to 1,696 patients. A random split would place the same patient on both sides and produce an evaluation score that would not survive a new patient.

**The signal is narrow.** Only `booking_lead_days` at 0.287 and `previous_no_shows` at 0.123 carry meaningful correlation with the target. Everything else is close to noise. A short feasibility probe reached roughly 0.68 ROC-AUC, against 0.53 for a stratified dummy. That is enough for a useful ranked worklist and not enough for confident statements about an individual patient, and the design says so rather than implying more.

**The base rate is not realistic.** A 51.15 percent no-show rate after removing cancellations is roughly double the upper end of published clinic figures. The data is synthetic, so this is expected, but it means any threshold tuned here would need recalibration before real use.

---

## 4. Proposed approach

Predictions are produced by a nightly batch job covering appointments in the next 14 days. Batch rather than real-time, because outreach is a scheduled activity with nobody waiting on a response, and batch removes latency and availability requirements this problem does not have.

The target is binary, No-Show against Attended, with the 263 cancelled appointments excluded from training. A cancellation gives the clinic notice and the slot can be refilled, so it is a different event with a different cost, and folding it into either class would misrepresent it.

The pipeline runs ten stages from ingestion through to monitoring, with a validation gate that quarantines a bad extract rather than repairing it, and a feature module shared by the training and scoring paths so the two cannot drift apart.

Evaluation uses PR-AUC for model selection and recall at capacity as the operational metric, reported across a range of plausible outreach capacities because the clinic's actual capacity is unknown and inventing it would breach the brief. Accuracy is excluded from decision making, since always predicting no-show would score 51 percent while being useless. Two baselines are mandatory: a random ordering and a rule that ranks by prior no-shows alone. Given how concentrated the signal is, the single-feature rule is a serious competitor, and if the model cannot beat it the honest recommendation is the rule.

Splitting uses a temporal holdout as the primary evaluation, with patient-grouped cross-validation inside the training window for model selection. The temporal holdout is the honest simulation of production; the grouped folds handle patient leakage during selection.

The stack is deliberately small: Python, pandas, scikit-learn, joblib, pytest, Git and cron. No feature store, no orchestration framework, no container platform. The workload is a few thousand records and a nightly batch of a few hundred appointments, and specifying heavier infrastructure would be designing for an imagined scale rather than the real one.

---

## 5. Key considerations that may affect the project

Six items carry the most weight. The full risk register is in section 12 of the design document.

**Training and serving skew through the history features.** The highest rated risk, and the one the architecture is shaped around. Mitigated by recomputing history with an as-of cut-off and by a test that asserts the two feature paths produce identical output for identical input.

**The reminder timing artefact.** Whether a reminder has been sent depends on how far ahead the prediction is made. Used naively, the field teaches the model that distant appointments are unreminded, which is an artefact of timing rather than patient behaviour. Correcting it needs reminder send timestamps, which the supplied data does not contain.

**The feedback loop.** Once the clinic starts calling high-risk patients, some of them attend because they were called. The model's own predictions change the data it is later retrained on, and a working intervention will look like model decay. Separating the two requires a holdout group of uncontacted appointments at deployment, which is a design requirement rather than a detail to settle later.

**Synthetic data and an unrealistic base rate.** Nothing measured here is evidence about real patient behaviour. The engineering transfers; the numbers do not.

**Ethical boundaries.** A high risk score must trigger more support, never less. It must not be used to refuse a booking, deprioritise a patient, or require prepayment. Overbooking predicted no-shows would transfer the cost of a wrong prediction onto a patient who did attend, and is not proposed. Gender is excluded as a model input on both empirical and ethical grounds, and retained only so that fairness across gender can still be measured.

**Unknown clinic parameters.** Daily outreach capacity, the cost of a lost slot, and the interface staff would actually work from are all undefined, and the brief forbids inventing them. The design handles this by reporting across ranges instead of committing to a single operating point.

---

## 6. Proposed focus for Week 5

1. Full exploratory analysis on the 4,737 labelled records, including the monthly volume distribution needed to confirm the temporal split date.
2. Implement as-of recomputation of the history features and quantify the gap against the supplied columns.
3. Build and verify the temporal holdout and the patient-grouped cross-validation folds.
4. Establish both mandatory baselines.
5. Fit a logistic regression end to end through a single saved pipeline object, and write the feature parity test.
6. Produce the first fairness report across age band and gender.

The priority is a correct and reproducible pipeline running end to end on a weak model, before any effort goes into improving the model. A better model inside a pipeline that cannot be reproduced is worth less than a weak one inside a pipeline that can.
