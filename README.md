# Spacecraft Propulsion System – Fault Diagnosis

Machine-learning fault diagnosis of a spacecraft propulsion system using only **pressure transients from 7 sensors**.

Course project for **ME F321 – Data Mining in Mechanical Sciences**, BITS Pilani (Oct–Nov 2026)
**Instructor-in-charge:** Prof. Madhurjya Dev Choudhury
**Team:** Abhik Pal · Abhinav S Kamath · Lakshmanan Annamalai Ganapath

---

## Problem

Water at **2 MPa** flows through four solenoid valves (SV1–SV4) that act as thrusters. Seven pressure sensors (P1–P7) record at **1 kHz for 1.2 s** while the valves open and close three times. Each valve event sends a **water-hammer spike** through the pipes, followed by a decaying oscillation, and faults change that oscillation.

**Fault types**
- **Bubble anomaly:** air at one of 8 locations (BP1–BP7, BV1) slows the pressure waves
- **Solenoid-valve fault:** one valve opens only partly (0–100%), reducing flow
- **Unknown anomaly:** a fault type that appears only in the test data

---

## Approach: Five Chained Tasks

| Task | Question | Type |
|---|---|---|
| 1 | Normal or abnormal? | Classification |
| 2 | Bubble, valve fault or unknown? | Classification + distance rule |
| 3 | Where is the bubble? | Classification (8 locations) |
| 4 | Which valve failed? | Classification (4 valves) |
| 5 | What is the valve opening ratio? | Regression (0–100%) |

## Dataset
- **177 labelled training runs** (Spacecraft 1, 2, 3): 105 normal, 24 bubble, 48 valve faults
- **46 unlabelled test runs** (Spacecraft 1 and 4)
- **Spacecraft 4 never appears in training**, so the models must generalise to an unseen machine

## Feature Engineering
**84 features per run** (12 features × 7 sensors) from the first valve cycle (0.1–0.5 s):
- **Statistics:** max, min, mean, standard deviation
- **Wave shape:** RMS, skewness, kurtosis, crest factor, form factor
- **Frequency:** dominant FFT frequency and amplitude
- **Physics:** mean pressure while the valve is open

The features ranked highest by mutual information are `P1_min` (0.64) and `P1_open_mean` (0.61).

**Per-spacecraft normalisation:** each feature has its spacecraft's median subtracted, so every run is judged against its own machine's normal behaviour. This was the decisive step, and it raised **Task 1 macro-F1 from 0.68 to 0.91**.

## Validation
**Leave-one-spacecraft-out cross-validation:** each round trains on two spacecraft and tests on the third, so every prediction comes from a model that never saw that machine, just as with Spacecraft 4. Scaling is fitted inside each round.

**Models compared:** Decision Tree, Random Forest, Gradient Boosting, Naive Bayes, SVM (RBF), K-Nearest Neighbours

---

## Results

| Task | Best model | Score |
|---|---|---|
| 1 – Fault detection | Random Forest | Macro-F1 **0.908**, caught 70 of 72 faulty runs |
| 2 – Fault type | Decision Tree + distance rule | Macro-F1 **0.969** |
| 3 – Bubble location | KNN (k = 1) | Macro-F1 **0.877**, 21 of 24 located |
| 4 – Faulty valve | Random Forest | Macro-F1 **0.958**, 46 of 48 identified |
| 5 – Opening ratio | SVR (RBF) | MAE **11.3%**, R² **0.706** |

**Random Forest was the most consistent model**: in every classification task it was the best or within 0.015 of the best.

**Test-set predictions:** 23 normal, 10 bubble, 7 valve faults, 6 unknown

---

## Repository Contents
- `notebooks/`: six Jupyter notebooks covering the full pipeline
- `submission.csv`: final test-set predictions
- `dashboard.html`: interactive **Bokeh** dashboard with a dataset explorer and per-spacecraft test diagnoses

## Limitations and Next Steps
- Only 3 runs per bubble location and four training opening levels (0, 25, 50, 75%)
- Use all three valve cycles, not just the first
- Add wave arrival times between sensors as features
- Treat Task 5 as four-level classification

## Tech Stack
`Python` `scikit-learn` `NumPy` `pandas` `SciPy` `Bokeh` `Jupyter`
