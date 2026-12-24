# Medical Appointment No-Show Prediction

Missed appointments waste clinic time and delay care. This project scores each appointment **at booking time**, so staff can send extra reminders to the patients most likely to miss it.

## Results
Held-out test set: the latest 21,986 appointments, with a no-show rate of 18.5%.

| Model | ROC-AUC | PR-AUC | Brier | Precision, top 20% | Recall, top 20% |
|---|---|---|---|---|---|
| Baseline | 0.500 | 0.185 | 0.151 | 0.164 | 0.177 |
| Gradient boosting | 0.732 | 0.339 | 0.136 | 0.350 | 0.379 |

Contacting the riskiest 20% reaches about 38% of no-shows. This is a moderate model: most flagged patients will still attend.

## Method
- Split by appointment date (roughly 60/20/20), not at random
- Model chosen on validation PR-AUC (logistic regression scored 0.303, gradient boosting 0.342)
- Patient history counts only outcomes known before the booking date, to avoid leakage (tested)
- `SMS_received` is left out: it is not used as a booking-time feature

![Feature importance](reports/feature_importance.png)
![Calibration](reports/calibration.png)

## Fairness
- Welfare recipients are flagged far more often (34% vs 19%), although their no-show rate is only slightly higher (20% vs 18%).
- The model is weaker for patients aged 60+ (ROC-AUC 0.66).

Use the scores to offer help, such as reminders or rescheduling, never to deny or double-book appointments.

## Limitations
- About six weeks of appointments from one Brazilian city (2016); revalidate before using elsewhere
- Whether reminders reduce no-shows needs an A/B test; this model does not show it

## Run it
1. Download `KaggleV2-May-2016.csv` from [Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments) into `data/`.
2. Run:

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest
```
