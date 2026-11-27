# Clinic No-Shows: Who Misses Appointments, and Do Reminders Work?

**Live case study:** https://pandaandi.github.io/clinic-no-show-analysis/

A clinic-operations case study on 110,521 appointments at public clinics in Vitória, Brazil (2016):

- **Drivers:** booking lead time dominates. Same-day visits are missed 4.6% of the time; visits booked 31+ days out, 33.0%.
- **SMS reminders:** a naive comparison says reminded patients miss 10.9 points *more* often, because texts only went to visits booked 3+ days ahead. Compared like for like, reminders cut no-shows by **5.2 points** (95% CI 4.4–6.0), about 16%.
- **Outreach model:** gradient boosting trained on April–May and tested on unseen June appointments (AUC 0.73). Calling the riskiest 20% of upcoming patients reaches 28% of would-be no-shows.

## Reproduce

The raw data is not redistributed here. Download `KaggleV2-May-2016.csv` from
[Kaggle: Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments), then:

```bash
pip install pandas numpy statsmodels scikit-learn
python analysis.py KaggleV2-May-2016.csv out
```

## Methods

- Reminder effect: linear probability model on visits eligible for a text (booked 3+ days ahead), with fixed effects for lead time, age group, weekday and clinic, and standard errors clustered by patient.
- Model: time-based split (train through May 31, test June 1–8); patient history uses only earlier appointment days; clinic rates come from the training period only.

## License

Data: "Medical Appointment No Shows" by Joni Hoppen (Aquarela Advanced Analytics), CC BY-NC-SA 4.0. The summaries and page in this repository are shared under the same license. d3 is under its own license (LICENSE-d3.txt).

---
Andi W. · Healthcare data analyst · Also see the [Medicaid expansion case study](https://pandaandi.github.io/medicaid-did-case-study/)
