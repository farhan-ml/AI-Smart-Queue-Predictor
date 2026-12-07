# ⏱️ AI Smart Queue Predictor: Intelligent Service Optimization

**Predicts how long a customer will wait, then tells a manager whether to add staff.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://ai-smart-queue-predictor.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Model-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

**[▶ Try the live app](https://ai-smart-queue-predictor.streamlit.app/)**

<!-- Add a screenshot: save it as screenshots/predict.png, then remove these comment markers
![Predict tab](screenshots/predict.png)
-->

> **Note:** The app may be asleep when you open it. Click "wake up" and wait a few seconds.

---

## The problem

Long queues hurt service quality, and managers usually estimate waiting time by gut feeling. This project learns the relationship between queue length, staffing and emergency load, then predicts the wait in minutes so staff can be allocated *before* the queue grows.

Applicable to hospitals, banks, government offices, service centres and airports.

## What the app does

| Tab | What you get |
|---|---|
| 🔮 **Predict** | Enter queue details and get the predicted wait in minutes, a consistency indicator and a staffing recommendation |
| 📊 **Dashboard** | Queue analytics overview and a model leaderboard |
| 📁 **Batch Prediction** | Upload a CSV, get predictions for every row, download the results |
| 🕘 **History** | Log of past predictions, downloadable |

Each prediction can be exported as a **PDF report**.

**Staffing recommendation (rule-based):** the predicted wait is compared with the 25th and 75th percentile of waits in the training data.

| Condition | Suggested action |
|---|---|
| Wait ≥ 75th percentile, or only 2 or fewer staff | Add more staff |
| Wait between the 25th and 75th percentile | Monitor the queue closely |
| Wait below the 25th percentile | Staffing sufficient |

## Results

Hold-out test set: 1,000 rows (80/20 split, `random_state=42`) from 5,000 records.

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **Random Forest (final)** | **5.7** | **7.0** | **0.91** |
| Linear Regression | 7.75 | 9.08 | 0.86 |
| Decision Tree | 8.57 | 10.86 | 0.79 |

- **Baseline check:** always predicting the average wait gives an MAE of about 19.5 minutes. The Random Forest cuts the error by roughly 70%.
- **5-fold cross-validation (Random Forest):** R² **0.913 ± 0.004**, MAE **5.5 ± 0.15 min**, so the hold-out score is stable and not a lucky split.
- **What drives the prediction (Random Forest importance):** current queue length (41%), emergency cases (29%), available staff (12%), previous average wait (8%) and hour of day (7%).

> ⚠️ **Read this before quoting the numbers.** The dataset is **synthetic** (see below). These scores show the pipeline works. They do **not** prove accuracy on real queues.

## Dataset and honest limitations

- **Synthetic data.** The 5,000 rows are simulated. For example, "Hospital" rows include a "Loan Department" and "Bank" rows include "Cardiology". Because of this, `Service_Type`, `Department` and `Day` carry almost no signal (under 1% importance each). Waiting time is driven by queue length, emergencies and staffing.
- **Random Forest cannot extrapolate.** The training data covers 5 to 119 people in queue, 1 to 14 staff and 8:00 to 20:00. The app accepts larger inputs, but predictions outside this range are unreliable.
- **The "confidence" value is a heuristic.** It measures how much the forest's trees agree. It is not a statistical confidence interval.
- **Prediction history is shared and temporary** on the free Streamlit host. It is stored in a CSV file and may reset.
- **Prototype only.** Validate on real queue logs before any operational use.

## Run it locally

```bash
git clone https://github.com/farhan-ml/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

`queue_predictor.pkl`, `queue_feature_names.pkl` and `queue_dataset.csv` must sit next to `app.py`. Use the same `scikit-learn` version you trained with.

## Project structure

```
├── app.py                         # Streamlit app (4 tabs, PDF report)
├── AI_Smart_Queue_Predictor___Intelligent_Service_Optimization_System.ipynb
├── queue_dataset.csv              # 5,000 rows, 9 columns (synthetic)
├── queue_predictor.pkl            # Trained Random Forest (100 trees)
├── queue_feature_names.pkl        # Feature order used for training
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset features

| Feature | Description |
|---|---|
| `Service_Type` | Hospital, Bank or Government Office |
| `Department` | General, Emergency, Cardiology, Customer Service or Loan Department |
| `Current_Queue` | People currently waiting |
| `Available_Staff` | Staff on duty |
| `Emergency_Cases` | Emergency or priority cases |
| `Previous_Average_Wait` | Recent average wait (minutes) |
| `Day`, `Hour` | Day of week and hour of day |
| `Waiting_Time` | **Target:** wait in minutes |

## Tech stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit · fpdf2 · Joblib

## Workflow

Data audit → EDA → label encoding → 80/20 split → train 3 regressors → compare (MAE, RMSE, R²) → save best model → Streamlit app.

## Roadmap

- [ ] Set `random_state` and save the encoders with the model in one scikit-learn `Pipeline`
- [ ] Replace the consistency score with real prediction intervals
- [ ] Add a warning when inputs fall outside the training range
- [ ] Validate on real queue data
- [ ] Real-time queue monitoring

## Author

**Muhammad Farhan** · BS Information Technology, Ghazi University
[GitHub](https://github.com/farhan-ml)

## License

[MIT](LICENSE)
