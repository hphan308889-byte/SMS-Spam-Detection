# SMS Spam Detection

A Machine Learning project that classifies SMS messages into **Spam** or **Ham (Normal)** using NLP, TF-IDF, and classical ML algorithms.

## 1. Project goals

- Explore and understand the SMS Spam Collection dataset.
- Preprocess text messages and convert them into TF-IDF features.
- Train and compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
- Evaluate models with Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
- Deploy the selected model in a simple Streamlit application.

## 2. Project structure

```text
SMS-Spam-Detection/
├── app/
│   └── app.py
├── data/
│   ├── raw/                 # Put the downloaded dataset here (not committed)
│   └── processed/           # Generated files (not committed)
├── models/                  # Trained model artifacts (not committed)
├── notebooks/
│   └── README.md            # Notebook plan
├── reports/
│   └── figures/             # Generated charts
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train.py
│   └── evaluate.py
├── tests/
│   └── test_preprocessing.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 3. Dataset

Recommended dataset: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

Download the dataset and place the original file in `data/raw/`.

The loader supports:
- UCI file named `SMSSpamCollection` (tab-separated, no header).
- CSV files with columns such as `v1` and `v2`, or `label` and `message`.

Expected labels:
- `ham`: normal message
- `spam`: spam message

**Do not upload the dataset to GitHub unless its license and redistribution terms permit it.** The `.gitignore` excludes local data by default.

## 4. Setup

Python 3.10 or newer is recommended.

```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 5. Run the project

Run commands from the project root.

### Step 1 — Explore the data

```bash
python -m src.eda
```

Generated charts are saved in `reports/figures/`.

### Step 2 — Train and compare models

```bash
python -m src.train
```

This command:
- Loads the dataset.
- Splits it into 70% train, 15% validation, and 15% held-out test data.
- Builds a TF-IDF + classifier pipeline for each model.
- Selects the model using validation F1-score.
- Refits the selected model on train + validation data.
- Evaluates the selected model once on the held-out test set.
- Saves validation comparison, final test metrics, confusion matrix, and model artifact.

The test set is not used to choose the model. Avoid repeatedly tuning against the held-out test set.

### Step 3 — Launch the web app

```bash
streamlit run app/app.py
```

The app loads `models/spam_classifier.joblib`. Train the models first.

## 6. Evaluation

The project reports:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The positive class is `spam` (label `1`). Interpret false positives and false negatives, not only overall accuracy.

## 7. Team workflow

Suggested ownership for a team of four:

| Member | Responsibility | Main files |
|---|---|---|
| 1 | Dataset and EDA | `data_loader.py`, `eda.py` |
| 2 | Text preprocessing and TF-IDF | `preprocessing.py`, `config.py` |
| 3 | Model training and evaluation | `train.py`, `evaluate.py` |
| 4 | Streamlit app and integration | `app/app.py`, `README.md` |

All members should understand the complete pipeline and review each other's work.

## 8. GitHub workflow

```bash
git init
git add .
git commit -m "Initial SMS spam detection project scaffold"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/SMS-Spam-Detection.git
git push -u origin main
```

Replace the remote URL with your own GitHub repository URL.

Recommended branches:
- `main`: stable version
- `feature/eda`
- `feature/preprocessing`
- `feature/model-training`
- `feature/streamlit-app`

Create pull requests before merging team members' work into `main`.

## 9. Important experiment notes

- Keep the random seed fixed for reproducibility.
- Use `stratify=y` when splitting the dataset.
- Fit TF-IDF only on training data. The scikit-learn `Pipeline` in this project handles this correctly.
- Keep the test set separate from model tuning.
- Record package versions, parameters, metrics, and any preprocessing changes.
- Never claim a target accuracy before running the experiment.
