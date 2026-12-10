# Team Tasks — 7-day plan

## Member 1 — Dataset & EDA
- [ ] Download and inspect the UCI dataset
- [ ] Run `python -m src.eda`
- [ ] Explain label distribution and message length
- [ ] Prepare EDA figures and Dataset section

## Member 2 — Preprocessing & TF-IDF
- [ ] Review `src/preprocessing.py`
- [ ] Explain normalization choices
- [ ] Explain TF-IDF and n-grams
- [ ] Check that the train/test split happens before TF-IDF fitting

## Member 3 — Model Training & Evaluation
- [ ] Run `python -m src.train`
- [ ] Explain Naive Bayes, Logistic Regression, and Linear SVM
- [ ] Record metrics and confusion matrices
- [ ] Analyze false positives and false negatives
- [x] For final evaluation, select models using CV, not test results (done in `src/train.py`)

## Member 4 — Application & Presentation
- [ ] Run `streamlit run app/app.py`
- [ ] Test normal, spam-like, empty, and unusual messages
- [ ] Prepare screenshots and demo script
- [ ] Assemble slides and README

## Shared responsibilities
- [ ] Everyone can explain the end-to-end pipeline
- [ ] Review code before merging pull requests
- [ ] Do not commit private data, credentials, or large generated artifacts
- [ ] Use only measured experimental results in the report
