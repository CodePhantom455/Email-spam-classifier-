# Spam Email/SMS Classifier (VS Code)

## Setup
1. Create & activate a virtual environment.
2. `pip install -r requirements.txt`
3. Place your dataset CSV (e.g., spam.csv) in project folder.

## Run
python spam_classifier.py --data spam.csv

Outputs:
- Prints model comparison & classification report.
- Saves artifacts (best model + tfidf) and images under ./artifacts/
