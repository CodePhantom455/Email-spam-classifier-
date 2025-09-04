import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# =========================
# 1. Download NLTK resources
# =========================
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")

# =========================
# 2. Text Cleaning Function
# =========================
def clean_text(text):
    text = text.lower()  # lowercase
    text = "".join([ch for ch in text if ch not in string.punctuation])  # remove punctuation
    tokens = nltk.word_tokenize(text)  # tokenize
    tokens = [w for w in tokens if w not in stopwords.words("english")]  # remove stopwords
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]  # lemmatize
    return " ".join(tokens)

# =========================
# 3. Load Dataset
# =========================
def load_dataset(path):
    df = pd.read_csv(path, encoding="latin-1")
    df = df.rename(columns={"v1": "label", "v2": "message"})
    df = df[["label", "message"]]
    return df

# =========================
# 4. Train Models
# =========================
def train_models(X_train, y_train, X_test, y_test):
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM": LinearSVC(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    best_model = None
    best_score = 0

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        report = classification_report(y_test, preds, target_names=["ham", "spam"])
        print(f"\n{name} Results:\n{report}")

        acc = model.score(X_test, y_test)
        if acc > best_score:
            best_score = acc
            best_model = model

    print(f"\nBest Model: {best_model.__class__.__name__}")
    return best_model

# =========================
# 5. Main Function
# =========================
def main():
    print("Loading dataset from: spam.csv")
    df = load_dataset("spam.csv")

    # Clean text
    df["message_clean"] = df["message"].apply(clean_text)

    # Split data
    X = df["message_clean"]
    y = df["label"]

    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    # Train models
    best_model = train_models(X_train, y_train, X_test, y_test)

    # =========================
    # 6. Interactive Prediction
    # =========================
    print("\nSpam Classifier is ready!")

    while True:
        user_input = input("\nEnter an email/SMS text (or type 'exit' to quit): ")

        if user_input.lower() == "exit":
            print("Thank you for using the Spam Classifier!")
            break

        cleaned_input = clean_text(user_input)
        vectorized_input = vectorizer.transform([cleaned_input])

        prediction = best_model.predict(vectorized_input)[0]

        if prediction == "spam":
            print("This looks like SPAM")
        else:
            print("This looks like HAM (Not Spam)")

# =========================
# 7. Run Program
# =========================
if __name__ == "__main__":
    main()
