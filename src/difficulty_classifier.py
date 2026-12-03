import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def train_classifier(train_dataset, save_path="outputs/difficulty_classifier.joblib"):
    X_train = train_dataset["question"]
    y_train = train_dataset["level"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    return model

def evaluate_classifier(model, dataset):
    predictions = model.predict(dataset["question"])
    return {
        "accuracy": accuracy_score(dataset["level"], predictions),
        "report": classification_report(
            dataset["level"], predictions, zero_division=0
        )
    }

def get_initial_k(question, model, mapping=None):
    if mapping is None:
        mapping = {"easy": 2, "medium": 3, "hard": 4}
    predicted_level = model.predict([question])[0].lower()
    return mapping.get(predicted_level, 3), predicted_level
