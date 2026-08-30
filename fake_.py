import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("fake_news.csv")
data = data.dropna()

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

def detect_news(news):
    news_tfidf = vectorizer.transform([news])
    prediction = model.predict(news_tfidf)[0]

    if prediction == "FAKE":
        return "Fake News"
    else:
        return "Real News"

while True:
    news = input("Enter news: ")

    if news.lower() == "exit":
        break

    print("Prediction:", detect_news(news))