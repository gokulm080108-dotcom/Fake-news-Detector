
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# STEP 1: Load the dataset
print("Loading News Dataset...")

df = pd.read_csv("WELFake_Dataset.csv")

# Select only 500 news records
df = df.groupby("label", group_keys=False).sample(
    n=250,
    random_state=42
)

# Shuffle the 500 records
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Total News Records:", len(df))
print("Fake News:", (df["label"] == 0).sum())
print("Real News:", (df["label"] == 1).sum())

# STEP 2: Remove empty values
df = df.dropna(subset=["title", "text", "label"])

# STEP 3: Combine title and news content
df["news"] = df["title"] + " " + df["text"]

# STEP 4: Separate input and output
X = df["news"]
y = df["label"]

# STEP 5: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 6: Convert text into numerical values
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# STEP 7: Train the machine learning model
model = LogisticRegression(max_iter=1000)

print("Training Model...")

model.fit(X_train, y_train)

# STEP 8: Check model accuracy
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nFake News Detector")
print("Model Accuracy:", round(accuracy * 100, 2), "%")


# STEP 9: Get news from user
print("\nEnter News to Check:")

user_news = input()

# STEP 10: Convert user news into numerical values
news_data = vectorizer.transform([user_news])

# STEP 11: Predict the result
result = model.predict(news_data)[0]

# STEP 12: Display result
print("\nPrediction Result:")

if result == 0:
    print("This news is likely FAKE NEWS")
else:
    print("This news is likely REAL NEWS")

print("\nNews Checking Completed!")
