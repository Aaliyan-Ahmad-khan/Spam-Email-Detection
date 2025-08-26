# Step 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# Step 2: Load the Dataset
data = pd.read_csv('emails.csv')

# Step 3: Preprocess the Data
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation and numbers
    text = ''.join(char for char in text if char.isalpha() or char.isspace())
    return text

data['cleaned_text'] = data['text'].apply(preprocess_text)

# Step 4: Feature Extraction
X = data['cleaned_text']
y = data['label']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Use TF-IDF Vectorizer to convert text to numerical features
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 5: Train the Model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Step 6: Evaluate the Model
y_pred = model.predict(X_test_tfidf)

# Print the classification report and accuracy
print(classification_report(y_test, y_pred))
print(f'Accuracy: {accuracy_score(y_test, y_pred)}')

# Step 7: Classify All Emails
# Transform all emails in the dataset for prediction
X_tfidf = vectorizer.transform(data['cleaned_text'])
all_predictions = model.predict(X_tfidf)

# Print results for all emails
print("\nEmail Classification Results for All Emails:")
for email, prediction in zip(data['text'], all_predictions):
    result = "Spam" if prediction == 1 else "Not Spam"
    print(f"Email: {email}\nClassification: {result}\n")
