import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import re
import nltk
from nltk.corpus import stopwords

# --- NLTK Setup ---
# Download necessary NLTK data (if not already done)
nltk.download('stopwords')
nltk.download('punkt')
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Cleans and preprocesses the review text.
    """
    text = text.lower()  # Lowercase
    text = re.sub(r'<.*?>', '', text)  # Remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)  # Remove punctuation and numbers
    text = ' '.join([word for word in text.split() if word not in stop_words])  # Remove stopwords
    return text

print("Starting model training process...")

# --- 1. Load Dataset 1 ---
# This dataset is used ONLY for training this classifier.
try:
    df = pd.read_csv('data/fake reviews dataset.csv')
except FileNotFoundError:
    print("Error: 'data/fake reviews dataset.csv' not found.")
    print("Please make sure your dataset is in the 'data' folder.")
    exit()

print("Dataset loaded.")

# --- 2. Preprocess and Map Labels ---
# The dataset uses 'OR' (Original/Real) and 'CG' (Computer Generated/Fake)
df['text_'] = df['text_'].apply(preprocess_text)
df['label'] = df['label'].map({'OR': 0, 'CG': 1})

# Handle any potential NaN values from mapping
df.dropna(subset=['label', 'text_'], inplace=True)

X = df['text_']
y = df['label']

# --- 3. Create and Train the Pipeline ---
print("Splitting data and defining the pipeline...")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Create a scikit-learn pipeline
# This bundles the TF-IDF vectorizer and the Logistic Regression classifier
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf', LogisticRegression(random_state=42, solver='liblinear'))
])

print("Training the model... This may take a moment.")
pipeline.fit(X_train, y_train)

# --- 4. Evaluate the Model ---
print("Model training complete.")
y_pred = pipeline.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# --- 5. Save the Model ---
model_path = 'models/text_classifier.pkl'
joblib.dump(pipeline, model_path)

print(f"Model successfully trained and saved to: {model_path}")