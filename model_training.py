import os
import urllib.request
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# Paths
DATASET_DIR = "dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "emails.csv")
MODEL_PATH = "phishing_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
DATASET_URL = "https://raw.githubusercontent.com/Zenon-Nowakowski/Phishing-email-detection-AI/main/Phishing_Email.csv"

def download_dataset():
    """Downloads the phishing email dataset if it doesn't already exist."""
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"Created directory: {DATASET_DIR}")
        
    if not os.path.exists(DATASET_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            # Add a user-agent to avoid potential bot blocks
            req = urllib.request.Request(
                DATASET_URL, 
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            with urllib.request.urlopen(req) as response, open(DATASET_PATH, 'wb') as out_file:
                out_file.write(response.read())
            print("Dataset downloaded successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("Dataset already exists locally.")

def train_model():
    """Loads dataset, trains Multinomial Naive Bayes model, and saves weights."""
    print("Loading dataset...")
    # Read the dataset (using Latin-1 encoding to handle special email chars)
    df = pd.read_csv(DATASET_PATH, encoding='latin-1')
    
    # Clean up column names and drop columns we don't need
    df = df[['Email Text', 'Email Type']]
    
    # Drop rows with missing values
    initial_len = len(df)
    df = df.dropna()
    print(f"Loaded {len(df)} non-null samples (dropped {initial_len - len(df)} null rows).")
    
    # Verify label distribution
    print("Class distribution:")
    print(df['Email Type'].value_counts())
    
    # Split features and labels
    X = df['Email Text']
    y = df['Email Type']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\nExtracting features using TF-IDF...")
    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(
        stop_words='english', 
        max_features=10000, 
        ngram_range=(1, 2)
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("Training Multinomial Naive Bayes model...")
    # Initialize and train Naive Bayes classifier
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the vectorizer and model
    print(f"Saving model to {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"Saving vectorizer to {VECTORIZER_PATH}...")
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    download_dataset()
    train_model()
