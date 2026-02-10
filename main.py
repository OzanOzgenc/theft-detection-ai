import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Sample Dataset (Simulation of municipality complaints)
data = {
    'text': [
        "Sokaktaki çöpler toplanmıyor, her yer koku içinde.",
        "Parktaki salıncaklar kırılmış, çocuklar oynayamıyor.",
        "Ana caddede su borusu patladı, her yer su.",
        "Kaldırım taşları yerinden sökülmüş, yürümek zor.",
        "Gece lambaları yanmıyor, sokak çok karanlık."
    ],
    'category': ['Temizlik', 'Park Bahçe', 'Fen İşleri', 'Fen İşleri', 'Elektrik']
}

def train():
    print("Loading dataset...")
    df = pd.DataFrame(data)
    
    # Preprocessing
    df['text'] = df['text'].str.lower()
    
    # Feature Extraction (TF-IDF)
    tfidf = TfidfVectorizer(max_features=1000)
    X = tfidf.fit_transform(df['text'])
    y = df['category']
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model Training (Naive Bayes)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # Evaluation
    predictions = model.predict(X_test)
    print(f"Model Accuracy: {accuracy_score(y_test, predictions)}")
    print("\nClassification Report:\n", classification_report(y_test, predictions))
    
    # Save Model
    joblib.dump(model, 'complaint_classifier_model.pkl')
    print("Model saved successfully!")

if __name__ == "__main__":
    train()
