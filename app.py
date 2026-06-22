import os
import pickle
import re
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Paths
MODEL_PATH = "phishing_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"

# Global model and vectorizer
model = None
vectorizer = None

def load_resources():
    global model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("Model and vectorizer loaded successfully.")
    else:
        print("Model or vectorizer file missing. Please train the model first.")

# Load models at startup
load_resources()

def analyze_email_heuristics(text):
    text_lower = text.lower()
    patterns = {
        "Suspicious Keywords": {
            "patterns": [r"\bwinner\b", r"\bwinning\b", r"\bprize\b", r"\blottery\b", r"\bclaim\b", r"\binheritance\b", r"\bgift card\b", r"\breward\b", r"\bfree money\b", r"\bselected\b", r"\bmillions\b"],
            "description": "Keywords typical of lottery, gift, or financial scams."
        },
        "URLs / Web Links": {
            "patterns": [r"https?://\S+", r"www\.\S+", r"\b\S+\.(?:com|net|org|xyz|info|biz|ru|cn|cc)/[a-zA-Z0-9_\-\./\?&%=~]*"],
            "description": "Hyperlinks or domain references prompting the user to visit an external website."
        },
        "Urgent Requests": {
            "patterns": [r"\bact immediately\b", r"\burgent\b", r"\basap\b", r"\bimmediate action\b", r"\bwithin \d+ hours\b", r"\bsuspend\b", r"\bsuspension\b", r"\bexpired?\b", r"\bterminate\b", r"\bhurry\b", r"\blimited time\b", r"\bfinal warning\b"],
            "description": "Phrases creating pressure to force quick actions."
        },
        "Account Verification": {
            "patterns": [r"verify\s+(?:your\s+)?account", r"confirm\s+(?:your\s+)?identity", r"validate\s+(?:your\s+)?info", r"security\s+check", r"security\s+verification", r"account\s+update", r"verification\s+required"],
            "description": "Phrases demanding account validation or identity confirmation."
        },
        "Login / Credentials Terms": {
            "patterns": [r"\blog\s*in\b", r"\bsign\s*in\b", r"\bcredentials\b", r"reset\s+password", r"password\s+change", r"access\s+your\s+account", r"click\s+here\s+to", r"login\s+portal"],
            "description": "Terms directing the user to log in or enter authentication credentials."
        }
    }
    
    results = []
    for category, info in patterns.items():
        matched_words = []
        for pat in info["patterns"]:
            matches = re.findall(pat, text_lower)
            if matches:
                for m in matches:
                    if isinstance(m, tuple):
                        m = m[0]
                    m_str = str(m).strip()
                    # Clean up long matches (like URLs)
                    if len(m_str) > 30:
                        m_str = m_str[:27] + "..."
                    if m_str and m_str not in matched_words:
                        matched_words.append(m_str)
        
        results.append({
            "category": category,
            "detected": len(matched_words) > 0,
            "matches": matched_words,
            "description": info["description"]
        })
    return results

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model, vectorizer
    if not model or not vectorizer:
        load_resources()
        if not model or not vectorizer:
            return jsonify({"error": "Model files are not loaded. Please train the model first."}), 500
            
    data = request.get_json()
    if not data or 'email_text' not in data:
        return jsonify({"error": "Missing 'email_text' in request body."}), 400
        
    email_text = data['email_text'].strip()
    if not email_text:
        return jsonify({
            "prediction": "Safe Email",
            "confidence": 100.0,
            "indicators": []
        })
        
    # Transform text and predict
    transformed_text = vectorizer.transform([email_text])
    prediction = model.predict(transformed_text)[0]
    
    # Get probability/confidence
    probabilities = model.predict_proba(transformed_text)[0]
    classes = model.classes_
    
    # Match class name with probability
    prob_dict = dict(zip(classes, probabilities))
    confidence = float(prob_dict[prediction]) * 100.0
    
    # Run heuristics
    indicators = analyze_email_heuristics(email_text)
    
    # Generate explanation
    detected_cats = [ind["category"] for ind in indicators if ind["detected"]]
    if prediction == "Phishing Email":
        if detected_cats:
            explanation = f"This email has been flagged as a Phishing Email because the machine learning model identified strong markers of security risk, and the heuristic scan detected suspicious elements, specifically: {', '.join(detected_cats)}."
        else:
            explanation = "This email has been classified as a Phishing Email because the machine learning model identified language patterns resembling phishing scams, even though no specific URLs or keyword heuristics were triggered."
    else:
        if detected_cats:
            explanation = f"This email has been classified as a Safe Email by the machine learning model. However, note that some suspicious terms were detected ({', '.join(detected_cats)}). Please review these indicators carefully before interacting with the email."
        else:
            explanation = "This email has been classified as a Safe Email because the text contains standard communication patterns, and no phishing-related keywords, urgent requests, or suspicious links were detected."
    
    return jsonify({
        "prediction": prediction, # "Phishing Email" or "Safe Email"
        "confidence": round(confidence, 2),
        "explanation": explanation,
        "indicators": indicators
    })

if __name__ == '__main__':
    app.run(debug=True)
