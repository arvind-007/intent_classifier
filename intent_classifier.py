import re
import numpy as np
from typing import Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# ---------------------------------------------------------
# PART 1: Rule-Based Intent Classifier
# ---------------------------------------------------------

# Dictionaries for Rule-Based Approach
BRANDS = {"hp", "3m", "canon", "epson", "lexmark", "brother", "dell", "apple", "samsung", "lenovo", "pilot", "post-it", "sharpie", "bose", "sony", "logitech", "acer"}
ATTRIBUTES = {"a4", "80gsm", "70gsm", "red", "blue", "black", "white", "glossy", "matte", "laser", "inkjet", "wireless", "wired", "ergonomic"}
CATEGORIES = {"paper", "burnishers", "folders", "printers", "scanners", "pads", "pens", "pencils", "desks", "chairs", "monitors", "laptops", "keyboards", "mice", "envelopes"}

# Model Number Regex
# Matches strings like "1020", "M402n", "TS3320" -> combinations of digits and letters, or purely >=3 digits
# Avoids matching pure attributes/brands strictly via the checking logic below.
MODEL_PATTERN = re.compile(r'\b(?:[a-z]+\d+[a-z\d]*|\d+[a-z]+[a-z\d]*|\d{3,})\b')

def classify_query_rule_based(query: str) -> str:
    """
    Classify query intent based on predefined dictionaries and regex.
    Priority: EXACT_PRODUCT > BRAND > ATTRIBUTE > CATEGORY
    """
    query_lower = query.lower()
    tokens = query_lower.split()
    
    # Exclude known brands/attributes/categories from being matched as purely a model number
    excluded_from_model = BRANDS.union(ATTRIBUTES).union(CATEGORIES)
    
    # 1. Match Exact Product Intent (Model Number)
    for token in tokens:
        if token not in excluded_from_model and MODEL_PATTERN.fullmatch(token):
            return "EXACT_PRODUCT_INTENT"
            
    # 2. Match Brand Intent
    if any(token in BRANDS for token in tokens):
        return "BRAND_INTENT"
        
    # 3. Match Attribute Intent
    if any(token in ATTRIBUTES for token in tokens):
        return "ATTRIBUTE_INTENT"
        
    # 4. Default to Category Intent
    return "CATEGORY_INTENT"

# ---------------------------------------------------------
# PART 2: Lightweight ML Classifier
# ---------------------------------------------------------

# Training Data
# A synthetic labeled dataset of typical e-commerce search queries.
TRAIN_DATA = [
    # Category Intent
    ("copy paper", "CATEGORY_INTENT"),
    ("printer paper", "CATEGORY_INTENT"),
    ("burnishers", "CATEGORY_INTENT"),
    ("file folders", "CATEGORY_INTENT"),
    ("office chairs", "CATEGORY_INTENT"),
    ("desk organizers", "CATEGORY_INTENT"),
    ("ballpoint pens", "CATEGORY_INTENT"),
    ("sticky notes", "CATEGORY_INTENT"),
    ("whiteboard markers", "CATEGORY_INTENT"),
    ("envelopes", "CATEGORY_INTENT"),
    ("stapler", "CATEGORY_INTENT"),
    ("scissors", "CATEGORY_INTENT"),
    ("paper clips", "CATEGORY_INTENT"),
    
    # Attribute Intent
    ("A4 paper", "ATTRIBUTE_INTENT"),
    ("80gsm A4 paper", "ATTRIBUTE_INTENT"),
    ("red folders", "ATTRIBUTE_INTENT"),
    ("blue pens", "ATTRIBUTE_INTENT"),
    ("wireless mouse", "ATTRIBUTE_INTENT"),
    ("glossy photo paper", "ATTRIBUTE_INTENT"),
    ("matte finish paper", "ATTRIBUTE_INTENT"),
    ("laser printer paper", "ATTRIBUTE_INTENT"),
    ("inkjet paper", "ATTRIBUTE_INTENT"),
    ("recycled paper", "ATTRIBUTE_INTENT"),
    ("wide ruled notebook", "ATTRIBUTE_INTENT"),
    ("ergonomic chair", "ATTRIBUTE_INTENT"),
    
    # Brand Intent
    ("HP printer paper", "BRAND_INTENT"),
    ("3M burnisher pad", "BRAND_INTENT"),
    ("Canon ink", "BRAND_INTENT"),
    ("Epson label maker", "BRAND_INTENT"),
    ("Lexmark toner", "BRAND_INTENT"),
    ("Brother printer", "BRAND_INTENT"),
    ("Dell monitor", "BRAND_INTENT"),
    ("Apple magic keyboard", "BRAND_INTENT"),
    ("Samsung display", "BRAND_INTENT"),
    ("Lenovo laptop", "BRAND_INTENT"),
    ("Pilot pens", "BRAND_INTENT"),
    ("Post-it notes", "BRAND_INTENT"),
    
    # Exact Product Intent
    ("HP LaserJet 1020", "EXACT_PRODUCT_INTENT"),
    ("Canon PIXMA TS3320", "EXACT_PRODUCT_INTENT"),
    ("Epson EcoTank L3150", "EXACT_PRODUCT_INTENT"),
    ("Brother HL-L2350DW", "EXACT_PRODUCT_INTENT"),
    ("Lexmark MB2236adw", "EXACT_PRODUCT_INTENT"),
    ("Dell UltraSharp U2720Q", "EXACT_PRODUCT_INTENT"),
    ("Samsung LC27F398FWNXZA", "EXACT_PRODUCT_INTENT"),
    ("Lenovo ThinkPad X1", "EXACT_PRODUCT_INTENT"),
    ("Logitech MX Master 3", "EXACT_PRODUCT_INTENT"),
    ("Apple MacBook Air M1", "EXACT_PRODUCT_INTENT"),
    ("Acer Aspire 5", "EXACT_PRODUCT_INTENT"),
    ("Sony WH-1000XM4", "EXACT_PRODUCT_INTENT")
]

class MLIntentClassifier:
    def __init__(self):
        # Using a scikit-learn pipeline
        # TF-IDF captures 1-gram and 2-grams (e.g. "hp laserjet")
        # Logistic Regression is fast, highly interpretable, and produces great probabilities.
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), analyzer='word'),
            LogisticRegression(max_iter=1000, class_weight='balanced')
        )
        self.is_trained = False
        
    def train(self, X: list, y: list):
        """Train the classifier on the provided data."""
        self.model.fit(X, y)
        self.is_trained = True
        
    def classify_query_ml(self, query: str) -> Tuple[str, float]:
        """
        Classify query intent using the trained ML model.
        Returns the predicted label and a confidence score.
        """
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
            
        predicted_label = self.model.predict([query])[0]
        confidence_score = np.max(self.model.predict_proba([query])[0])
        return predicted_label, float(round(confidence_score, 4))

# ---------------------------------------------------------
# Testing block
# ---------------------------------------------------------
if __name__ == "__main__":
    
    TEST_QUERIES = [
        "copy paper",
        "A4 paper",
        "burnishers",
        "HP printer paper",
        "3M burnisher pad",
        "80gsm A4 paper",
        "HP LaserJet 1020",
        "red envelopes",
        "Canon PIXMA TS3320 printer",
        "wireless mouse",
        "Apple keyboards",
        "ballpoint pens blue",
        "Sony headphones WH-1000XM4",
        "glossy photo paper",
        "Lenovo ThinkPad X1"
    ]
    
    print("\n" + "="*60)
    print("1. RULE-BASED INTENT CLASSIFIER")
    print("="*60)
    for q in TEST_QUERIES:
        intent = classify_query_rule_based(q)
        print(f"Query: '{q:<28}' -> Intent: {intent}")
        
    print("\n" + "="*60)
    print("2. LIGHTWEIGHT ML CLASSIFIER (Training...)")
    print("="*60)
    
    # Prepare training data
    X_train = [item[0] for item in TRAIN_DATA]
    y_train = [item[1] for item in TRAIN_DATA]
    
    ml_classifier = MLIntentClassifier()
    ml_classifier.train(X_train, y_train)
    print(f"Model trained on {len(X_train)} samples.\n")
    
    for q in TEST_QUERIES:
        intent, conf = ml_classifier.classify_query_ml(q)
        print(f"Query: '{q:<28}' -> Intent: {intent:<22} (Confidence: {conf:.2f})")
