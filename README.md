# Query Intent Classification POC

A simple proof-of-concept (POC) for Query Intent Classification for an e-commerce platform. The project contains two implementations:
1. **Rule-Based Intent Classifier:** Uses simple dictionary matching and regex.
2. **Lightweight ML Classifier:** Uses scikit-learn (TF-IDF + Logistic Regression).

Both approaches classify short, noun-based e-commerce queries into four intents:
- `CATEGORY_INTENT`
- `ATTRIBUTE_INTENT`
- `BRAND_INTENT`
- `EXACT_PRODUCT_INTENT`

## 🚀 How to Run Locally

You will need Python 3 installed. Follow these steps to run the POC:

**1. Create a virtual environment (optional but recommended):**
```bash
cd /Users/arvindjangir/workspace/prima/poc
python3 -m venv venv
source venv/bin/activate
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Run the code:**
```bash
python intent_classifier.py
```
This will print out the classification output for 15 example test queries using both the rule-based approach and the ML classifier.

## ⚖️ Comparison: Rule-Based vs ML Approach

| Aspect | Rule-Based | Machine Learning (ML) |
|--------|------------|-----------------------|
| **Speed** | Extremely fast (< 1ms). Very minimal compute overhead. | Fast (2 - 10ms). Slight overhead from vectorizer and model inference. |
| **Maintainability** | Hard. Dictionary sizes grow rapidly (especially for 9M SKUs), and maintaining rule overlap logic gets complex. | Easier over time. Less manual rule tweaking; update simply by retraining with new data. |
| **Scalability** | Poor. Fails on unhandled typo queries or unknown brands/attributes unless manually added. | High. Learns relationships, n-gram contexts, and generalizes to unseen but similar text. |
| **Adaptability** | Rigid. Only matches exact tokens or regex patterns. | High. TF-IDF naturally handles fuzzy context and partial matches. |
| **Production Readiness** | Great for initial MVP/cold-start. Can act as a fallback, but hard to use alone for 9M SKUs. | Recommended. Extremely lightweight for search integration and easily containerized. |

## 🏗️ Production Integration Notes

### Where this sits in the search architecture
The Intent Classifier should sit within the **Query Pre-processing Layer**, which sits *before* the search engine (Elasticsearch / Solr / Vector DB). 
When a user searches, the query passes through the intent classifier. The system then takes the returned intent and uses it to choose a **Query Execution Strategy** (e.g., query rewriting, dynamic boosting, or filtering).

### How to use intent in ranking
- **EXACT_PRODUCT_INTENT:** Match heavily on `model_number` or `sku` fields. Introduce direct-to-product-page redirects if confidence is very high.
- **BRAND_INTENT:** Apply strong filters or apply a significant boost to the `brand` facet (e.g., *brand:HP^5*). 
- **ATTRIBUTE_INTENT:** Boost fields matching attributes like `color`, `material`, `size`, or automatically apply attribute filters.
- **CATEGORY_INTENT:** Broad match across categories. Focus on boosting best-sellers, high CTR items, and general category navigation.

### How to log predicted intent
Logging is crucial for evaluating model drift and creating future training data. Log events to a Kafka/Kinesis stream that gets shipped to your Data Warehouse (Snowflake, BigQuery). Record:
- `timestamp`, `session_id`, `user_id`
- `raw_query`
- `predicted_intent`
- `confidence_score` (from ML predictions)
- `clicked_product_ids` and whether the user bought anything.

### Expanding training data & moving to ML
**When to move from rule-based to ML:**
Move to ML once your rule sets become unmanageable (e.g., brands overlap with categories like "Apple", or rule clashes). 

**How to expand training data later:**
You can retrain with real behavioral data by extracting **implicit feedback** from your search logs. For example:
- If a user searches "Lenovo" and 95% of subsequent clicks are on products filtered under the "Brand: Lenovo" facet, you can confidently auto-label the query "Lenovo" as `BRAND_INTENT`.
- If a query historically leads to exact SKU purchases consistently, label it `EXACT_PRODUCT_INTENT`.
You can schedule a nightly airflow job to aggregate this implicit feedback and re-train the ML model periodically.
