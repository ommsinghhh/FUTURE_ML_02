# FUTURE_ML_02 — Support Ticket Classification

**Future Interns | Machine Learning Internship | Task 2**

## Overview
An NLP-powered system that automatically classifies customer support tickets
by category and assigns priority levels (High / Medium / Low).

## Skills Demonstrated
- Text preprocessing: lowercasing, punctuation removal, stopword filtering
- TF-IDF vectorization with bigrams
- Logistic Regression classification pipeline
- Priority logic using keyword heuristics + ML
- Confusion matrix analysis and F1-score evaluation

## Key Features
| Feature | Detail |
|---------|--------|
| Dataset | 500 synthetic support tickets across 5 categories |
| Categories | Billing, Technical, Account, Shipping, General Inquiry |
| Priority | High / Medium / Low (rule-enhanced ML) |
| Category Accuracy | 100% (F1 = 1.00) |
| Priority Accuracy | 96% (F1 = 0.961) |

## How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python ticket_classification.py
```

## Live Demo
The script includes a live inference function:
```python
result = classify_ticket("My app crashes every time I open it - urgent!")
# → Category: Technical (High confidence), Priority: High
```

## Results
- Category Model: **Logistic Regression + TF-IDF** (Accuracy = 100%)
- Priority Model: **Logistic Regression + TF-IDF** (Accuracy = 96%)
- Output: `ticket_classification_dashboard.png`

## File Structure
```
FUTURE_ML_02/
├── ticket_classification.py              # Main script
├── ticket_classification_dashboard.png  # Output dashboard
└── README.md
```

## GitHub Repository Naming
`FUTURE_ML_02` (as per Future Interns naming convention)
