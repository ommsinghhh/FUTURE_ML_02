"""
=============================================================
FUTURE INTERNS - Machine Learning Internship
Task 2: Support Ticket Classification
Repository: FUTURE_ML_02
=============================================================

Objective:
    Build a system to automatically classify customer support tickets
    and assign priority levels.

Skills Gained:
    - Text preprocessing & tokenization
    - NLP classification
    - Priority logic
    - Support analytics

Deliverable:
    A ticket classification system that helps support teams
    respond faster and smarter.
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score)
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
# 1. SYNTHETIC SUPPORT TICKET DATASET
# ─────────────────────────────────────────────
TICKET_TEMPLATES = {
    "Billing": [
        "I was charged twice for my subscription this month",
        "My invoice shows the wrong amount please fix it",
        "I need a refund for a duplicate payment",
        "Why was my credit card charged without authorization",
        "Please send me my invoice for last month",
        "I cancelled my subscription but still got charged",
        "The billing date on my account is incorrect",
        "I need to update my payment method on file",
        "My payment failed but money was deducted",
        "Can I get a receipt for my recent purchase",
    ],
    "Technical": [
        "The application crashes every time I open it",
        "I cannot log into my account it keeps saying error",
        "The website is extremely slow and not loading",
        "My data is not syncing across devices",
        "I get a 500 internal server error on checkout",
        "The export feature is broken and not working",
        "Notifications are not showing up on my phone",
        "Two-factor authentication is not sending codes",
        "The mobile app freezes on the dashboard screen",
        "I cannot upload files larger than 5MB",
    ],
    "Account": [
        "I want to change my email address on the account",
        "Please help me reset my forgotten password",
        "I need to delete my account permanently",
        "How do I upgrade my account to premium plan",
        "Can I transfer my account to a different user",
        "My account was locked after too many login attempts",
        "I want to change my username in the settings",
        "How can I add team members to my organization",
        "Please update my name on the account profile",
        "I need to merge two accounts into one",
    ],
    "Shipping": [
        "My order has not arrived after 2 weeks",
        "I received a damaged item in my package",
        "The tracking number is not showing any updates",
        "Wrong item was shipped to my address",
        "I need to change my delivery address urgently",
        "My package was marked delivered but I did not get it",
        "Can I return an item I purchased last week",
        "How long does international shipping take",
        "My order was split into multiple shipments",
        "The estimated delivery date keeps changing",
    ],
    "General Inquiry": [
        "What are your business hours and contact details",
        "Do you offer discounts for students or educators",
        "How do I export my data from your platform",
        "What payment methods do you accept",
        "Do you offer a free trial for new users",
        "Is there a mobile app available for Android",
        "Can I use the service in multiple languages",
        "What is your data privacy and security policy",
        "Do you have an affiliate or referral program",
        "How do I contact support via phone or live chat",
    ],
}

PRIORITY_MAP = {
    "Billing":          "High",
    "Technical":        "High",
    "Account":          "Medium",
    "Shipping":         "Medium",
    "General Inquiry":  "Low",
}

# Priority can also depend on urgency words
URGENT_WORDS = ["urgent", "immediately", "asap", "critical", "broken",
                "cannot", "crash", "error", "failed", "not working",
                "wrong", "locked", "damaged", "missing"]

def assign_priority(text, base_priority):
    """Refine priority based on urgency keywords in ticket text."""
    lower = text.lower()
    urgent_count = sum(1 for w in URGENT_WORDS if w in lower)
    if urgent_count >= 2 and base_priority != "High":
        return "High"
    elif urgent_count == 1 and base_priority == "Low":
        return "Medium"
    return base_priority

def generate_tickets(n=500):
    rows = []
    categories = list(TICKET_TEMPLATES.keys())
    for i in range(n):
        cat = np.random.choice(categories)
        template = np.random.choice(TICKET_TEMPLATES[cat])
        # Add variety
        prefixes = ["Hi, ", "Hello, ", "Dear support, ", "Hi there, ", ""]
        suffixes = [" Please help.", " Thank you.", " Urgent!", " ASAP please.", ""]
        text = np.random.choice(prefixes) + template + np.random.choice(suffixes)
        base_pri = PRIORITY_MAP[cat]
        priority = assign_priority(text, base_pri)
        rows.append({"ticket_id": f"TKT-{1000+i}", "text": text,
                     "category": cat, "priority": priority})
    return pd.DataFrame(rows)

df = generate_tickets(500)

print("=" * 60)
print("FUTURE INTERNS | Task 2: Support Ticket Classification")
print("=" * 60)
print(f"\nDataset: {len(df)} tickets")
print("\nCategory Distribution:")
print(df["category"].value_counts().to_string())
print("\nPriority Distribution:")
print(df["priority"].value_counts().to_string())

# ─────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()     # collapse whitespace
    # Simple stopword removal
    stopwords = {"i", "my", "me", "a", "an", "the", "is", "it", "to", "and",
                 "for", "in", "on", "of", "with", "am", "was", "be", "do",
                 "has", "have", "this", "that", "your", "you", "can", "but",
                 "at", "or", "not", "from", "by", "as", "please", "hi",
                 "hello", "dear", "there"}
    tokens = [w for w in text.split() if w not in stopwords and len(w) > 1]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_text)

print("\nSample cleaned tickets:")
print(df[["ticket_id", "category", "priority", "clean_text"]].head(5).to_string(index=False))

# ─────────────────────────────────────────────
# 3. CATEGORY CLASSIFICATION
# ─────────────────────────────────────────────
X = df["clean_text"]
y_cat = df["category"]
y_pri = df["priority"]

X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = train_test_split(
    X, y_cat, y_pri, test_size=0.2, random_state=42, stratify=y_cat
)

# Category classifier pipeline
cat_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
    ("clf",   LogisticRegression(max_iter=1000, C=5, random_state=42))
])
cat_pipeline.fit(X_train, y_cat_train)
cat_preds = cat_pipeline.predict(X_test)
cat_acc   = accuracy_score(y_cat_test, cat_preds)
cat_f1    = f1_score(y_cat_test, cat_preds, average="weighted")

print("\n── Category Classification Results ──────────────────────")
print(f"  Accuracy : {cat_acc:.3f}")
print(f"  F1-Score : {cat_f1:.3f}")
print("\nClassification Report:")
print(classification_report(y_cat_test, cat_preds))

# ─────────────────────────────────────────────
# 4. PRIORITY CLASSIFICATION
# ─────────────────────────────────────────────
pri_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
    ("clf",   LogisticRegression(max_iter=1000, C=3, random_state=42))
])
pri_pipeline.fit(X_train, y_pri_train)
pri_preds = pri_pipeline.predict(X_test)
pri_acc   = accuracy_score(y_pri_test, pri_preds)
pri_f1    = f1_score(y_pri_test, pri_preds, average="weighted")

print("\n── Priority Classification Results ──────────────────────")
print(f"  Accuracy : {pri_acc:.3f}")
print(f"  F1-Score : {pri_f1:.3f}")
print("\nClassification Report:")
print(classification_report(y_pri_test, pri_preds))

# ─────────────────────────────────────────────
# 5. LIVE PREDICTION DEMO
# ─────────────────────────────────────────────
def classify_ticket(text):
    """Classify a new support ticket: return category + priority."""
    cleaned = clean_text(text)
    cat  = cat_pipeline.predict([cleaned])[0]
    cat_proba = cat_pipeline.predict_proba([cleaned])[0]
    cat_conf  = max(cat_proba)
    pri  = pri_pipeline.predict([cleaned])[0]
    return {"category": cat, "category_confidence": f"{cat_conf:.0%}",
            "priority": pri, "clean_text": cleaned}

new_tickets = [
    "I was charged twice for my subscription this month please refund ASAP",
    "The app keeps crashing on my iPhone every time I open it urgent",
    "How do I change my password I forgot it",
    "My parcel has not arrived yet and tracking shows no updates",
    "Do you have a student discount available",
]

print("\n── Live Ticket Classification Demo ──────────────────────")
for t in new_tickets:
    result = classify_ticket(t)
    print(f"\n  Ticket  : {t[:70]}")
    print(f"  Category: {result['category']} ({result['category_confidence']} confidence)")
    print(f"  Priority: {result['priority']}")

# ─────────────────────────────────────────────
# 6. VISUALISATION
# ─────────────────────────────────────────────
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Future Interns | Task 2: Support Ticket Classification Dashboard",
             fontsize=15, fontweight="bold", y=0.98)

# Plot 1: Category distribution (pie)
ax = axes[0, 0]
cat_counts = df["category"].value_counts()
wedges, texts, autotexts = ax.pie(cat_counts, labels=cat_counts.index,
       autopct="%1.1f%%", startangle=140,
       colors=sns.color_palette("Set2", len(cat_counts)))
for at in autotexts:
    at.set_fontsize(9)
ax.set_title("Ticket Category Distribution", fontweight="bold")

# Plot 2: Priority distribution (bar)
ax = axes[0, 1]
pri_counts = df["priority"].value_counts().reindex(["High", "Medium", "Low"])
colors = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#2ecc71"}
bars = ax.bar(pri_counts.index, pri_counts.values,
              color=[colors[p] for p in pri_counts.index], edgecolor="white", linewidth=1.5)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
            str(bar.get_height()), ha="center", fontweight="bold")
ax.set_title("Priority Level Distribution", fontweight="bold")
ax.set_ylabel("Number of Tickets")

# Plot 3: Category Confusion Matrix
ax = axes[0, 2]
cm = confusion_matrix(y_cat_test, cat_preds, labels=cat_pipeline.classes_)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=[c[:8] for c in cat_pipeline.classes_],
            yticklabels=[c[:8] for c in cat_pipeline.classes_])
ax.set_title("Category Confusion Matrix", fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.tick_params(axis="x", rotation=30)

# Plot 4: Priority Confusion Matrix
ax = axes[1, 0]
pri_labels = ["High", "Medium", "Low"]
cm_pri = confusion_matrix(y_pri_test, pri_preds, labels=pri_labels)
sns.heatmap(cm_pri, annot=True, fmt="d", cmap="RdYlGn", ax=ax,
            xticklabels=pri_labels, yticklabels=pri_labels)
ax.set_title("Priority Confusion Matrix", fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

# Plot 5: Priority by Category stacked bar
ax = axes[1, 1]
pivot = df.groupby(["category", "priority"]).size().unstack(fill_value=0)
if "Low" not in pivot.columns: pivot["Low"] = 0
if "Medium" not in pivot.columns: pivot["Medium"] = 0
if "High" not in pivot.columns: pivot["High"] = 0
pivot = pivot[["High", "Medium", "Low"]]
pivot.plot(kind="bar", stacked=True, ax=ax,
           color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
ax.set_title("Priority Distribution by Category", fontweight="bold")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=30)
ax.legend(title="Priority")

# Plot 6: Model Accuracy summary
ax = axes[1, 2]
metrics_df = pd.DataFrame({
    "Model": ["Category\nClassifier", "Priority\nClassifier"],
    "Accuracy": [cat_acc, pri_acc],
    "F1-Score": [cat_f1, pri_f1],
})
x = np.arange(2)
b1 = ax.bar(x - 0.2, metrics_df["Accuracy"], 0.35, label="Accuracy", color="#4C72B0")
b2 = ax.bar(x + 0.2, metrics_df["F1-Score"],  0.35, label="F1-Score",  color="#55A868")
ax.set_xticks(x)
ax.set_xticklabels(metrics_df["Model"])
ax.set_ylim(0, 1.15)
ax.set_title("Classifier Performance Summary", fontweight="bold")
ax.legend()
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{bar.get_height():.2f}", ha="center", fontsize=10, fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("/home/claude/FUTURE_ML_02/ticket_classification_dashboard.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n\n✔ Dashboard saved: ticket_classification_dashboard.png")
print("=" * 60)
