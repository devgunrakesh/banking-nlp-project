# sentiment_pipeline_full.py
import re, csv
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from pathlib import Path

# ========= PATH CONFIG =========
INPUT_RAW  = r"C:\Users\n12000\PycharmProjects\pythonProject14\Output\bank_calls_generated.csv"
CLEAN_FILE = r"C:\Users\n12000\PycharmProjects\pythonProject14\Output\bank_calls_repaired.csv"
OUTPUT_FILE= r"C:\Users\n12000\PycharmProjects\pythonProject14\Output\bank_calls_with_criticality.csv"
# ===============================


# -------------------------------------------------------------
# STEP 1: REPAIR malformed CSV (unclosed quotes, stray commas)
# -------------------------------------------------------------
print("🧹 Cleaning malformed CSV...")

clean_lines = []
with open(INPUT_RAW, "r", encoding="utf-8-sig", errors="ignore") as f:
    for line in f:
        l = line.strip().replace('“','"').replace('”','"')
        # remove unmatched quotes
        if l.count('"') % 2 != 0:
            l = l.replace('"', '')
        # remove trailing commas
        l = re.sub(r',+$', '', l)
        if l:
            clean_lines.append(l)

with open(CLEAN_FILE, "w", encoding="utf-8-sig", newline="") as f:
    for l in clean_lines:
        f.write(l + "\n")

print(f"✅ Cleaned CSV written to: {CLEAN_FILE}")

# -------------------------------------------------------------
# STEP 2: LOAD cleaned CSV safely
# -------------------------------------------------------------
print("📥 Loading repaired CSV...")
df = pd.read_csv(CLEAN_FILE, engine="python", on_bad_lines="skip")
df.columns = df.columns.str.strip()
print(f"✅ Loaded {len(df)} rows.")


# -------------------------------------------------------------
# STEP 3: CHOOSE conversation text for sentiment analysis
# -------------------------------------------------------------
text_col = None
for c in ["CustomerText", "Customer", "Description"]:
    if c in df.columns:
        text_col = c
        break
if not text_col:
    raise ValueError("No text column found! Expected CustomerText or Description")

# fallback: append operator text if needed
if "OperatorText" in df.columns:
    df[text_col] = df[text_col].fillna('') + " " + df["OperatorText"].fillna('')

df[text_col] = df[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


# -------------------------------------------------------------
# STEP 4: RUN VADER sentiment
# -------------------------------------------------------------
print("🧠 Running VADER sentiment analysis...")
analyzer = SentimentIntensityAnalyzer()

# domain-specific lexicon updates
analyzer.lexicon.update({
    "stolen": -3.0, "fraud": -3.5, "scam": -3.0, "breach": -3.0,
    "locked": -1.8, "cannot login": -2.0, "declined": -1.6, "blocked": -1.8,
    "chargeback": -1.5, "refund": -0.8, "delay": -0.8, "dispute": -1.4,
    "lost card": -2.2, "stuck": -1.2, "error": -1.0, "failed": -1.4,
    "atm": -0.4, "fee": -0.5, "interest": -0.4, "mortgage": -0.2
})

def vader_score(text: str):
    s = analyzer.polarity_scores(str(text))
    c = s["compound"]
    if c >= 0.35: label = "Very Positive"
    elif c >= 0.05: label = "Positive"
    elif c <= -0.35: label = "Very Negative"
    elif c <= -0.05: label = "Negative"
    else: label = "Neutral"
    return s["neg"], s["neu"], s["pos"], c, label

df[["VNeg","VNeu","VPos","VCompound","VaderLabel"]] = df[text_col].apply(vader_score).apply(pd.Series)


# -------------------------------------------------------------
# STEP 5: DEFINE CRITICALITY based ONLY on text sentiment
# -------------------------------------------------------------
print("🚨 Defining criticality based only on conversation text...")

def base_criticality(compound: float) -> str:
    if compound <= -0.60: return "Critical"
    if compound <= -0.30: return "High"
    if compound <   0.10: return "Medium"
    return "Low"

# keyword-based boosts (optional)
PAT_CRIT = [
    r"\bfraud\b", r"\bstolen\b", r"\bbreach\b", r"\bidentity theft\b",
    r"\bcannot\s+login\b", r"\blocked\b", r"\bcard\s+captured\b",
    r"\bcharged\s+twice\b", r"\binternational\s+transfer\s+failed\b"
]
PAT_HIGH = [
    r"\bdeclined\b", r"\bfailed\b", r"\bchargeback\b", r"\brefund\b",
    r"\bdispute\b", r"\bdouble\s+charge\b", r"\bwire\s+delay\b", r"\bswift\s+delay\b",
    r"\baccount\s+locked\b", r"\bblocked\s+card\b", r"\blost\s+card\b"
]

def boost_criticality(txt: str, crit: str) -> str:
    low = str(txt).lower()
    if crit != "Critical" and any(re.search(p, low) for p in PAT_CRIT):
        return "Critical"
    if crit == "Medium" and any(re.search(p, low) for p in PAT_HIGH):
        return "High"
    if crit == "Low" and any(re.search(p, low) for p in PAT_HIGH):
        return "Medium"
    return crit

crit, reasons = [], []
for text, comp in zip(df[text_col], df["VCompound"]):
    base = base_criticality(comp)
    boosted = boost_criticality(text, base)
    crit.append(boosted)
    r = f"compound={comp:.2f} → {base}"
    if boosted != base:
        r += f" → boosted to {boosted}"
    reasons.append(r)

df["AI_Criticality"] = crit
df["AI_Criticality_Reason"] = reasons
df["AI_CriticalityScore"] = df["AI_Criticality"].map({"Low":1,"Medium":2,"High":3,"Critical":4})


# -------------------------------------------------------------
# STEP 6: SAVE AND SHOW SUMMARY
# -------------------------------------------------------------
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"\n✅ Saved analysis to: {OUTPUT_FILE}")

print("\n🧾 Criticality distribution:")
print(df["AI_Criticality"].value_counts().sort_index())

if "Status" in df.columns:
    print("\n📊 Cross-tab with Status (for info):")
    print(pd.crosstab(df["AI_Criticality"], df["Status"], normalize="index").round(2))

print("\nTop 10 most negative conversations:")
print(df.sort_values("VCompound").head(10)[[text_col,"VCompound","AI_Criticality"]])
