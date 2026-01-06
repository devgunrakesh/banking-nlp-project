# analyze_problematic_products.py
import pandas as pd
from llama_cpp import Llama
import json, re, os

# ========= PATHS =========
CSV_INPUT  = r"C:\Users\n12000\PycharmProjects\pythonProject14\Output\bank_calls_with_criticality.csv"
CSV_OUTPUT = r"C:\Users\n12000\PycharmProjects\pythonProject14\Output\bank_products_analysis.csv"
MODEL_PATH = r"C:\Users\n12000\PycharmProjects\pythonProject14\Mistral-7B-Instruct-v0.2.Q4_K_M.gguf"
# ==========================

# --- Load Data ---
print(" Loading dataset...")
df = pd.read_csv(CSV_INPUT)
text_col = None
for c in ["CustomerText", "Description"]:
    if c in df.columns:
        text_col = c
        break
if not text_col:
    raise ValueError("Text column not found!")

print(f" Loaded {len(df)} records from {CSV_INPUT}")

# --- Load Model ---
print(" Loading Mistral model...")
llm = Llama(model_path=MODEL_PATH, n_ctx=4096, n_threads=8, verbose=False)

# --- Step 1: Automatically discover product categories ---
print(" Discovering common bank product categories from customer text...")

sample_text = "\n".join(df[text_col].astype(str).tolist()[:100])
system_prompt = (
    "You are a banking data analyst. Based on the following customer complaints and call transcripts, "
    "extract a clean, deduplicated list of 8–15 core bank product categories "
    "that best describe the topics mentioned.\n\n"
    "Each product name must be 1–3 words, snake_case, ASCII only.\n"
    "Examples: credit_card, debit_card, online_banking, loan_account, mortgage, atm_service, mobile_app, "
    "wire_transfer, foreign_exchange, savings_account.\n\n"
    "Return only valid JSON array of strings."
)

response = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Customer messages:\n{sample_text}\n\nReturn JSON now."}
    ],
    max_tokens=600,
    temperature=0.2
)

raw_output = response["choices"][0]["message"]["content"].strip()
try:
    product_list = json.loads(raw_output)
    product_list = [p.lower().strip() for p in product_list if isinstance(p, str) and len(p.strip()) > 2]
    product_list = list(dict.fromkeys(product_list))
except Exception:
    # fallback default list
    product_list = [
        "credit_card","debit_card","savings_account","loan_account","mortgage",
        "atm_service","online_banking","mobile_app","wire_transfer","investment_account"
    ]

print(f" Discovered Product Categories: {product_list}")

# --- Step 2: Tag each conversation with one or two products ---
print("️ Tagging each conversation with product(s)...")

system_prompt_tag = (
    "You are a banking complaint classifier. "
    "Given a conversation between a customer and the bank, identify which bank product(s) it relates to "
    "from the provided taxonomy. Return strictly as JSON object: {\"products\": [\"item1\", \"item2\"]}. "
    "Use only terms from the taxonomy. Do not invent new ones."
)

taxonomy_str = ", ".join(product_list)

def tag_products(text: str) -> list:
    user_prompt = (
        f"Taxonomy: [{taxonomy_str}]\n"
        f"Conversation: {text}\n"
        f"Return JSON now."
    )
    try:
        r = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt_tag},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=120,
            temperature=0.2
        )
        out = r["choices"][0]["message"]["content"].strip()
        data = json.loads(out)
        tags = [p for p in data.get("products", []) if p in product_list]
        if not tags:
            low = text.lower()
            for p in product_list:
                if p.split("_")[0] in low:
                    return [p]
        return tags[:2]
    except Exception:
        return []

df["BankProducts"] = df[text_col].apply(tag_products)
df["MainProduct"] = df["BankProducts"].apply(lambda lst: lst[0] if lst else "unclassified")

# --- Step 3: Aggregate to find most problematic products ---
print(" Aggregating most problematic products...")

summary = (
    df.groupby("MainProduct")["AI_CriticalityScore"]
      .agg(["count","mean"])
      .rename(columns={"count":"IncidentCount","mean":"AvgCriticality"})
      .sort_values(["IncidentCount","AvgCriticality"], ascending=[False,False])
)

print("\nTop Problematic Bank Products:")
print(summary.head(10))

# --- Save results ---
df.to_csv(CSV_OUTPUT, index=False, encoding="utf-8-sig")
summary.to_csv(os.path.join(os.path.dirname(CSV_OUTPUT), "bank_products_summary.csv"))

print(f"\n Saved detailed file: {CSV_OUTPUT}")
print(f" Saved summary file: bank_products_summary.csv")
