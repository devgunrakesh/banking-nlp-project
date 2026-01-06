# generate_bank_calls_paged.py
from llama_cpp import Llama
import os, csv, re, time

MODEL_PATH = r"C:\Users\n12000\PycharmProjects\pythonProject14\Mistral-7B-Instruct-v0.2.Q4_K_M.gguf"
OUTPUT_DIR = r"C:\Users\n12000\PycharmProjects\pythonProject14\Output"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "bank_calls_generated.csv")

TARGET_ROWS = 150
BATCH_SIZE  = 50
RETRIES_PER_BATCH = 2  # რამდენჯერ ვცადოთ, თუ ნაკლები მოვიდა

llm = Llama(model_path=MODEL_PATH, n_ctx=4096, n_threads=8, verbose=False)

HEADER = ["ConversationID","CreatedTime","Channel","CustomerText","OperatorText","Status"]

BASE_RULES = """
STRICT CSV rows with columns: ConversationID,CreatedTime,Channel,CustomerText,OperatorText,Status
Rules:
- ConversationID: numeric and must be within the requested range only.
- CreatedTime: yyyy-mm-dd hh:mm:ss
- Channel: one of [Phone, In-App Chat, Web Chat]
- CustomerText: coherent paragraph (3–4 short sentences) summarizing 3–5 turns from customer
- OperatorText: coherent paragraph (3–4 short sentences) summarizing 3–5 turns from operator
- Status: one of [Open, Investigating, Escalated, Resolved, Closed]
Content topics vary across rows (cards, ATM, online banking, loans/mortgages, transfers/SWIFT, login/2FA, fees/interest).
STRICT requirements:
- Output ONLY CSV rows (no header, no prose, no markdown).
- Commas separate fields; if text contains commas, wrap the whole field in double quotes.
- English only; concise and realistic.
"""

SYSTEM_MSG = "You simulate realistic bank contact-center conversations and output strict CSV rows only."

def make_prompt(start_id, end_id):
    return f"""
Generate STRICT CSV rows for the following ConversationID range: {start_id}..{end_id}

{BASE_RULES}

Output exactly one row per ID in {start_id}..{end_id}, in ascending ID order.
"""

def call_model(prompt, max_tokens=2400, temperature=0.6, top_p=0.9, repeat_penalty=1.1):
    resp = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty
    )
    return resp["choices"][0]["message"]["content"]

def parse_rows(text):
    # დავტოვოთ მხოლოდ რიგები სადაც მძიმე მაინც არის
    lines = [ln.strip() for ln in text.splitlines() if "," in ln]
    # უვარგისი „ებადქოტილი“ ტექსტების მოცილება (კოდბლოკები და მისგვანი)
    lines = [re.sub(r"^```.*|```$", "", ln).strip() for ln in lines if ln.strip()]
    return lines

def extract_ids(lines):
    ids = []
    for ln in lines:
        # CSV-ის პირველი ველი უნდა იყოს ConversationID
        m = re.match(r'\s*"?(?P<id>\d+)"?\s*,', ln)
        if m:
            ids.append(int(m.group("id")))
    return ids

def filter_to_range(lines, start_id, end_id):
    kept = []
    for ln in lines:
        m = re.match(r'\s*"?(?P<id>\d+)"?\s*,', ln)
        if not m:
            continue
        cid = int(m.group("id"))
        if start_id <= cid <= end_id:
            kept.append(ln)
    # დუბლიკატების მოცილება ბოლო შეხვედრით
    seen = set()
    uniq = []
    for ln in kept:
        cid = int(re.match(r'\s*"?(?P<id>\d+)"?\s*,', ln).group("id"))
        if cid in seen:
            continue
        seen.add(cid)
        uniq.append(ln)
    # სორტი ID-ით
    uniq.sort(key=lambda x: int(re.match(r'\s*"?(?P<id>\d+)"?\s*,', x).group("id")))
    return uniq

def request_batch(start_id, end_id):
    prompt = make_prompt(start_id, end_id)
    text = call_model(prompt)
    lines = parse_rows(text)
    lines = filter_to_range(lines, start_id, end_id)
    return lines

def missing_ids_in_range(lines, start_id, end_id):
    got = set(extract_ids(lines))
    wanted = set(range(start_id, end_id+1))
    return sorted(list(wanted - got))

def request_missing(start_id, end_id, missing_ids):
    # ვთხოვთ მხოლოდ დაკარგულებს
    ids_s = ",".join(str(i) for i in missing_ids)
    prompt = f"""
Generate STRICT CSV rows ONLY for these IDs: {ids_s}

{BASE_RULES}

Output exactly one row for each ID above; one line per ID; ascending ID order.
"""
    text = call_model(prompt, max_tokens=1200)
    lines = parse_rows(text)
    # ამოსორტირეთ და დატოვეთ მხოლოდ მოთხოვნილი
    filtered = []
    for ln in lines:
        m = re.match(r'\s*"?(?P<id>\d+)"?\s*,', ln)
        if not m:
            continue
        cid = int(m.group("id"))
        if cid in set(missing_ids):
            filtered.append(ln)
    filtered.sort(key=lambda x: int(re.match(r'\s*"?(?P<id>\d+)"?\s*,', x).group("id")))
    return filtered

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_lines = []

    for batch_start in range(1, TARGET_ROWS+1, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE - 1, TARGET_ROWS)
        print(f"Generating batch {batch_start}..{batch_end} ...")
        lines = request_batch(batch_start, batch_end)

        # თუ ნაკლებია, ვცადოთ ხელახლა დაკარგული ID-ები
        attempts = 0
        while attempts < RETRIES_PER_BATCH:
            miss = missing_ids_in_range(lines, batch_start, batch_end)
            if not miss:
                break
            print(f"Missing IDs in {batch_start}..{batch_end}: {miss} -> retrying just these")
            add = request_missing(batch_start, batch_end, miss)
            # შერწყმა
            existing_ids = set(extract_ids(lines))
            for ln in add:
                cid = int(re.match(r'\s*"?(?P<id>\d+)"?\s*,', ln).group("id"))
                if cid not in existing_ids:
                    lines.append(ln)
                    existing_ids.add(cid)
            # სორტი
            lines = filter_to_range(lines, batch_start, batch_end)
            attempts += 1
            # ცოტა პაუზა (საჭიროების შემთხვევაში)
            time.sleep(0.2)

        got_count = len(lines)
        print(f"Batch {batch_start}..{batch_end}: received {got_count} rows")
        all_lines.extend(lines)

    # საბოლოო გაწმენდა და დუბლიკატების მოცილება მთელ მასივში
    seen = set()
    uniq_all = []
    for ln in all_lines:
        m = re.match(r'\s*"?(?P<id>\d+)"?\s*,', ln)
        if not m:
            continue
        cid = int(m.group("id"))
        if cid in seen:
            continue
        seen.add(cid)
        uniq_all.append(ln)

    # დაალაგე ID-ით და ჩაწერე ფაილში
    uniq_all.sort(key=lambda x: int(re.match(r'\s*"?(?P<id>\d+)"?\s*,', x).group("id")))

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(HEADER) + "\n")
        for ln in uniq_all:
            f.write(ln.rstrip() + "\n")

    print(f"Done. Wrote {len(uniq_all)} rows to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
