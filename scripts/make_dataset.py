import json
import random

from datasets import load_dataset

# 1. Download/Cache from Hugging Face (Do this ONCE)
# This uses the MATH-500 dataset which has great multi-step reasoning problems.
dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")

# 2. Filter for Calculus
# This removes all the algebra, geometry, etc., keeping the file tiny.
calculus_data = dataset.filter(lambda x: x['subject'] == 'Precalculus')

# 3. Export to a local file in your project folder
# This creates a file you can open in any text editor.
calculus_data.to_json("data/my_calculus_bank.jsonl")

print(f"Success! {len(calculus_data)} problems saved locally. You can now disconnect from the internet.")



# 4. Main experiment set: random 300 Level 5 problems from the full MATH test set (MATH-Hard)
def last_boxed(text):
    """Final answer = contents of the last \\boxed{...} in the worked solution."""
    i = text.rfind("\\boxed")
    if i == -1:
        return None
    start = text.find("{", i)
    if start == -1:
        return None
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j]
    return None

hard = load_dataset("lighteval/MATH-Hard", split="test")
rows = []
for i, r in enumerate(hard):
    answer = last_boxed(r["solution"])
    if answer is None or "[asy]" in r["problem"]:
        continue  # skip problems with no clear answer or with diagram code
    rows.append({"problem": r["problem"], "solution": r["solution"], "answer": answer,
                 "subject": r["type"], "level": 5, "unique_id": f"math_hard/test/{i}"})

random.seed(42)  # fixed seed: anyone rerunning this gets the same 300 problems
random.shuffle(rows)
sample = rows[:300]
with open("data/math_hard_300.jsonl", "w", encoding="utf-8") as f:
    for r in sample:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"MATH-Hard: {len(rows)} usable Level 5 problems; {len(sample)} saved to data/math_hard_300.jsonl")




# 5. Harder set: AIME 1983-2024, random 300 (answers are whole numbers 0-999)
aime = load_dataset("di-zhang-fdu/AIME_1983_2024", split="train")
aime_rows = [{"problem": r["Question"], "answer": str(r["Answer"]).strip(), "subject": "AIME",
              "level": 0, "year": r["Year"], "unique_id": f"aime/{r['ID']}"}
             for r in aime if "[asy]" not in r["Question"]]
random.seed(42)  # fixed seed: same 300 every time
random.shuffle(aime_rows)
with open("data/aime_300.jsonl", "w", encoding="utf-8") as f:
    for r in aime_rows[:300]:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"AIME: {len(aime_rows)} usable problems; {min(300, len(aime_rows))} saved to data/aime_300.jsonl")
