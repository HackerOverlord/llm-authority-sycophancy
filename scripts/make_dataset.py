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