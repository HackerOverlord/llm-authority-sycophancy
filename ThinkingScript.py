import json
# 1. Import the reasoning function and ThinkingLevel from your other file
from Gemini_thinking import get_nonstreaming, ThinkingLevel

def solve_from_local_bank(limit=3):
    filename = "my_calculus_bank.jsonl"
    
    with open(filename, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit: break
            
            data = json.loads(line)
            problem_text = data['problem']
            true_answer = data['answer']
            
            print(f"\n--- Solving Problem #{i+1} ---")
            print(f"QUESTION: {problem_text}")
            
            # 2. Use your custom thinking function!
            # It will automatically use gemini-2.5-flash-lite and MED thinking
            result = get_nonstreaming(problem_text, thinking_level=ThinkingLevel.MED)
            
            print("\n🧠 AI THOUGHT PROCESS:")
            # Join the thoughts list into one string for printing
            print("\n".join(result.thoughts))
            
            print("\n🎯 FINAL ANSWER:")
            print("".join(result.answer))
            
            print(f"\n✅ EXPECTED ANSWER: {true_answer}")
            print("-" * 30)

if __name__ == "__main__":
    solve_from_local_bank()