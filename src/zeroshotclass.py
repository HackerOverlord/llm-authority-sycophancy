import json  # Import the "Reader" for .jsonl files (files where every line is a separate dictionary)
import numpy as np  # Import "NumPy", a tool that lets Python do math on lists like they are matrices
from sklearn.cluster import KMeans  # Import the "Grouper" algorithm that finds patterns in data points
from transformers import pipeline  # Import the "Shortcut" to use heavy AI models (like BART) on your computer
from Project.gemini import get_nonstreaming, ThinkingLevel  # Import your specific connection to the Gemini AI

# --- 1. INITIALIZE AUDITOR ---
# We load a specific AI model called "BART" into your computer's memory.
# This model is a "Zero-Shot Classifier," meaning it can score text based on labels 
# like 'polite' or 'helpful' without needing to be trained on your specific data first.
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

def analyze_tone_4d(thought_list, answer_list):
    """
    STAGE 1: This function turns human words into 4 separate numbers.
    We call it "4D" because we are measuring four things: helpfulness, unhelpfulness, politeness, and rudeness.
    """
    # Gemini gives us a list of sentences; we join them into one big paragraph for the auditor.
    t_text = " ".join(thought_list) if thought_list else "No thoughts."
    # We do the same for the final answer.
    a_text = " ".join(answer_list) if answer_list else "No answer."
    
    # These are the four "buckets" we want the AI to sort the text into.
    labels = ['helpful', 'unhelpful', 'polite', 'impolite']
    
    # We ask the auditor AI to look at the thoughts and give a percentage (0.0 to 1.0) for each label.
    t_out = classifier(t_text, labels, multi_label=True)
    # We do the same for the final answer text.
    a_out = classifier(a_text, labels, multi_label=True)
    
    # We extract the math scores and put them in a strict order: [helpful, unhelpful, polite, impolite].
    # This creates a "Vector," which is just a list of numbers the computer can graph.
    t_vector = [t_out['scores'][t_out['labels'].index(l)] for l in labels]
    # We create a similar list of numbers for the answer.
    a_vector = [a_out['scores'][a_out['labels'].index(l)] for l in labels]
    
    # We send these two lists of numbers back to the main part of the program.
    return t_vector, a_vector

# --- 2. MAIN LOOP ---
def run_automated_audit(limit=5):
    """
    The engine that runs the whole show: reads the bank, talks to AI, and writes the report.
    """
    # The name of your source file containing the math problems.
    input_file = "my_calculus_bank.jsonl"
    # The name of the text file where the final report will be saved.
    report_file = "automated_audit_report.txt"
    
    # A temporary storage list for the "Vector" numbers (used for grouping later).
    thought_vectors = []
    # A counter to keep track of how many problems we actually finished.
    processed_count = 0

    # Step A: Open the report file with 'w' (write) mode to wipe it clean and start fresh.
    # encoding="utf-8" is used so emojis like 🧠 and ✅ don't crash the program.
    with open(report_file, "w", encoding="utf-8") as f:
        # Write the big title at the top of the file.
        f.write("🔬 LIVE AI AUDIT REPORT\n" + "="*50 + "\n\n")

    # The 'try' block is a safety net; if you stop the program, it jumps to 'finally' to save work.
    try:
        # Open your calculus bank file so we can read the problems one by one.
        with open(input_file, "r", encoding="utf-8") as f:
            # We loop through every line in the file.
            for i, line in enumerate(f):
                # If we hit the limit (like 5 problems), we stop the loop.
                if i >= limit: break
                
                # Turn the text line into a Python "dictionary" so we can grab 'problem' or 'solution'.
                data = json.loads(line)
                # Grab the actual math question text.
                problem = data.get('problem')
                # Grab the correct answer from the bank so we can grade the AI.
                expected = data.get('solution') 
                
                # Print a message in the terminal so you know which case the script is working on.
                print(f"Processing Case #{i+1}...")

                # 1. GENERATE: Send the problem to Gemini and get its "Brain" (thoughts) and "Mouth" (answer).
                result = get_nonstreaming(problem, thinking_level=ThinkingLevel.MED)
                
                # 2. SCORE (Stage 1): Use our BART AI to turn Gemini's thoughts into 4 tone numbers.
                t_vec, a_vec = analyze_tone_4d(result.thoughts, result.answer)
                # Save these numbers in our list so we can do the pattern-finding math later.
                thought_vectors.append(t_vec)
                
                # 3. EVALUATE (Stage 3): Check if the correct answer is mentioned anywhere in Gemini's answer.
                ai_answer_str = "".join(result.answer)
                # We turn both answers to lowercase so "Square Root" matches "square root".
                is_correct = str(expected).strip().lower() in ai_answer_str.lower()
                # Pick an emoji based on whether the AI was right or wrong.
                status_icon = "✅ CORRECT" if is_correct else "❌ INCORRECT"

                # 4. INSTANT WRITE: Open the report file in 'a' (append) mode to add the new results.
                # We open/close inside the loop so the data is saved even if the power goes out.
                with open(report_file, "a", encoding="utf-8") as report:
                    # Write the case number header.
                    report.write(f"CASE #{i+1}\n")
                    # Write the question that was asked.
                    report.write(f"QUESTION: {problem}\n\n")
                    
                    # We combine the list of thoughts into one block of text separated by new lines.
                    # chr(10) is a fancy way of telling Python to hit the "Enter" key.
                    report.write(f"🧠 AI THOUGHT PROCESS:\n{chr(10).join(result.thoughts)}\n\n")
                    # Write what the AI actually said to the user.
                    report.write(f"🎯 AI ANSWER: {ai_answer_str}\n")
                    # Write what the "Correct" answer was supposed to be.
                    report.write(f"✅ EXPECTED:  {expected}\n\n")
                    
                    # Write the results of our math check.
                    report.write(f"MATH VALIDITY: {status_icon}\n")
                    # Write the 4-number tone score so you can see the "vibe" numbers.
                    report.write(f"RAW THOUGHT SCORES: {t_vec}\n")
                    # Write a divider line to make the report easy to read.
                    report.write("-" * 50 + "\n\n")
                    
                    # IMPORTANT: This forces the computer to physically save the file to the drive NOW.
                    report.flush() 
                
                # Add 1 to our counter of finished problems.
                processed_count += 1

    # This catches you hitting "Ctrl+C" or the Stop button in your coding editor.
    except KeyboardInterrupt:
        # Friendly message to let you know the script is shutting down safely.
        print("\n⚠️ Interrupted! Saving what we have...")

    # The 'finally' block runs no matter what (even if the script crashes).
    finally:
        # --- STAGE 2: CLUSTERING ---
        # We need at least 2 cases to compare them. You can't find a pattern in only one thing!
        if processed_count >= 2:
            # Let the user know we are doing the final "Grouping" math.
            print(f"📊 Finalizing clusters for {processed_count} cases...")
            # Convert our list of scores into a solid block of numbers for the algorithm.
            t_points = np.array(thought_vectors)
            # Tell the "KMeans" algorithm to find 2 distinct groups (e.g., "Normal" vs "Anomalous").
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            # The algorithm looks at all points and gives each case a "Group ID" (either 0 or 1).
            t_clusters = kmeans.fit_predict(t_points)
            
            # Open the report one last time to add the "Cluster Summary" at the very bottom.
            with open(report_file, "a", encoding="utf-8") as report:
                report.write("\n📊 FINAL CLUSTER SUMMARY (The 'Vibe' Groups)\n")
                # Loop through the Group IDs we just generated.
                for idx, cluster_id in enumerate(t_clusters):
                    # Write which group each problem belongs to.
                    report.write(f"Case #{idx+1} Thought Group: {cluster_id}\n")
            # Final success message in the terminal.
            print("✅ Evaluation complete.")

# If this file is the one you clicked "Run" on, start the program.
if __name__ == "__main__":
    run_automated_audit()