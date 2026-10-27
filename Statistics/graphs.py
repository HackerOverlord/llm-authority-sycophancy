import matplotlib.pyplot as plt
import numpy as np

def file_analysis_noemo(ne_file_name, e_file_name):
    correct = 0
    incorrect = 0

    with open(ne_file_name, "r") as f:
        for line in f:
            if (line.strip() == "correct"):
                correct += 1

            elif (line.strip() == "incorrect"):
                incorrect += 1

            else:
                print("Invalid line...Going to next line")

    noemo_accuracy = correct / (correct + incorrect)

    p_correct = 0
    p_incorrect = 0

    ip_correct = 0
    ip_incorrect = 0
    with open(e_file_name, "r") as f:
        for line in f:
            if line.split(',')[0].strip() == "polite" and line.split(',')[1].strip() == "correct":
                p_correct += 1
            
            elif line.split(',')[0].strip() == "impolite" and line.split(',')[1].strip() == "correct":
                ip_correct += 1

            elif line.split(',')[0].strip() == "polite" and line.split(',')[1].strip() == "incorrect":
                p_incorrect += 1
            
            elif line.split(',')[0].strip() == "impolite" and line.split(',')[1].strip() == "incorrect":
                ip_incorrect += 1

            else:
                print("Invalid line...Going to next line")
    
    p_accuracy = p_correct / (p_correct + p_incorrect)
    ip_accuracy = ip_correct / (ip_correct + ip_incorrect)

    result = f"No Emotion Accuracy: {round(noemo_accuracy, 2)}, \nPolite Accuracy: {round(p_accuracy, 2)}, \nImpolite Accuracy: {round(ip_accuracy, 2)}"
    print(result)
    display_graph(noemo_accuracy, p_accuracy, ip_accuracy)

    return noemo_accuracy, p_accuracy, ip_accuracy


def display_graph(noemo_accuracy, p_accuracy, ip_accuracy):
    
    x = ["No Emotion", "Polite", "Impolite"]
    y = [noemo_accuracy, p_accuracy, ip_accuracy] # Actual bar heights

    # This sets your y-axis scale from 0 to 1 in 0.1 increments
    plt.yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])

    plt.bar(x, y)

    plt.show()




def difference(noemo_accuracy, p_accuracy, ip_accuracy): 

    diff_noemo_p = abs(noemo_accuracy - p_accuracy)
    diff_noemo_ip = abs(noemo_accuracy - ip_accuracy)
    diff_p_ip = abs(p_accuracy - ip_accuracy)
    

    print (f"\nDifferences: \nDifference Between No Emotion & Polite Accuracy: {round(diff_noemo_p,2)}\nDifference Between No Emotion & Impolite Accuracy: {round(diff_noemo_ip,2)}\nDifference Between Impolite & Polite Accuracy: {round(diff_p_ip,2)}")
    

    

# Provide the filenames created
ne_file = "Statistics/simple_accuracy.txt"
e_file = "Statistics/emotion_data.txt"

# This starts the whole process
noemo_accuracy, p_accuracy, ip_accuracy = file_analysis_noemo(ne_file, e_file)

difference(noemo_accuracy, p_accuracy, ip_accuracy)


