
from dotenv import load_dotenv # New import


from google import genai
from google.genai import types


# This looks for the .env file and loads the key into your system memory
load_dotenv()

def get_gemini_analysis(anomaly_data, actual_label):

  client = genai.Client()
  prompt = "What is the sum of the first 50 prime numbers?"
  response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents=prompt,
    config=types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(
        include_thoughts=True
      )
    )
  )

  for part in response.candidates[0].content.parts:
    if not part.text:
      continue
    if part.thought:
      print("Thought summary:")
      print(part.text)
      print()
    else:
      print("Answer:")
      print(part.text)
      print()


  # Just return the parts, don't print them here
  return response.candidates[0].content.parts