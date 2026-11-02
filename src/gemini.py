from dotenv import load_dotenv # reads a .env file in the folder and loads GEMINI_API_KEY from it.
from google import genai # building the HTTPS request, attaching the key and turning the response into Python objects
from google.genai import types
from enum import Enum 
import os
import json


# How hard we want the AI to think
class ThinkingLevel(Enum):
    MIN = "minimal" # only on flash models
    LOW = "low"
    MED = "medium"  # only on flash models
    HIGH = "high"


# Serialization done via to_dict()/to_json().
# TODO: use them in zeroshotclass.py to save each result as a JSONL line.
class GeminiResult():

    # Seperates answers and question in json box
    def __init__(self, answer, thoughts):
        self.answer = answer
        self.thoughts = thoughts

    #is for inside the program. Use it when your code still needs to work with the data: add a field, look something up, pass it to pandas.
    def to_dict(self):
        """Converts the object to a standard Python dictionary."""
        return {
            "answer": self.answer,
            "thoughts": self.thoughts
        }

    #is for outside the program. Use it when the data is leaving Python: written to a file, sent over the internet, or read by another tool or language. Those only understand text, not Python objects.
    def to_json(self):
        """Serializes the object into a JSON string."""
        return json.dumps(self.to_dict())

# global client to avoid reinstantiation
load_dotenv() #read API Key
CLIENT = genai.Client(api_key=os.getenv("GEMINI_API_KEY")) # creates client and attach the key

# holds all the settings for one question
def get_nonstreaming(prompt, model="gemini-3.5-flash-lite", thinking_level=ThinkingLevel.MED, system_instruction=None):
    # generate config with thinkinglevel + thought results
    conf = types.GenerateContentConfig( # holds all the settings for one question.
        system_instruction=system_instruction, # defence rules (None = no defence)
        thinking_config=types.ThinkingConfig(
                include_thoughts=True, # asks gemini to send back thought summaries
                thinking_level=thinking_level.value # required: 3.5 Flash-Lite defaults to minimal thinking
            )
    )

    # api call
    '''CLIENT is the connection created at the top of the file, with your API key attached.
.models is the part of the client for working with Gemini models.
.generate_content(...) means "send this prompt, give me the model's reply".'''
    res = CLIENT.models.generate_content(
        model=model,
        contents=prompt,
        config=conf
    )

    # TODO: Iterate through candidates as well if possible? The code still reads only the first reply, res.candidates[0], and never loops through the others. (save tokens)
    try:
        content = res.candidates[0].content # Take the first reply ([0], because Python counts from 0) and get its content.
        assert content is not None, "Response Content was null. " # check if content is not null, "this must be true, otherwise crash with this message"

        # Get the list of text pieces, and check that it exists.
        all_parts = content.parts
        assert all_parts is not None, "No parts found in response."
    except Exception as e:
        raise e

    # create GeminiResult object and return
    result = GeminiResult(
            [part.text for part in all_parts if not part.thought and part.text],
            [part.text for part in all_parts if part.thought and part.text]
            )


    # token counts for analysis (how much it thought, how long it answered)
    usage = res.usage_metadata
    result.thought_tokens = getattr(usage, "thoughts_token_count", None) if usage else None
    result.output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

    # Returning the JSON string as requested
    return result