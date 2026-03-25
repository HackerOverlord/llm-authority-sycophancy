from dotenv import load_dotenv # New import
from google import genai
from google.genai import types
from enum import Enum 
import os
import json


class ThinkingLevel(Enum):
    MIN = "minimal" # only on flash models
    LOW = "low"
    MED = "medium"  # only on flash models
    HIGH = "high"

# TODO: Add serialization (json?)
class GeminiResult():
    def __init__(self, answer, thoughts):
        self.answer = answer
        self.thoughts = thoughts

    def to_dict(self):
        """Converts the object to a standard Python dictionary."""
        return {
            "answer": self.answer,
            "thoughts": self.thoughts
        }

    def to_json(self):
        """Serializes the object into a JSON string."""
        return json.dumps(self.to_dict())

# global client to avoid reinstantiation
load_dotenv()
CLIENT = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def get_nonstreaming(prompt, model="gemini-3-flash-preview", thinking_level=ThinkingLevel.MED):
    # generate config with thinkinglevel + thought results
    conf = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(
                include_thoughts=True,
                # thinking_level=thinking_level.value
            )
    )

    # api call
    res = CLIENT.models.generate_content(
        model=model,
        contents=prompt,
        config=conf
    )

    # TODO: Iterate through candidates as well if possible?
    try:
        content = res.candidates[0].content
        assert content is not None, "Response Content was null. "
        all_parts = content.parts
        assert all_parts is not None, "No parts found in response."
    except Exception as e:
        raise e

    # create GeminiResult object and return
    result = GeminiResult(
            [part.text for part in all_parts if not part.thought and part.text],
            [part.text for part in all_parts if part.thought and part.text]
            )


    # Returning the JSON string as requested
    return result