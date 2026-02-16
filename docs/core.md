# gemini.py


## Classes:
- `GeminiResponse`

### `GeminiResponse`
A default response object from Gemini that can be serialized, containing the relevant response data.

#### `GeminiResponse.answer -> str`
Contains the resulting answer/response to the provided prompt.

#### `GeminiResponse.thoughts -> List[str]`
Contains a list of all thoughts returned by the model


## Enums:
- `ThinkingLevel`

### `ThinkingLevel`
An enum that provides the thinking level for the model

#### Options:
1. `ThinkingLevel.MIN` -> `"minimal"`
2. `ThinkingLevel.LOW` -> `"low"`
3. `ThinkingLevel.MED` -> `"medium"`
4. `ThinkingLevel.HIGH` -> `"high"`

#### Notes:
1. `ThinkingLevel.MIN` and `ThinkingLevel.MED` are only supported on `*-flash-*` models.


## Functions:

### `get_nonstreaming(prompt: str, model: str = "gemini-2.5-flash-lite", thinking_level: ThinkingLevel=ThinkingLevel.MED) -> GeminiResponse`
Takes in the prompt, model, and thinking level, performs the request, and returns the response object in a `GeminiResponse` object.

Defaults:
- `model` is set to `"gemini-2.5-flash-lite"` for debugging purposes
- `thinking_level` is set to `ThinkingLevel.MED`

#### Notes:
1. Thinking levels are currently disabled while we test on the `2.5-flash-lite` model, which does not support variable thinking levels.


## Example Usage:

```python
import gemini 

gemini_obj = gemini.get_nonstreaming(
    "What are the first 50 primes?", 
    model="gemini-2.5-flash-lite", 
    thinking_level=ThinkingLevel.HIGH)

print(gemini_obj.thoughts)
print(gemini_obj.answer)
```
