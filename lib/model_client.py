import requests

DEFAULT_MODEL_NAME = "llama3.2"
DEFAULT_BASE_URL = "http://localhost:11434"


class ModelClientError(Exception):
    """Raised when the local model service cannot return a usable answer."""


def generate_answer(prompt, model_name=DEFAULT_MODEL_NAME, base_url=DEFAULT_BASE_URL):
    """Send the prompt to a local Ollama model and return the generated answer."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ModelClientError("Prompt must be a non-empty string.")

    url = f"{base_url.rstrip('/')}/api/generate"
    try:
        response = requests.post(
            url,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ModelClientError("The model request failed.") from exc

    if not isinstance(data, dict):
        raise ModelClientError("The model response was unusable.")

    answer = data.get("response")
    if not isinstance(answer, str) or not answer.strip():
        raise ModelClientError("The model response was missing or unusable.")

    return answer.strip()
