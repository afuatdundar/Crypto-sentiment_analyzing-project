import requests
import os

class OpenRouterClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key if api_key else os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY must be provided or set as an environment variable.")
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"

    def send_prompt(self, prompt: str, model: str = "google/gemini-2.0-flash-001", max_tokens: int = 500, temperature: float = 0.7):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        try:
            response = requests.post(self.base_url, headers=headers, json=data)
            response.raise_for_status()  # Raise an HTTPError for bad responses (4xx or 5xx)
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as http_err:
            print(f"HTTP error occurred: {http_err}")
            print(f"Response content: {response.text}")
            return None
        except Exception as err:
            print(f"An error occurred: {err}")
            return None

if __name__ == "__main__":
    # Example usage (for testing purposes)
    # Set your API key as an environment variable: OPENROUTER_API_KEY="your_api_key_here"
    # Or uncomment the line below for direct testing (NOT recommended for production)
    # os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-..." 

    try:
        client = OpenRouterClient()
        test_prompt = "Merhaba, nasılsın?"
        print(f"Sending prompt: '{test_prompt}' to {client.base_url}")
        response_content = client.send_prompt(test_prompt)
        if response_content:
            print(f"Received response: {response_content}")
        else:
            print("Failed to get a response.")
    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")