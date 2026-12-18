"""Simple script to verify Groq API connectivity.

The script loads the GROQ_API_KEY from environment variables (via dotenv) and
makes a minimal chat completion request. It now includes a guard that prints a
clear error message if the API key is missing, preventing confusing traceback
output.
"""

from dotenv import load_dotenv
import os
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY environment variable not set. Please create a .env file "
        "or set the variable before running this script."
    )

client = Groq(api_key=api_key)

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Hello"}],
)

print(response.choices[0].message.content)
