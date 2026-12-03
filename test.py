from dotenv import load_dotenv
import os
import sys
from groq import Groq

# Load environment variables from a .env file if present.
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    sys.stderr.write("Error: GROQ_API_KEY environment variable not set. Please set it before running the test.\n")
    sys.exit(1)

client = Groq(api_key=api_key)

try:
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(response.choices[0].message.content)
except Exception as e:
    sys.stderr.write(f"Groq API request failed: {e}\n")
    sys.exit(1)
