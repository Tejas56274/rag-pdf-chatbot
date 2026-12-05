"""Simple sanity test for the Groq client.

Ensures that the required GROQ_API_KEY environment variable is present before
attempting to create a client. This prevents a confusing KeyError and makes the
script safe to run in environments where the variable may be missing.
"""

import os
from groq import Groq


def main() -> None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable not set. Please set it before running the test.")

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Hello"}],
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
