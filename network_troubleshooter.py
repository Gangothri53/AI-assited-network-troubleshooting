from google import genai

client = genai.Client()

problem = """
PC1 cannot access the internet.

IP address: 192.168.1.10
Default gateway: 192.168.1.1

Ping to the gateway succeeds.
Ping to 8.8.8.8 fails.
"""

prompt = f"""
You are a network troubleshooting assistant.

Analyze the following network problem:

{problem}

Give your response in this format:

Diagnosis:
Possible Causes:
Recommended Checks:
Suggested Solution:
"""

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=prompt
)

print(response.text)