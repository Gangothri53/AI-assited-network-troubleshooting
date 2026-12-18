from google import genai

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="Explain what a network router does in 2 simple sentences."
)

print(response.text)