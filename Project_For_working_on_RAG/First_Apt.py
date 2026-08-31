import os
import requests

API_KEY = os.environ["GROQ_API_KEY"]

url = "https://api.groq.com/openai/v1/models"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

response = requests.get(url, headers=headers)

print("Status:", response.status_code)

data = response.json()

if response.ok:
    for model in data["data"]:
        print(model["id"])
else:
    print(data)