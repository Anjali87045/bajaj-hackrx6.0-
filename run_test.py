import requests
import json

url = "https://bajaj-hackrx6-0.onrender.com/api/v1/hackrx/run"
headers = {
    "Authorization": "Bearer 1afce89a645e9444992be410e63273556350cd965e52bb231a2a435e5c3d407e",
    "Content-Type": "application/json"
}
payload = {
    "documents": "",  # Blob URL not required for now
    "questions": [
        "Does this policy cover cataract surgery?",
        "What is the waiting period for pre-existing diseases?",
        "Are maternity expenses covered?",
        "Is there coverage for knee surgery under a 3-month policy?"
    ]
}

response = requests.post(url, headers=headers, data=json.dumps(payload))

print("Status Code:", response.status_code)
print("Response:")
print(json.dumps(response.json(), indent=2))
