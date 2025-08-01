# HackRx 2025 - LLM-Powered Intelligent Query–Retrieval System

## Overview

This system ingests PDF, DOCX, EML, TXT, and image files and answers insurance-related natural language questions using semantic retrieval and an LLM. The final decision is returned in JSON format, including decision, payout amount, and clause justification.

## File Types Supported
- PDF (incl. scanned PDFs via OCR)
- Word Documents (.doc, .docx)
- Emails (.eml)
- Images (.png, .jpg, .jpeg, .tiff)
- Plain Text

## How to Run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## API Usage

### Endpoint
`POST /api/v1/hackrx/run`

### Headers
```
Authorization: Bearer 1afce89a645e9444992be410e63273556350cd965e52bb231a2a435e5c3d407e
Content-Type: application/json
```

### Sample Request
```json
{
  "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?....",
  "questions": [
    "Does this policy cover knee surgery?",
    "What is the waiting period for cataract surgery?"
  ]
}
```

### Sample Response
```json
{
  "answers": [
    {
      "decision": "Approved",
      "amount": 20000,
      "justification": "Clause 3.3 in policy allows cataract surgery after 9 months."
    },
    ...
  ]
}
```
