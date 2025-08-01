import os, re, pathlib, hashlib
import pandas as pd
import numpy as np
import pdfplumber
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from pdf2image import convert_from_path
from PIL import Image
import pytesseract, faiss, textwrap, warnings, tqdm, email

def extract_text(path: pathlib.Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        txt = "\n".join([p.extract_text() or "" for p in pdfplumber.open(path).pages])
        if len(txt.strip()) < 100:
            images = convert_from_path(path, dpi=300, fmt="png")
            txt = "\n".join([pytesseract.image_to_string(img) for img in images])
        return txt
    if ext in {".docx", ".doc"}:
        from docx import Document
        return "\n".join([p.text for p in Document(path).paragraphs])
    if ext == ".eml":
        with open(path, "rb") as f:
            msg = email.message_from_binary_file(f)
        if msg.is_multipart():
            parts = [p.get_payload(decode=True) for p in msg.walk() if p.get_content_type()=="text/plain"]
            return "\n".join([p.decode(errors="ignore") for p in parts])
        return msg.get_payload(decode=True).decode(errors="ignore")
    if ext in {".png", ".jpg", ".jpeg", ".tiff"}:
        return pytesseract.image_to_string(Image.open(path))
    return path.read_text(errors="ignore")

def clean(t:str)->str:
    t = re.sub(r"(\w+)-\n(\w+)", r"\1\2", t)
    return re.sub(r"\s+\n", "\n", t).strip()

BASE = pathlib.Path("quick_poc")
RAW  = BASE / "data" / "raw"
PRO  = BASE / "data" / "processed"
PRO.mkdir(parents=True, exist_ok=True)

MAX_TOKS, OVERLAP = 1800, 0.20
rows = []

print(f"🔍 Reading from: {RAW}")
for path in tqdm.tqdm(list(RAW.glob("*"))):
    if not path.is_file() or path.suffix.lower() == ".json":
        continue
    txt = clean(extract_text(path))
    words = txt.split()
    step  = int(MAX_TOKS*(1-OVERLAP))
    for i in range(0,len(words),step):
        chunk = words[i:i+MAX_TOKS]
        rows.append({
            "doc": path.stem,
            "page": i,
            "chunk_id": hashlib.md5(" ".join(chunk).encode()).hexdigest()[:12],
            "clean_text": " ".join(chunk)
        })

bank = pd.DataFrame(rows)
bank.to_parquet(PRO/"clause_bank.parquet", index=False)
print(f"✅ Saved clause_bank.parquet with {len(bank)} chunks")

# Encode
embedder = SentenceTransformer("all-MiniLM-L6-v2")
vecs = embedder.encode(bank.clean_text.tolist(), batch_size=128, show_progress_bar=True).astype("float32")
faiss.normalize_L2(vecs)

index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
faiss.write_index(index, str(PRO/"faiss.index"))

print("✅ FAISS index saved to:", PRO/"faiss.index")
