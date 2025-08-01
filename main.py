from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import List
import os, pathlib, json
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import textwrap

# Constants
AUTH_TOKEN = "1afce89a645e9444992be410e63273556350cd965e52bb231a2a435e5c3d407e"
BASE = pathlib.Path("./quick_poc")
PRO = BASE / "data" / "processed"

# Load assets
bank = pd.read_parquet(PRO / "clause_bank.parquet")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
bm25 = BM25Okapi(bank.clean_text.str.split().tolist())
index = faiss.read_index(str(PRO / "faiss.index"))

# FastAPI app
app = FastAPI()

class QueryInput(BaseModel):
    documents: str  # ignored in this implementation
    questions: List[str]

@app.post("/api/v1/hackrx/run")
def run_queries(q: QueryInput, request: Request = None):
    # Authentication
    auth = request.headers.get("Authorization")
    if not auth or not auth.endswith(AUTH_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")

    output = {"answers": []}
    for question in q.questions:
        hits = hybrid_search(question, final_k=10)
        top_clause = hits.iloc[0].clean_text
        # Dummy logic for decision - to be replaced with LLM or rules
        decision = "Approved" if "covered" in top_clause.lower() else "Not Approved"
        amount = 20000 if decision == "Approved" else 0
        justification = textwrap.shorten(top_clause, width=300)

        output["answers"].append({
            "decision": decision,
            "amount": amount,
            "justification": justification
        })
    return output

def hybrid_search(query:str, k_dense=100, final_k=10):
    # 1. dense
    qv = embedder.encode([query]).astype("float32")
    faiss.normalize_L2(qv)
    scores, idx = index.search(qv, k_dense)
    dense_hits = bank.iloc[idx[0]].copy()
    dense_hits["dense_score"] = scores[0]

    # 2. sparse
    sparse_scores = bm25.get_scores(query.split())
    sparse_hits = bank.iloc[(-sparse_scores).argsort()[:k_dense]].copy()
    sparse_hits["dense_score"] = 0

    # 3. merge + dedupe
    pool = pd.concat([dense_hits, sparse_hits]).drop_duplicates("chunk_id")

    # 4. re-rank
    ce_scores = reranker.predict(list(zip([query]*len(pool), pool.clean_text.tolist())), batch_size=32)
    pool["ce"] = ce_scores
    return pool.sort_values("ce", ascending=False).head(final_k)
