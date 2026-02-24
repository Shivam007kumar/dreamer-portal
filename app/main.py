import os
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from elasticsearch import Elasticsearch
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
app = FastAPI(title="Elastic Dreamer Ingestion API", version="2.0")

# CORS — allow Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

es = Elasticsearch(
    cloud_id=os.getenv("ELASTIC_CLOUD_ID"),
    api_key=os.getenv("ELASTIC_API_KEY"),
    request_timeout=60
)
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

INDEX_NAME = "dreamer-memory"
EMBEDDING_MODEL = "models/gemini-embedding-001"


# --- Models ---
class IngestRequest(BaseModel):
    namespace: str
    text: str
    doc_type: str = "note"


class TripletRequest(BaseModel):
    head: str
    relation: str
    tail: str
    namespace: str


# --- Health Check ---
@app.get("/health")
async def health():
    try:
        info = es.info()
        return {"status": "ok", "cluster": info.get("cluster_name", "unknown")}
    except Exception as e:
        return {"status": "degraded", "error": str(e)}


# --- List Namespaces ---
@app.get("/namespaces")
async def list_namespaces():
    try:
        result = es.search(
            index=INDEX_NAME,
            body={
                "size": 0,
                "aggs": {
                    "namespaces": {
                        "terms": {"field": "namespace", "size": 50}
                    }
                }
            }
        )
        namespaces = [
            {"name": b["key"], "count": b["doc_count"]}
            for b in result["aggregations"]["namespaces"]["buckets"]
        ]
        return {"namespaces": namespaces}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Ingest Note ---
@app.post("/ingest")
async def ingest(req: IngestRequest):
    if not req.namespace.strip() or not req.text.strip():
        raise HTTPException(status_code=400, detail="Namespace and text are required")
    if len(req.text) > 5000:
        raise HTTPException(status_code=400, detail="Text too long (max 5000 chars)")

    try:
        # 1. Vectorize with Gemini
        result = genai.embed_content(model=EMBEDDING_MODEL, content=req.text[:500])
        vector = result['embedding']

        # 2. Build document
        doc = {
            "content": req.text,
            "head": req.text[:50].strip(),
            "relation": "HAS_NOTE",
            "tail": req.text[:100].strip(),
            "doc_type": req.doc_type,
            "namespace": req.namespace.strip(),
            "vector": vector,
            "status": "dreamed",
            "timestamp": int(time.time() * 1000)
        }

        # 3. Index
        resp = es.index(index=INDEX_NAME, document=doc)
        return {
            "status": "ok",
            "message": f"Ingested into '{req.namespace}'",
            "doc_id": resp["_id"],
            "namespace": req.namespace,
            "preview": req.text[:100]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


# --- Ingest Triplet ---
@app.post("/ingest/triplet")
async def ingest_triplet(req: TripletRequest):
    if not all([req.head.strip(), req.relation.strip(), req.tail.strip(), req.namespace.strip()]):
        raise HTTPException(status_code=400, detail="All fields are required")

    try:
        text = f"{req.head} {req.relation.replace('_', ' ').lower()} {req.tail}"
        result = genai.embed_content(model=EMBEDDING_MODEL, content=text)
        vector = result['embedding']

        doc = {
            "content": text,
            "head": req.head.strip(),
            "relation": req.relation.strip().upper().replace(" ", "_"),
            "tail": req.tail.strip(),
            "doc_type": "triplet",
            "namespace": req.namespace.strip(),
            "vector": vector,
            "status": "dreamed",
            "timestamp": int(time.time() * 1000)
        }

        resp = es.index(index=INDEX_NAME, document=doc)
        return {
            "status": "ok",
            "message": f"Triplet ingested into '{req.namespace}'",
            "doc_id": resp["_id"],
            "triplet": f"({req.head}) -[{req.relation}]-> ({req.tail})"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


# --- Recent Documents ---
@app.get("/recent")
async def recent_docs(namespace: str = None, limit: int = 10):
    query = {"term": {"status": "dreamed"}}
    if namespace:
        query = {"bool": {"must": [
            {"term": {"status": "dreamed"}},
            {"term": {"namespace": namespace}}
        ]}}

    try:
        result = es.search(
            index=INDEX_NAME,
            body={
                "query": query,
                "sort": [{"timestamp": "desc"}],
                "size": limit,
                "_source": ["content", "namespace", "doc_type", "head", "relation", "tail", "timestamp"]
            }
        )
        docs = [hit["_source"] for hit in result["hits"]["hits"]]
        return {"documents": docs, "total": result["hits"]["total"]["value"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Stats ---
@app.get("/stats")
async def stats():
    try:
        total = es.count(index=INDEX_NAME)
        dreamed = es.count(index=INDEX_NAME, body={"query": {"term": {"status": "dreamed"}}})
        return {
            "total_documents": total["count"],
            "vectorized": dreamed["count"],
            "index": INDEX_NAME
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
