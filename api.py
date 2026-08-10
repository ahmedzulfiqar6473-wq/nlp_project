"""
Phase 10 - API Development
FastAPI service exposing /classify and /generate endpoints.
Run with: uvicorn api:app --reload
"""

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="NLP Transformer API", version="1.0")

# Loaded once at startup. Swap "distilbert-base-uncased-finetuned-sst-2-english"
# for your own fine-tuned model path (e.g. "./results/sentiment-distilbert").
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)
generator = pipeline("text-generation", model="gpt2")


class ClassifyRequest(BaseModel):
    text: str


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    do_sample: bool = True
    top_p: float = 0.9


class BatchClassifyRequest(BaseModel):
    texts: list[str]


@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/classify", "/classify_batch", "/generate"]}


@app.post("/classify")
def classify(req: ClassifyRequest):
    result = classifier(req.text)[0]
    return {"text": req.text, "label": result["label"], "confidence": round(result["score"], 4)}


@app.post("/classify_batch")
def classify_batch(req: BatchClassifyRequest):
    results = classifier(req.texts)
    return [
        {"text": t, "label": r["label"], "confidence": round(r["score"], 4)}
        for t, r in zip(req.texts, results)
    ]


@app.post("/generate")
def generate(req: GenerateRequest):
    output = generator(
        req.prompt,
        max_new_tokens=req.max_new_tokens,
        do_sample=req.do_sample,
        top_p=req.top_p,
        pad_token_id=50256,
    )[0]["generated_text"]
    return {"prompt": req.prompt, "generated_text": output}
