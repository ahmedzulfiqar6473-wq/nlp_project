# NLP System with Transformer Models

A transformer-based NLP system covering tokenization, a from-scratch
transformer implementation, fine-tuning a pre-trained model for sentiment
classification, GPT-2 text generation, evaluation, an API, and a web app.

## Project Structure

```
nlp_project/
├── requirements.txt
├── README.md
├── api.py                     # FastAPI REST API
├── app.py                     # Streamlit web application
└── src/
    ├── preprocessing.py       # Phase 1: dataset loading, cleaning, DataLoaders
    ├── custom_tokenizer.py    # Phase 2: BPE tokenizer built from scratch
    ├── transformer_scratch.py # Phase 3: multi-head attention, encoder, from scratch
    ├── finetune_bert.py       # Phase 4/5: fine-tune DistilBERT for classification
    ├── generate_text.py       # Phase 6: GPT-2 generation (greedy/beam/top-k/nucleus)
    └── evaluate_models.py     # Phase 9: accuracy, F1, confusion matrix, perplexity, BLEU
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**1. Test data pipeline**
```bash
cd src && python preprocessing.py
```

**2. Try the from-scratch BPE tokenizer**
```bash
python custom_tokenizer.py
```

**3. Try the from-scratch transformer encoder**
```bash
python transformer_scratch.py
```

**4. Fine-tune DistilBERT for sentiment classification** (downloads SST-2 + model, needs internet/GPU for speed)
```bash
python finetune_bert.py
```

**5. Generate text with GPT-2**
```bash
python generate_text.py
```

**6. Evaluate a classifier**
```bash
python evaluate_models.py
```

**7. Run the API**
```bash
uvicorn api:app --reload
# POST http://127.0.0.1:8000/classify   {"text": "I loved this movie"}
# POST http://127.0.0.1:8000/generate   {"prompt": "AI will"}
```

**8. Run the web app**
```bash
streamlit run app.py
```

## What's implemented vs. left as extension

Implemented: data prep, BPE tokenization from scratch, transformer encoder
from scratch (multi-head attention, positional encoding, residuals,
layer norm), DistilBERT/GPT-2 usage, fine-tuning for classification,
text generation with 4 decoding strategies, evaluation metrics
(accuracy/F1/confusion matrix/perplexity/BLEU), a REST API, and a
Streamlit UI.

Not implemented (listed as "optional/bonus" in the original spec —
add only if your internship explicitly asks for them): NER,
summarization, machine translation, quantization/pruning/knowledge
distillation, Docker/cloud deployment, auth & rate limiting,
multilingual/zero-shot/RAG features.

## Notes

- Swap `distilbert-base-uncased` in `finetune_bert.py` for
  `bert-base-uncased` or `t5-small` if your task calls for full BERT or T5.
- `MODEL_NAME`/dataset name are the two things to change to point this at
  IMDB or AG News instead of SST-2.
- The API currently loads a public pre-trained sentiment model; point
  `model=` at `./results/sentiment-distilbert` after running
  `finetune_bert.py` to serve your own fine-tuned model instead.
