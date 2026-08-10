"""
Phase 11 - Web Application
Streamlit UI for text classification and text generation.
Run with: streamlit run app.py
"""

import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="NLP Transformer System", layout="centered")


@st.cache_resource
def load_classifier():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )


@st.cache_resource
def load_generator():
    return pipeline("text-generation", model="gpt2")


st.title("🧠 NLP System with Transformer Models")
task = st.sidebar.radio("Choose a task", ["Sentiment Classification", "Text Generation"])

if task == "Sentiment Classification":
    st.subheader("Sentiment / Text Classification")
    text = st.text_area("Enter text", "This project turned out better than I expected!")
    if st.button("Classify"):
        with st.spinner("Running model..."):
            clf = load_classifier()
            result = clf(text)[0]
        st.success(f"**Label:** {result['label']}  |  **Confidence:** {result['score']:.2%}")

else:
    st.subheader("Text Generation")
    prompt = st.text_area("Enter a prompt", "The future of artificial intelligence is")
    col1, col2 = st.columns(2)
    max_tokens = col1.slider("Max new tokens", 10, 200, 60)
    sampling = col2.selectbox("Decoding strategy", ["Greedy", "Top-k", "Nucleus (top-p)"])

    gen_kwargs = {"max_new_tokens": max_tokens, "pad_token_id": 50256}
    if sampling == "Greedy":
        gen_kwargs.update(do_sample=False)
    elif sampling == "Top-k":
        gen_kwargs.update(do_sample=True, top_k=50)
    else:
        gen_kwargs.update(do_sample=True, top_p=0.9, top_k=0)

    if st.button("Generate"):
        with st.spinner("Generating..."):
            gen = load_generator()
            output = gen(prompt, **gen_kwargs)[0]["generated_text"]
        st.write(output)

st.sidebar.markdown("---")
st.sidebar.caption("Models: DistilBERT (classification) · GPT-2 (generation)")
