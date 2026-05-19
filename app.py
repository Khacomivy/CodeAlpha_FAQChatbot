"""
CodeAlpha AI Internship — Task 2
FAQ Chatbot
Author: Ivy Khaki Dagojo (Student ID: CA/DF1/69629)

A chatbot that answers Frequently Asked Questions about CodeAlpha's
internship program. It uses Natural Language Processing (NLP) to match
the user's question to the most similar FAQ in its knowledge base.

How the matching works (in plain English):
  1. Both the FAQ questions and the user's question are converted into
     a numerical form using TF-IDF (Term Frequency – Inverse Document
     Frequency). TF-IDF gives importance to words that appear in this
     question but are rare across all the other questions.
  2. We then compute the "cosine similarity" between the user's question
     vector and every FAQ vector. Cosine similarity is a number between
     0 (totally different) and 1 (identical).
  3. The FAQ with the highest similarity wins. If even the best score is
     below a confidence threshold, we admit we don't know the answer.

Run with:
    streamlit run app.py
"""

import json
import re
import string
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Try to load NLTK for richer text preprocessing. If NLTK or its data is
# unavailable, we fall back to a simple lowercasing + punctuation strip,
# which still works perfectly with TF-IDF.
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    # Download the small data packages we need (only once).
    for resource, path in [
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)

    _STOPWORDS = set(stopwords.words("english"))
    _LEMMATIZER = WordNetLemmatizer()
    NLTK_READY = True
except Exception:
    NLTK_READY = False
    _STOPWORDS = set()
    _LEMMATIZER = None


# ---------- Text preprocessing ----------
def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, remove stopwords, lemmatize.

    This 'cleans' the text so that, for example, 'Running' and 'run' look
    the same to the matcher, and tiny common words like 'the' don't drown
    out the meaningful ones.
    """
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    tokens = text.split()
    if NLTK_READY:
        tokens = [
            _LEMMATIZER.lemmatize(t) for t in tokens if t and t not in _STOPWORDS
        ]
    return " ".join(tokens)


# ---------- Load the FAQ knowledge base ----------
@st.cache_data
def load_faqs():
    """Read the FAQ pairs from faqs.json (same folder as this script)."""
    faq_path = Path(__file__).parent / "faqs.json"
    with open(faq_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------- Build the TF-IDF model ----------
@st.cache_resource
def build_model(faqs):
    """Convert all FAQ questions into TF-IDF vectors once, up front."""
    questions = [item["question"] for item in faqs]
    processed = [preprocess(q) for q in questions]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(processed)
    return vectorizer, matrix


# ---------- Find the best matching FAQ ----------
def find_answer(user_question, faqs, vectorizer, matrix, threshold=0.25):
    """Return (answer, confidence, matched_question).

    If no FAQ is similar enough, returns a polite fallback.
    """
    cleaned = preprocess(user_question)
    user_vec = vectorizer.transform([cleaned])
    similarities = cosine_similarity(user_vec, matrix).flatten()
    best_idx = int(similarities.argmax())
    best_score = float(similarities[best_idx])

    if best_score < threshold:
        return (
            "Sorry, I don't have a confident answer to that yet. "
            "Try rephrasing your question, or ask about CodeAlpha's "
            "internship duration, certificates, tasks, or submission process.",
            best_score,
            None,
        )

    return faqs[best_idx]["answer"], best_score, faqs[best_idx]["question"]


# ==================== STREAMLIT UI ====================

st.set_page_config(
    page_title="CodeAlpha FAQ Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 CodeAlpha FAQ Chatbot")
st.caption("CodeAlpha AI Internship — Task 2 | Built by Ivy Khaki Dagojo")
st.write(
    "Ask me anything about the **CodeAlpha internship program** — "
    "duration, certificates, tasks, submissions, perks, and more."
)

# Load data and build the model once.
faqs = load_faqs()
vectorizer, matrix = build_model(faqs)

# Maintain chat history across interactions.
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"Hi! I know the answers to {len(faqs)} common questions about "
                "CodeAlpha. Ask away — for example: *'How long is the internship?'*"
            ),
        }
    ]

# Render the chat history.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Get the next user message.
if user_input := st.chat_input("Type your question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    answer, score, matched_q = find_answer(user_input, faqs, vectorizer, matrix)
    with st.chat_message("assistant"):
        st.markdown(answer)
        if matched_q:
            st.caption(f"📎 Matched FAQ: *{matched_q}*  •  confidence: {score:.0%}")
    st.session_state.messages.append({"role": "assistant", "content": answer})

# Sidebar — show the full FAQ list for transparency.
with st.sidebar:
    st.header("📚 Knowledge base")
    st.caption(f"{len(faqs)} FAQs loaded")
    for i, item in enumerate(faqs, 1):
        with st.expander(f"{i}. {item['question']}"):
            st.write(item["answer"])

    st.divider()
    if st.button("🔄 Clear chat"):
        st.session_state.messages = []
        st.rerun()
