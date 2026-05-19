# CodeAlpha_FAQChatbot

**CodeAlpha AI Internship — Task 2**
**Intern:** Ivy Khaki Dagojo
**Student ID:** CA/DF1/69629

An **NLP-powered FAQ Chatbot** that answers questions about the CodeAlpha internship program. The bot matches each user question to the closest FAQ in its knowledge base using **TF-IDF vectorisation** and **cosine similarity**, with NLP preprocessing (lemmatisation, stop-word removal) from **NLTK**.

---

## Features

- Interactive chat UI built with Streamlit
- 22 curated FAQs about the CodeAlpha internship
- NLP preprocessing: lowercasing, punctuation stripping, stop-word removal, lemmatisation
- TF-IDF + cosine similarity matching
- Confidence score and matched-question display for transparency
- Sidebar with the full knowledge base
- Graceful fallback when no FAQ matches well enough

---

## Tech Stack

| Component | Choice | Purpose |
|---|---|---|
| Language | Python 3.10+ | The whole project |
| UI | Streamlit | Chat interface |
| NLP preprocessing | NLTK | Stop-words + lemmatisation |
| Vectorisation | scikit-learn `TfidfVectorizer` | Turns text into numbers |
| Matching | scikit-learn `cosine_similarity` | Finds the closest FAQ |

---

## How It Works (in plain English)

1. **Knowledge base**: 22 question-answer pairs are loaded from `faqs.json`.
2. **Preprocessing**: Every question (FAQ + user input) is cleaned — lowercase, no punctuation, no common "the/is/a" stop-words, and lemmatised (so *running* and *run* count as the same word).
3. **Vectorisation**: All FAQ questions are converted into TF-IDF vectors — numerical fingerprints that capture which important words appear in each question.
4. **Matching**: The user's question is converted into the same kind of vector. We measure the **cosine similarity** (an angle-based similarity score from 0 to 1) between the user's vector and every FAQ vector.
5. **Answer**: The FAQ with the highest score wins. If even the best match scores below 25 %, the bot politely admits it doesn't know.

---

## How to Run

1. Make sure Python 3.10+ is installed (with *Add Python to PATH*).
2. Open this folder in VS Code, then open a terminal (`Terminal → New Terminal`).
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the chatbot:
   ```bash
   python -m streamlit run app.py
   ```
5. Your browser opens at `http://localhost:8501`. Start chatting!

---

## Try These Sample Questions

- *How long is the internship?*
- *Do I get a certificate?*
- *What's the GitHub repo name supposed to look like?*
- *Can I do just one task?*
- *What's the Music Generation task about?*
- *How do I contact CodeAlpha?*

---

## Project Structure

```
CodeAlpha_FAQChatbot/
├── app.py             # Streamlit chatbot
├── faqs.json          # FAQ knowledge base
├── requirements.txt   # Dependencies
└── README.md          # This file
```

---

## Acknowledgements

Built as part of the **CodeAlpha Artificial Intelligence Internship** (May–June 2026). Thank you to the CodeAlpha team for the opportunity.

#CodeAlpha #AI #NLP #Python #Chatbot
