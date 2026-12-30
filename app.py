
import streamlit as st
import random
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SmartPDF Tutor", page_icon="📚")

st.title("📚 SmartPDF Tutor")
st.subheader("Intelligent Document Assistant")
st.write("Upload your PDF document and get instant answers, summaries, quizzes, and important questions.")

uploaded_file = st.file_uploader("Upload PDF Document", type="pdf")

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    st.success(f"Document processed successfully. {len(chunks)} sections found.")

    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):
        if question:
            vectorizer = TfidfVectorizer()
            vectors = vectorizer.fit_transform(chunks + [question])
            scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
            best = scores.argmax()
            st.write("### Answer")
            st.write(chunks[best])
        else:
            st.warning("Please enter a question.")

    if st.button("Generate Summary"):
        st.write("### Document Summary")
        for c in chunks[:3]:
            st.write(c)

    if st.button("Start Quiz"):
        st.write("### Quiz")
        sentences = []
        for c in chunks:
            for s in c.split("."):
                s = s.strip()
                if len(s.split()) > 8:
                    sentences.append(s)
        if len(sentences) >= 5:
            quiz = random.sample(sentences, 5)
            for i, s in enumerate(quiz, 1):
                words = s.split()
                long_words = [w for w in words if len(w) > 6]
                if long_words:
                    answer = random.choice(long_words)
                    question_text = s.replace(answer, "______", 1)
                    st.write(f"**Q{i}.** {question_text}")
                    with st.expander(f"View Answer {i}"):
                        st.write(answer)
        else:
            st.warning("Not enough content to generate a quiz.")

    if st.button("Important Questions"):
        st.write("### Important Questions")
        sentences = []
        for c in chunks:
            for s in c.split("."):
                s = s.strip().replace("\n", " ")
                if 8 < len(s.split()) < 30:
                    sentences.append(s)

        keywords = ["define", "definition", "explain", "important", "advantage", "disadvantage", "difference", "types", "function", "process", "example", "called", "known as"]
        scored = []
        for s in sentences:
            score = sum(2 for k in keywords if k in s.lower())
            score += len(s.split()) / 20
            scored.append((score, s))

        scored.sort(reverse=True)
        top = scored[:5]

        if top:
            for i, (score, s) in enumerate(top, 1):
                st.write(f"**Q{i}.** Explain: {s}")
        else:
            st.warning("No important questions found.")
