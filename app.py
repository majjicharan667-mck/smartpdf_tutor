import streamlit as st
import random
import re
import io
import numpy as np
import fitz
from PIL import Image
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SmartPDF Tutor", page_icon="📚", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: white; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #7c3aed, #2563eb); }
section[data-testid="stSidebar"] * { color: white !important; }
h1, h2, h3 { color: white !important; }
div[data-testid="stMetric"] { background: linear-gradient(135deg, #7c3aed, #ec4899); padding: 20px; border-radius: 16px; box-shadow: 0 8px 20px rgba(0,0,0,0.3); }
div[data-testid="stMetric"] * { color: white !important; }
.stButton > button { background: linear-gradient(90deg, #7c3aed, #ec4899); color: white; border: none; border-radius: 12px; padding: 10px 24px; font-weight: bold; width: 100%; }
.hero { background: linear-gradient(90deg, #7c3aed, #2563eb, #ec4899); padding: 28px; border-radius: 20px; text-align: center; margin-bottom: 24px; }
.hero h1 { margin: 0; font-size: 42px; }
.hero p { margin: 6px 0 0 0; font-size: 17px; }
.card { background: rgba(255,255,255,0.08); padding: 20px; border-radius: 16px; border: 1px solid rgba(255,255,255,0.15); margin-bottom: 14px; }
</style>
""", unsafe_allow_html=True)

defaults = {"chunks": [], "file_names": [], "chat": [], "quiz": [], "quiz_submitted": False,
            "questions_asked": 0, "quizzes_taken": 0, "total_score": 0,
            "total_questions": 0, "score_history": []}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()

def make_chunks(text, source, page, size=120, overlap=20):
    words = clean(text).split()
    out, step = [], max(size - overlap, 1)
    for i in range(0, len(words), step):
        part = " ".join(words[i:i + size])
        if len(part.split()) > 20:
            out.append({"text": part, "page": page, "source": source})
        if i + size >= len(words):
            break
    return out

@st.cache_resource
def load_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()

def ocr_page(pdf_bytes, page_index):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_index]
    pix = page.get_pixmap(dpi=150)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    result, _ = load_ocr()(np.array(img))
    if not result:
        return ""
    return " ".join([r[1] for r in result])

def retrieve(query, top_k=3):
    chunks = st.session_state.chunks
    if not chunks:
        return []
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(texts + [query])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [(chunks[i], float(scores[i])) for i in ranked[:top_k] if scores[i] > 0]

def get_sentences():
    sentences = []
    for c in st.session_state.chunks:
        for s in c["text"].split("."):
            s = clean(s)
            if len(s.split()) > 8:
                sentences.append(s)
    return sentences

def generate_quiz(n=5):
    sentences = get_sentences()
    all_words = []
    for s in sentences:
        all_words += [w.strip(",;:()") for w in s.split() if len(w.strip(",;:()")) > 6]
    all_words = list(dict.fromkeys(all_words))
    if len(sentences) < n or len(all_words) < 10:
        return []
    quiz = []
    for s in random.sample(sentences, n):
        long_words = [w.strip(",;:()") for w in s.split() if len(w.strip(",;:()")) > 6]
        if not long_words:
            continue
        answer = random.choice(long_words)
        wrong = random.sample([w for w in all_words if w.lower() != answer.lower()], 3)
        options = wrong + [answer]
        random.shuffle(options)
        quiz.append({"question": s.replace(answer, "______", 1), "options": options, "answer": answer})
    return quiz

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

st.sidebar.title("📚 SmartPDF Tutor")
st.sidebar.write("Your AI Study Assistant")
st.sidebar.markdown("---")
uploaded_files = st.sidebar.file_uploader("📤 Upload PDF Documents", type="pdf", accept_multiple_files=True)

if uploaded_files:
    names = [f.name for f in uploaded_files]
    if names != st.session_state.file_names:
        all_chunks = []
        for f in uploaded_files:
            pdf_bytes = f.getvalue()
            reader = PdfReader(io.BytesIO(pdf_bytes))
            progress = st.sidebar.progress(0, text=f"Reading {f.name}...")
            for pno, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                if len(clean(text).split()) < 20:
                    progress.progress(pno / len(reader.pages), text=f"✍️ Handwritten page {pno} OCR chestunna...")
                    text = ocr_page(pdf_bytes, pno - 1)
                all_chunks += make_chunks(text, f.name, pno)
                progress.progress(pno / len(reader.pages))
            progress.empty()
        st.session_state.chunks = all_chunks
        st.session_state.file_names = names
        st.session_state.chat = []
        st.session_state.quiz = []
        if all_chunks:
            st.sidebar.success(f"✅ {len(names)} PDF(s) processed. {len(all_chunks)} sections found.")
        else:
            st.sidebar.error("❌ Text dorakaledu. PDF clear ga undha chudu.")

if st.session_state.file_names:
    st.sidebar.markdown("### 📁 Uploaded Files")
    for n in st.session_state.file_names:
        st.sidebar.write(f"📄 {n}")

st.sidebar.markdown("---")
page = st.sidebar.radio("🧭 Menu", ["🎓 Student Dashboard", "🤖 AI Chatbot", "📝 Quiz & Tests", "📄 Summary & Important Questions"])
has_doc = len(st.session_state.chunks) > 0

if page == "🎓 Student Dashboard":
    hero("🎓 Student Dashboard", "Upload a PDF, ask questions, take quizzes and track your progress")
    if not has_doc:
        st.info("👈 Please upload a PDF from the left sidebar to get started.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 PDFs Uploaded", len(st.session_state.file_names))
    c2.metric("🧠 Knowledge Sections", len(st.session_state.chunks))
    c3.metric("💬 Questions Asked", st.session_state.questions_asked)
    avg = round(st.session_state.total_score / st.session_state.total_questions * 100) if st.session_state.total_questions else 0
    c4.metric("🏆 Average Quiz Score", f"{avg}%")
    st.markdown("### 📈 Your Progress")
    if st.session_state.score_history:
        st.bar_chart({"Score %": st.session_state.score_history})
    else:
        st.info("No quiz attempted yet. Go to Quiz & Tests to take your first test.")
    st.markdown("### ✨ Features")
    f1, f2, f3 = st.columns(3)
    f1.markdown('<div class="card"><h3>🤖 AI Chatbot</h3><p>Ask anything from your PDF with source page number.</p></div>', unsafe_allow_html=True)
    f2.markdown('<div class="card"><h3>📝 Smart Quiz</h3><p>Auto-generated tests from your document.</p></div>', unsafe_allow_html=True)
    f3.markdown('<div class="card"><h3>📄 Summary</h3><p>Quick summary and important exam questions.</p></div>', unsafe_allow_html=True)

elif page == "🤖 AI Chatbot":
    hero("🤖 AI Chatbot", "Ask any question about your PDF")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        question = st.chat_input("💬 Ask a question from your PDF...")
        if question:
            st.session_state.chat.append({"role": "user", "content": question})
            results = retrieve(question, top_k=3)
            if results:
                best, score = results[0]
                answer = best["text"] + f"\n\n📌 Source: {best['source']}, Page {best['page']}"
            else:
                answer = "Sorry, I could not find relevant information in the uploaded PDF. Please try asking in a different way."
            st.session_state.chat.append({"role": "assistant", "content": answer})
            st.session_state.questions_asked += 1
            st.rerun()

elif page == "📝 Quiz & Tests":
    hero("📝 Quiz & Tests", "Test yourself with auto-generated questions")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        n = st.selectbox("How many questions do you want?", [5, 10, 15])
        if st.button("🚀 Generate Test"):
            st.session_state.quiz = generate_quiz(n)
            st.session_state.quiz_submitted = False
            if not st.session_state.quiz:
                st.warning("There is not enough content in the PDF to generate a quiz.")
        if st.session_state.quiz:
            with st.form("quiz_form"):
                answers = []
                for i, q in enumerate(st.session_state.quiz):
                    st.markdown(f'<div class="card"><b>Q{i+1}.</b> {q["question"]}</div>', unsafe_allow_html=True)
                    answers.append(st.radio("Select answer", q["options"], key=f"q_{i}"))
                submitted = st.form_submit_button("✅ Submit Test")
            if submitted and not st.session_state.quiz_submitted:
                score = sum(1 for a, q in zip(answers, st.session_state.quiz) if a == q["answer"])
                total = len(st.session_state.quiz)
                st.session_state.quiz_submitted = True
                st.session_state.quizzes_taken += 1
                st.session_state.total_score += score
                st.session_state.total_questions += total
                st.session_state.score_history.append(round(score / total * 100))
                st.success(f"🎉 Your Score: {score}/{total}")
                for i, (a, q) in enumerate(zip(answers, st.session_state.quiz), 1):
                    st.write(f"✅ Q{i} correct" if a == q["answer"] else f"❌ Q{i} wrong. Correct answer: **{q['answer']}**")

else:
    hero("📄 Summary & Important Questions", "Revise faster before your exam")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📄 Generate Summary"):
                st.markdown("### Document Summary")
                for c in st.session_state.chunks[:5]:
                    short = ". ".join(c["text"].split(".")[:4]) + "."
                    st.markdown(f'<div class="card">{short}<br><small>📌 {c["source"]} - Page {c["page"]}</small></div>', unsafe_allow_html=True)
        with col2:
            if st.button("❓ Important Questions"):
                st.markdown("### Important Questions")
                keywords = ["define", "definition", "explain", "important", "advantage", "disadvantage", "difference", "types", "function", "process", "example", "called", "known as"]
                scored = []
                for s in get_sentences():
                    if 8 < len(s.split()) < 30:
                        score = sum(2 for k in keywords if k in s.lower()) + len(s.split()) / 20
                        scored.append((score, s))
                scored.sort(reverse=True)
                for i, (_, s) in enumerate(scored[:5], 1):
                    st.markdown(f'<div class="card"><b>Q{i}.</b> Explain: {s}</div>', unsafe_allow_html=True)
