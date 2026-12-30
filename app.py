import streamlit as st
import random
import re
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SmartPDF Tutor 2.0", page_icon="📚", layout="wide")

# ---------- Session State ----------
defaults = {
    "chunks": [],          # each: {"text":, "page":, "source":}
    "file_names": [],
    "chat": [],
    "quiz": [],
    "quiz_submitted": False,
    "questions_asked": 0,
    "quizzes_taken": 0,
    "total_score": 0,
    "total_questions": 0,
    "score_history": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------- Helpers ----------
def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()

def make_chunks(text, source, page, size=120, overlap=20):
    words = clean(text).split()
    out = []
    step = max(size - overlap, 1)
    for i in range(0, len(words), step):
        part = " ".join(words[i:i + size])
        if len(part.split()) > 20:
            out.append({"text": part, "page": page, "source": source})
        if i + size >= len(words):
            break
    return out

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
        quiz.append({
            "question": s.replace(answer, "______", 1),
            "options": options,
            "answer": answer,
        })
    return quiz

# ---------- Sidebar: Upload + Menu ----------
st.sidebar.title("📚 SmartPDF Tutor 2.0")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Documents", type="pdf", accept_multiple_files=True
)

if uploaded_files:
    names = [f.name for f in uploaded_files]
    if names != st.session_state.file_names:
        all_chunks = []
        for f in uploaded_files:
            reader = PdfReader(f)
            for pno, page in enumerate(reader.pages, 1):
                all_chunks += make_chunks(page.extract_text(), f.name, pno)
        st.session_state.chunks = all_chunks
        st.session_state.file_names = names
        st.session_state.chat = []
        st.session_state.quiz = []
        st.sidebar.success(f"{len(names)} PDF(s) processed. {len(all_chunks)} sections found.")

if st.session_state.file_names:
    st.sidebar.write("**Uploaded:**")
    for n in st.session_state.file_names:
        st.sidebar.write(f"- {n}")

page = st.sidebar.radio(
    "Menu",
    ["🎓 Student Dashboard", "🤖 AI Chatbot", "📝 Quiz & Tests", "📄 Summary & Important Questions"],
)

has_doc = len(st.session_state.chunks) > 0

# ---------- Dashboard ----------
if page == "🎓 Student Dashboard":
    st.title("🎓 Student Dashboard")
    if not has_doc:
        st.info("Please upload a PDF from the left sidebar to get started. The dashboard, chatbot, and quiz will then be available.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDFs Uploaded", len(st.session_state.file_names))
    c2.metric("Knowledge Sections", len(st.session_state.chunks))
    c3.metric("Questions Asked", st.session_state.questions_asked)
    avg = 0
    if st.session_state.total_questions:
        avg = round(st.session_state.total_score / st.session_state.total_questions * 100)
    c4.metric("Average Quiz Score", f"{avg}%")

    st.write("### Your Progress")
    if st.session_state.score_history:
        st.bar_chart({"Score %": st.session_state.score_history})
    else:
        st.info("No quiz attempted yet. Go to Quiz & Tests to take your first test.")

# ---------- Chatbot ----------
elif page == "🤖 AI Chatbot":
    st.title("🤖 AI Chatbot")
    st.write("Ask any question about your PDF. The answer will be provided along with the source page number.")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        question = st.chat_input("Ask a question from your PDF...")
        if question:
            st.session_state.chat.append({"role": "user", "content": question})
            results = retrieve(question, top_k=3)
            if results:
                best, score = results[0]
                answer = best["text"]
                answer += f"\n\n📌 Source: {best['source']}, Page {best['page']}"
            else:
                answer = "Sorry, I could not find relevant information in the uploaded PDF. Please try asking the question in a different way."
            st.session_state.chat.append({"role": "assistant", "content": answer})
            st.session_state.questions_asked += 1
            st.rerun()

# ---------- Quiz ----------
elif page == "📝 Quiz & Tests":
    st.title("📝 Quiz & Tests")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        n = st.selectbox("How many questions do you want?", [5, 10, 15])
        if st.button("Generate Test"):
            st.session_state.quiz = generate_quiz(n)
            st.session_state.quiz_submitted = False
            if not st.session_state.quiz:
                st.warning("There is not enough content in the PDF to generate a quiz.")

        if st.session_state.quiz:
            with st.form("quiz_form"):
                answers = []
                for i, q in enumerate(st.session_state.quiz):
                    st.write(f"**Q{i+1}.** {q['question']}")
                    answers.append(st.radio("Select answer", q["options"], key=f"q_{i}"))
                submitted = st.form_submit_button("Submit Test")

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
                    if a == q["answer"]:
                        st.write(f"✅ Q{i} correct")
                    else:
                        st.write(f"❌ Q{i} wrong. Correct answer: **{q['answer']}**")

# ---------- Summary ----------
else:
    st.title("📄 Summary & Important Questions")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        
        if st.button("Generate Summary"):
            st.write("### Document Summary")
            for c in st.session_state.chunks[:5]:
                short = ". ".join(c["text"].split(".")[:2]) + "."
                st.write(f"- {short}")
                st.caption(f"{c['source']} - Page {c['page']}")

        if st.button("Important Questions"):
            st.write("### Important Questions")
            keywords = ["define", "definition", "explain", "important", "advantage",
                        "disadvantage", "difference", "types", "function", "process",
                        "example", "called", "known as"]
            scored = []
            for s in get_sentences():
                if 8 < len(s.split()) < 30:
                    score = sum(2 for k in keywords if k in s.lower()) + len(s.split()) / 20
                    scored.append((score, s))
            scored.sort(reverse=True)
            for i, (_, s) in enumerate(scored[:5], 1):
                st.write(f"**Q{i}.** Explain: {s}")
