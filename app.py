import streamlit as st
import random
import re
import io
import hashlib
from collections import Counter
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import fitz
from PIL import Image
import numpy as np

st.set_page_config(page_title="Intelligent E-Learning Tutor ", page_icon="📚", layout="wide")

defaults = {
    "chunks": [], "file_names": [], "chat": [], "quiz": [], "viva": [],
    "quiz_submitted": False, "questions_asked": 0,
    "quizzes_taken": 0, "total_score": 0, "total_questions": 0,
    "score_history": [], "summary": [], "important": {}, "file_hash": "",
    "pdfs": {}, "current_pdf": None, "deleted_hashes": [],
    "warned_duplicates": [], "up_key": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

@st.cache_resource
def get_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()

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

def extract_pdf(file):
    data = file.read()
    chunks = []
    doc = fitz.open(stream=data, filetype="pdf")
    for pno, page in enumerate(doc, 1):
        text = clean(page.get_text())
        if len(text) < 50:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            result, _ = get_ocr()(np.array(img))
            if result:
                text = clean(" ".join([r[1] for r in result]))
        chunks += make_chunks(text, file.name, pno)
    return chunks

def get_sentences():
    seen, sentences = set(), []
    for c in st.session_state.chunks:
        for s in re.split(r"(?<=[.!?])\s+", c["text"]):
            s = clean(s)
            if len(s.split()) > 8 and s.lower() not in seen:
                seen.add(s.lower())
                sentences.append((s, c["page"], c["source"]))
    return sentences

def expand_query(query):
    q = query.lower()
    extra = []
    synonyms = {
        "define": "definition means called known as",
        "what is": "definition means called known as",
        "types": "types kinds classification categories",
        "advantages": "advantages benefits merits uses",
        "disadvantages": "disadvantages limitations drawbacks",
        "difference": "difference compare whereas while",
        "function": "function role purpose works",
        "process": "process steps procedure working",
        "example": "example for instance such as",
        "important": "important main key",
    }
    for word, syn in synonyms.items():
        if word in q:
            extra.append(syn)
    return query + " " + " ".join(extra)

def retrieve(query, top_k=3):
    chunks = st.session_state.chunks
    if not chunks:
        return []
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(texts + [expand_query(query)])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [(chunks[i], float(scores[i])) for i in ranked[:top_k] if scores[i] > 0.03]

def key_terms(text, n=5):
    words = [w.strip(".,;:()").lower() for w in text.split()]
    words = [w for w in words if len(w) > 6 and w.isalpha()]
    return [w.title() for w, _ in Counter(words).most_common(n)]

def stem(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    for suf in ["ing", "edly", "ed", "es", "s"]:
        if len(w) > 5 and w.endswith(suf):
            return w[:-len(suf)]
    return w

def make_answer(question):
    q = clean(question).lower().strip(" .!?")
    if q in ["hi", "hello", "hey", "hii"]:
        return "Hello! Ask me any question from your PDF, or type **summary** or **important questions**."
    if q in ["thanks", "thank you", "ok", "okay"]:
        return "You are welcome! Ask another question from your PDF."
    if "summary" in q or "summarize" in q:
        pts = make_summary(5)
        if pts:
            return "### Summary\n" + "\n".join([f"- {s}" for _, s, _, _ in pts])
    if "important question" in q or "first question" in q or "exam question" in q:
        imp = make_important()
        qs = imp["2 Marks"] + imp["5 Marks"]
        if qs:
            return "### Important Questions\n" + "\n".join([f"{i}. {x}" for i, x in enumerate(qs, 1)])
    if "viva" in q:
        imp = make_important()
        qs = imp["2 Marks"][:5]
        if qs:
            return "### Viva Questions\n" + "\n".join([f"{i}. {x}" for i, x in enumerate(qs, 1)])

    results = retrieve(question, 4)
    if not results:
        return "Sorry, I could not find relevant information in the uploaded PDF. Please try asking with the topic name from your PDF."

    stop = {"what", "is", "the", "a", "an", "explain", "define", "describe", "about", "in", "of", "and", "or", "to", "me", "give", "tell"}
    qwords = {stem(w) for w in question.split() if stem(w) not in stop and len(stem(w)) > 2}
    bad = ["copyright", "http", "www", "isbn", "doi", "references"]
    points = []
    for chunk, cscore in results:
        for s in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            s = clean(s)
            words = s.split()
            if not (7 < len(words) < 45):
                continue
            if any(b in s.lower() for b in bad) or sum(c.isdigit() for c in s) > 6:
                continue
            swords = {stem(w) for w in words}
            score = len(qwords & swords) * 2 + cscore
            if any(p in s.lower() for p in ["is called", "is known as", "refers to", "is defined as", "means"]):
                score += 2
            points.append((score, s, chunk["page"], chunk["source"]))

    points.sort(reverse=True)
    selected, chosen_words = [], []
    for score, s, page_no, source in points:
        swords = {stem(w) for w in s.split()}
        duplicate = False
        for old in chosen_words:
            if swords and len(swords & old) / len(swords | old) > 0.55:
                duplicate = True
                break
        if not duplicate:
            selected.append((s, page_no, source))
            chosen_words.append(swords)
        if len(selected) >= 4:
            break

    if not selected:
        return "Sorry, I could not find a clear answer in the uploaded PDF. Please try asking in a different way."

    if "type" in q:
        heading = "Types"
    elif "advantage" in q:
        heading = "Advantages"
    elif "disadvantage" in q:
        heading = "Disadvantages"
    elif "difference" in q:
        heading = "Difference"
    elif q.startswith("what is") or "define" in q:
        heading = "Definition"
    else:
        heading = "Answer"

    answer = f"### {heading}\n" + "\n".join([f"- {s}" for s, _, _ in selected])
    terms = key_terms(" ".join([s for s, _, _ in selected]))
    if terms:
        answer += "\n\n**Key Terms:** " + ", ".join(terms)
    answer += f"\n\n📌 **Source:** {selected[0][2]}, Page {selected[0][1]}"
    return answer

def make_summary(n=10):
    sentences = get_sentences()
    if not sentences:
        return []
    texts = [s[0] for s in sentences]
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(texts)
    scores = cosine_similarity(vectors, vectors).mean(axis=1)
    keywords = ["important", "define", "process", "function", "advantage", "types", "example", "called"]
    ranked = []
    for i, (s, page, source) in enumerate(sentences):
        bonus = sum(0.05 for k in keywords if k in s.lower())
        ranked.append((float(scores[i]) + bonus, s, page, source))
    ranked.sort(reverse=True)
    return ranked[:n]

def make_important():
    bad = ["copyright", "acm", "categories and subject", "general terms",
           "keywords", "permission", "references", "figure", "table",
           "http", "www", "isbn", "doi"]
    start_bad = {"then", "thus", "hence", "however", "therefore", "it",
                 "this", "that", "these", "those", "there", "in", "on",
                 "for", "as", "a", "an", "the", "we", "they", "he", "she"}
    topics = []

    def add_topic(t):
        t = clean(t).strip(" .,;:()[]")
        words = t.split()
        while words and words[0].lower() in start_bad:
            words = words[1:]
        t = " ".join(words[-4:])
        if t and 1 <= len(t.split()) <= 4 and t.lower() not in [x.lower() for x in topics]:
            if t.split()[0].lower() not in start_bad and any(c.isalpha() for c in t):
                topics.append(t)

    sentences = []
    for s, _, _ in get_sentences():
        s = clean(s)
        low = s.lower()
        if len(s.split()) < 6 or any(b in low for b in bad):
            continue
        if sum(c.isdigit() for c in s) > 4:
            continue
        sentences.append(s)
        for pat in [" is called ", " is known as ", " refers to ",
                    " is defined as ", " is a ", " is an ", " is the "]:
            if pat in low:
                add_topic(s[:low.index(pat)])
                break
        words = [w.strip(".,;:()[]") for w in s.split()]
        for i in range(1, len(words)):
            if words[i][:1].isupper() and words[i].isalpha() and len(words[i]) > 2:
                t = words[i]
                if i + 1 < len(words) and words[i + 1][:1].isupper() and words[i + 1].isalpha():
                    t += " " + words[i + 1]
                add_topic(t)

    if len(topics) < 15:
        for t in key_terms(" ".join(sentences), 20):
            add_topic(t)

    topics = topics[:15]
    two = [f"What is {t}?" for t in topics[:5]]
    five = [f"Explain {t} with an example." for t in topics[5:10]]
    ten = [f"Explain {t} in detail." for t in topics[10:15]]
    if len(five) < 5:
        five += [f"Explain {t} with an example." for t in topics[:5 - len(five)]]
    if len(ten) < 5:
        ten += [f"Explain {t} in detail." for t in topics[:5 - len(ten)]]
    return {"2 Marks": two[:5], "5 Marks": five[:5], "10 Marks": ten[:5]}

def make_viva(n=10):
    imp = make_important()
    questions = imp["2 Marks"] + imp["5 Marks"] + imp["10 Marks"]
    sentences = [s for s, _, _ in get_sentences()]
    for term in key_terms(" ".join(sentences), 60):
        q = f"What is {term}?"
        if q.lower() not in [x.lower() for x in questions]:
            questions.append(q)
    for term in key_terms(" ".join(sentences), 60):
        q = f"Explain {term} with an example."
        if q.lower() not in [x.lower() for x in questions]:
            questions.append(q)
    return questions[:n]

def generate_quiz(n=5):
    sentences = [s for s, _, _ in get_sentences()]
    all_words = []
    for s in sentences:
        all_words += [w.strip(".,;:()") for w in s.split() if len(w.strip(".,;:()")) > 6]
    all_words = list(dict.fromkeys(all_words))
    if len(sentences) < 1 or len(all_words) < 10:
        return []
    n = min(n, len(sentences))
    quiz = []
    for s in random.sample(sentences, n):
        long_words = [w.strip(".,;:()") for w in s.split() if len(w.strip(".,;:()")) > 6]
        if not long_words:
            continue
        answer = random.choice(long_words)
        wrong = random.sample([w for w in all_words if w.lower() != answer.lower()], 3)
        options = wrong + [answer]
        random.shuffle(options)
        quiz.append({"question": s.replace(answer, "______", 1), "options": options, "answer": answer})
    return quiz

KEYS = ["chunks", "file_names", "chat", "quiz", "viva", "quiz_submitted",
        "questions_asked", "quizzes_taken", "total_score",
        "total_questions", "score_history", "summary", "important", "file_hash"]

def new_pdf_data(name, chunks, file_hash=""):
    return {"chunks": chunks, "file_names": [name], "chat": [], "quiz": [], "viva": [],
            "quiz_submitted": False, "questions_asked": 0, "quizzes_taken": 0,
            "total_score": 0, "total_questions": 0, "score_history": [],
            "summary": [], "important": {}, "file_hash": file_hash}

def save_current():
    n = st.session_state.current_pdf
    if n in st.session_state.pdfs:
        st.session_state.pdfs[n] = {k: st.session_state[k] for k in KEYS}

def load_pdf(name):
    save_current()
    st.session_state.current_pdf = name
    for k in KEYS:
        st.session_state[k] = st.session_state.pdfs[name].get(k, new_pdf_data(name, [])[k])

def clear_current():
    st.session_state.current_pdf = None
    for k, v in new_pdf_data("", []).items():
        st.session_state[k] = v
    st.session_state.file_names = []

st.sidebar.title("🎓 Intelligent E-Learning Tutor")
st.sidebar.caption("with Knowledge Retrieval")
st.sidebar.caption("📚 SmartPDF Tutor")
uploaded_files = st.sidebar.file_uploader("Upload PDF Documents", type="pdf", accept_multiple_files=True, key=f"up{st.session_state.up_key}")

if uploaded_files:
    file_info = [(f, hashlib.md5(f.getvalue()).hexdigest()) for f in uploaded_files]
    uploaded_hashes = {h for _, h in file_info}
    st.session_state.deleted_hashes = [h for h in st.session_state.deleted_hashes if h in uploaded_hashes]
    for f, h in file_info:
        if h in st.session_state.deleted_hashes:
            continue
        existing = [name for name, data in st.session_state.pdfs.items() if data.get("file_hash") == h]
        if existing:
            warn_key = f"{f.name}|{h}"
            if f.name != existing[0] and warn_key not in st.session_state.warned_duplicates:
                st.session_state.warned_duplicates.append(warn_key)
                st.sidebar.warning(f"{f.name} already uploaded as {existing[0]}. Duplicate skipped.")
            continue
        name = f.name
        if name in st.session_state.pdfs:
            stem_name = name[:-4] if name.lower().endswith(".pdf") else name
            count = 2
            while f"{stem_name} ({count}).pdf" in st.session_state.pdfs:
                count += 1
            name = f"{stem_name} ({count}).pdf"
        f.seek(0)
        c = extract_pdf(f)
        st.session_state.pdfs[name] = new_pdf_data(name, c, h)
        st.sidebar.success(f"{name}: {len(c)} sections found.")
    for n in list(st.session_state.pdfs):
        if st.session_state.pdfs[n].get("file_hash") not in uploaded_hashes:
            del st.session_state.pdfs[n]
    if st.session_state.pdfs and st.session_state.current_pdf not in st.session_state.pdfs:
        load_pdf(list(st.session_state.pdfs)[0])
    if not st.session_state.pdfs:
        clear_current()

if st.session_state.pdfs:
    sel = st.sidebar.radio("📕 Select PDF", list(st.session_state.pdfs),
                           index=list(st.session_state.pdfs).index(st.session_state.current_pdf))
    if sel != st.session_state.current_pdf:
        load_pdf(sel)
        st.rerun()
    if st.sidebar.button("🗑️ Delete This PDF"):
        st.session_state.deleted_hashes.append(st.session_state.file_hash)
        del st.session_state.pdfs[st.session_state.current_pdf]
        st.session_state.current_pdf = None
        if st.session_state.pdfs:
            load_pdf(list(st.session_state.pdfs)[0])
        else:
            st.session_state.deleted_hashes = []
            st.session_state.warned_duplicates = []
            st.session_state.up_key += 1
            clear_current()
        st.rerun()
    if st.sidebar.button("🗑️ Delete All Files"):
        st.session_state.pdfs = {}
        st.session_state.deleted_hashes = []
        st.session_state.warned_duplicates = []
        st.session_state.up_key += 1
        clear_current()
        st.rerun()

page = st.sidebar.radio("Menu", ["🎓 Student Dashboard", "🤖 AI Chatbot", "📝 Quiz & Tests", "📄 Summary & Important Questions", "🎤 Viva Questions"])
has_doc = len(st.session_state.chunks) > 0
if st.session_state.current_pdf:
    st.caption(f"📕 Current PDF: {st.session_state.current_pdf}")

if page == "🎓 Student Dashboard":
    st.title("🎓 Student Dashboard")
    if not has_doc:
        st.info("Please upload a PDF from the left sidebar to get started.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDFs Uploaded", len(st.session_state.pdfs))
    c2.metric("Knowledge Sections", len(st.session_state.chunks))
    c3.metric("Questions Asked", st.session_state.questions_asked)
    avg = round(st.session_state.total_score / st.session_state.total_questions * 100) if st.session_state.total_questions else 0
    c4.metric("Average Quiz Score", f"{avg}%")
    st.write("### Your Progress")
    if st.session_state.score_history:
        st.bar_chart({"Score %": st.session_state.score_history})
    else:
        st.info("No quiz attempted yet. Go to Quiz & Tests to take your first test.")

elif page == "🤖 AI Chatbot":
    st.title("🤖 AI Chatbot")
    st.write("Ask any question about your PDF. You will get a point-wise answer with key terms and source page.")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        question = st.chat_input("Ask a question from your PDF...")
        if question:
            st.session_state.chat.append({"role": "user", "content": question})
            st.session_state.chat.append({"role": "assistant", "content": make_answer(question)})
            st.session_state.questions_asked += 1
            save_current()
            st.rerun()

elif page == "📝 Quiz & Tests":
    st.title("📝 Quiz & Tests")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        n = st.number_input("How many questions do you want?", min_value=1, max_value=100, value=5, step=1, key=f"quiz_n_{st.session_state.current_pdf}")
        if st.button("Generate Test"):
            st.session_state.quiz = generate_quiz(int(n))
            st.session_state.quiz_submitted = False
            save_current()
            if len(st.session_state.quiz) < n:
                st.warning(f"Only {len(st.session_state.quiz)} questions could be generated from this PDF.")
        if st.session_state.quiz:
            with st.form("quiz_form"):
                answers = []
                for i, q in enumerate(st.session_state.quiz):
                    st.write(f"**Q{i+1}..** {q['question']}")
                    answers.append(st.radio("Select answer", q["options"], key=f"{st.session_state.current_pdf}_q_{i}"))
                submitted = st.form_submit_button("Submit Test")
            if submitted and not st.session_state.quiz_submitted:
                score = sum(1 for a, q in zip(answers, st.session_state.quiz) if a == q["answer"])
                total = len(st.session_state.quiz)
                st.session_state.quiz_submitted = True
                st.session_state.quizzes_taken += 1
                st.session_state.total_score += score
                st.session_state.total_questions += total
                st.session_state.score_history.append(round(score / total * 100))
                save_current()
                st.success(f"🎉 Your Score: {score}/{total}")
                for i, (a, q) in enumerate(zip(answers, st.session_state.quiz), 1):
                    st.write(f"✅ Q{i} correct" if a == q["answer"] else f"❌ Q{i} wrong. Correct answer: **{q['answer']}**")

elif page == "📄 Summary & Important Questions":
    st.title("📄 Summary & Important Questions")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        if st.button("Generate Summary"):
            st.session_state.summary = make_summary()
            save_current()
        if st.session_state.summary:
            st.write("### Document Summary")
            for _, s, page_no, source in st.session_state.summary:
                st.write(f"- {s}")
                st.caption(f"{source} - Page {page_no}")
            terms = key_terms(" ".join([s for _, s, _, _ in st.session_state.summary]), 10)
            st.write("**Important Keywords:** " + ", ".join(terms))
        if st.button("Important Questions"):
            st.session_state.important = make_important()
            save_current()
        for marks, questions in st.session_state.important.items():
            st.write(f"### {marks} Questions")
            if questions:
                for i, q in enumerate(questions, 1):
                    st.write(f"**Q{i}.** {q}")
            else:
                st.info(f"No {marks} questions found in this PDF.")

else:
    st.title("🎤 Viva Questions")
    if not has_doc:
        st.warning("Please upload a PDF first.")
    else:
        viva_n = st.number_input("How many viva questions do you want?", min_value=1, max_value=100, value=10, step=1, key=f"viva_n_{st.session_state.current_pdf}")
        if st.button("Generate Viva Questions"):
            st.session_state.viva = make_viva(int(viva_n))
            save_current()
            if len(st.session_state.viva) < viva_n:
                st.warning(f"Only {len(st.session_state.viva)} viva questions could be generated from this PDF.")
        for i, q in enumerate(st.session_state.viva, 1):
            st.write(f"**Q{i}.** {q}")
            with st.expander("Show Answer"):
                st.markdown(make_answer(q)[:350])

save_current()
