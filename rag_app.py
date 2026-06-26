import pyttsx3
import threading
import keyboard 
import tkinter as tk
from tkinter import filedialog
stop_flag = False # NEW
stop_event = threading.Event()
current_engine = None
import time
speech_thread = None
is_speaking = False
keyboard_block = False


import asyncio
import speech_recognition as sr

from document_embedding import aget_vectordb_from_documents
from langchain_ollama import OllamaEmbeddings, OllamaLLM


def select_pdf():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    pdf_paths = filedialog.askopenfilenames(
        parent=root,
        title="Select MULTIPLE PDFs",
        filetypes=[("PDF files", "*.pdf")]
    )

    root.destroy()

    pdf_paths = list(pdf_paths)

    if len(pdf_paths) == 0:
        print("No PDF selected.")
        exit()

    print("PDFs selected:")
    for p in pdf_paths:
        print(" -", p)

    return pdf_paths
def clear_s_key():
    # flush the "s" key so it doesn't go into input()
    while keyboard.is_pressed("s"):
        time.sleep(0.05)
    keyboard.release("s")

def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)

    print("Audio started (press 's' to stop)")

    stop_flag = False

    def check_stop():
        nonlocal stop_flag
        while not stop_flag:
            if keyboard.is_pressed("s"):
                stop_flag = True
                engine.stop()
                break
            time.sleep(0.03)

    t = threading.Thread(target=check_stop, daemon=True)
    t.start()

    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print("TTS error:", e)

    stop_flag = True
    t.join()

    try:
        engine.stop()
    except:
        pass

    print("Audio finished")

def listen_for_stop(engine, stop_event):
    while not stop_event.is_set():
        if keyboard.is_pressed("s"):
            engine.stop()
            stop_event.set()
            break
        time.sleep(0.05)
def listen_question():
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        

        recognizer.adjust_for_ambient_noise(source, duration=0.5)

        recognizer.energy_threshold = 200
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 1

        print("Listening... speak nows")

        try:
            audio = recognizer.listen(source, timeout=None, phrase_time_limit=12)

        except sr.WaitTimeoutError:
            msg = "Sorry, I could not hear you. Please try again."
            print(msg)
            speak_text(msg)
            time.sleep(0.5)
            return ""

    try:
        question = recognizer.recognize_google(audio, language="en-IN")
        print("You said:", question)
        return question.lower().strip()

    except sr.UnknownValueError:
        msg = "Sorry, I could not understand you."
        print(msg)
        speak_text(msg)
        time.sleep(0.5)
        return ""

    except sr.RequestError:
        msg = "Internet connection error."
        print(msg)
        speak_text(msg)
        time.sleep(0.5)
        return ""

def rewrite_query(q, llm):
    prompt = f"""
You are a search query optimizer for a PDF vector database.

Convert the user question into a strong semantic search query.

Rules:
- Do NOT add fake words like "resume", "project"
- Do NOT assume document type
- Preserve meaning
- Keep it short and semantic

Question: {q}

Search query:
"""
    return llm.invoke(prompt).strip()
def ask_rag(q, vectordb, llm):

    search_query = rewrite_query(q, llm)

    docs_with_score = vectordb.similarity_search_with_score(search_query, k=30)
    docs_with_score = [x for x in docs_with_score if x[1] < 1.0]
    docs_with_score = sorted(docs_with_score, key=lambda x: x[1])

    docs_by_source = {}

    for doc, score in docs_with_score:
        src = doc.metadata.get("source", "unknown")

        if src not in docs_by_source:
            docs_by_source[src] = []

        if len(docs_by_source[src]) < 5:
            docs_by_source[src].append(doc)

    docs = []

    for src, src_docs in docs_by_source.items():
        docs.extend(src_docs[:4])   # equal per PDF (IMPORTANT)
    if len(docs) == 0:
            return "Not found in PDFs."
    docs = docs[:12]

    

    

    context = ""

    for src, src_docs in docs_by_source.items():
        context += f"\n\n### SOURCE: {src}\n"
        for d in src_docs[:4]:
            context += d.page_content + "\n"

    prompt = f"""
You are a strict multi-document PDF assistant.

You will be given multiple PDFs.

Rules:
- Use ALL PDFs equally
- Do NOT focus on one document only
- If asked "all PDFs", summarize each PDF separately first
- Then combine final key points
- Keep 4–6 bullet points max

Context:
{context}

Question:
{q}

Answer:
"""

    answer = llm.invoke(prompt)

    return answer.strip()
async def main():
    

    print("Please choose a PDF...")

    PDF_FILES = select_pdf()

   

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
)

    vectordb = aget_vectordb_from_documents(PDF_FILES, embeddings)
    
   
    print("Now you can ask questions using text or audio.\n")

    llm = OllamaLLM(
        model="llama3.2:3b",
        temperature=0.2
    )

    while True:
        print("\nChoose option:")
        print("\n1. Type question")
        print("2. Speak question")
        print("3. Exit")

        keyboard.block_key("s")
        keyboard.unblock_key("s")

        choice = input("Enter choice: ").strip().lower()

        if choice == "s":
            continue

        while keyboard.is_pressed("s"):
            time.sleep(0.05)
        if choice == "1":
            q = input("Ask question: ")

        elif choice == "2":
            q = listen_question()

        elif choice == "3":
            print("Stopped.")
            break

        else:
            print("Invalid choice.")
            continue

        if q.strip() == "":
            continue

        answer = ask_rag(q, vectordb, llm)

        
        print(answer)

        



       
        if answer and answer.strip():

    # Remove problematic symbols
            answer = answer.replace("→", " ")
            answer = answer.replace("·", " ")
            answer = answer.replace("—", " ")
            answer = answer.replace("&", "and")
            speak_text(answer)
           
   
            keyboard.release("s")
            

        else:
            print("No audio generated")

        print("-" * 50)
        

asyncio.run(main())