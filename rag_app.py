import asyncio
import speech_recognition as sr
import pyttsx3

from document_embedding import aget_vectordb_from_documents
from langchain_ollama import OllamaEmbeddings, OllamaLLM

PDF_FILES = [
    r"C:\Users\ASUS\Downloads\Omini.pdf"
]


def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.say(text)
    engine.runAndWait()


def listen_question():
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        print("Speak your question now...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        question = recognizer.recognize_google(audio)
        print("You said:", question)
        return question

    except sr.UnknownValueError:
        print("Sorry, I could not understand your voice.")
        return ""

    except sr.RequestError:
        print("Speech recognition needs internet.")
        return ""


def ask_rag(q, vectordb, llm):
    docs = vectordb.max_marginal_relevance_search(
        q,
        k=5,
        fetch_k=10
    )

    context = "\n\n".join(
        [d.page_content for d in docs]
    )

    prompt = f"""
You are a strict PDF question-answering assistant.

RULES:
- Use ONLY the context below.
- Do NOT use outside knowledge.
- Do NOT guess.
- Do NOT make up answers.

If answer is not present in context, reply ONLY exactly this:
I could not find this information in the PDF.

If user asks for summary, summarize only from context.

Context:
{context}

Question:
{q}

Answer:
"""

    answer = llm.invoke(prompt)
    return answer


async def main():
    print("Creating vector database...")

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    vectordb = await aget_vectordb_from_documents(
        PDF_FILES,
        embeddings
    )

    print("Vector database ready!")
    print("Now you can ask questions using text or audio.\n")

    llm = OllamaLLM(
        model="llama3.2:1b",
        temperature=0
    )

    while True:
        print("\nChoose option:")
        print("1. Type question")
        print("2. Speak question")
        print("3. Exit")

        choice = input("Enter choice: ")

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

        print("\nText Answer:")
        print(answer)

        print("\nAudio Answer:")
        speak_text(answer)

        print("-" * 50)


asyncio.run(main())