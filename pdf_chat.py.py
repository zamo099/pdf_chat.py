import os
import re
import uuid
import sqlite3
import ollama
from datetime import datetime
from pypdf import PdfReader

# ==========================================
# QWEN AI ASSISTANT SETTINGS
# ==========================================

MODEL = "qwen2.5:7b"
MAX_CHARS = 6000
RECENT_MESSAGES = 12
MAX_RETRIEVED_MEMORIES = 5
CONTEXT_SIZE = 8192

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "qwen_memory.db")

document_text = ""
document_name = ""

# ==========================================
# DATABASE
# ==========================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def initialise_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

    print("\nMemory database ready.")


def create_session():
    new_id = str(uuid.uuid4())

    with get_connection() as connection:
        connection.execute(
            "INSERT INTO sessions VALUES (?, ?)",
            (new_id, datetime.now().isoformat())
        )

    return new_id


def get_latest_session():
    with get_connection() as connection:
        result = connection.execute("""
            SELECT session_id
            FROM sessions
            ORDER BY created_at DESC
            LIMIT 1
        """).fetchone()

    if result:
        return result[0]

    return create_session()


def save_message(session_id, role, content):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO messages
            (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            session_id,
            role,
            content,
            datetime.now().isoformat()
        ))


def load_recent_messages(session_id):
    with get_connection() as connection:
        results = connection.execute("""
            SELECT role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (session_id, RECENT_MESSAGES)).fetchall()

    results.reverse()

    return [
        {"role": role, "content": content}
        for role, content in results
    ]


# ==========================================
# LONG-TERM MEMORY RETRIEVAL
# ==========================================

def search_memories(question, session_id):

    stop_words = {
        "what", "when", "where", "which",
        "with", "that", "this", "have",
        "from", "your", "about", "would",
        "could", "should", "there", "their",
        "them", "then", "does", "doing",
        "tell", "please", "remember"
    }

    words = re.findall(r"\b[a-zA-Z0-9]+\b", question.lower())

    keywords = list(dict.fromkeys(
        word for word in words
        if len(word) >= 4 and word not in stop_words
    ))[:6]

    if not keywords:
        return []

    conditions = " OR ".join(
        ["LOWER(content) LIKE ?" for _ in keywords]
    )

    parameters = [
        f"%{word}%" for word in keywords
    ]

    parameters.extend([
        session_id,
        MAX_RETRIEVED_MEMORIES
    ])

    with get_connection() as connection:
        results = connection.execute(f"""
            SELECT role, content, created_at
            FROM messages
            WHERE ({conditions})
            AND session_id != ?
            ORDER BY id DESC
            LIMIT ?
        """, parameters).fetchall()

    return results


def format_memories(memories):

    if not memories:
        return ""

    formatted = []

    for role, content, created_at in memories:
        formatted.append(
            f"[{created_at}] {role}: {content[:1200]}"
        )

    return "\n".join(formatted)


# ==========================================
# SYSTEM INSTRUCTIONS
# ==========================================

def build_system_prompt(memory_context=""):

    prompt = (
        "You are Qwen, a friendly, intelligent, "
        "general-purpose AI assistant. "
        "You can have natural conversations, answer "
        "questions, explain concepts, write code, "
        "brainstorm and help with tasks. "
        "You should use relevant conversation memories "
        "when they help answer the user's question. "
        "Do not invent memories or claim to remember "
        "information that is not available."
    )

    if document_text:
        prompt += (
            "\n\nDOCUMENT NAME:\n"
            + document_name
            + "\n\nDOCUMENT CONTENT:\n"
            + document_text
        )

    if memory_context:
        prompt += (
            "\n\nRELEVANT PREVIOUS CONVERSATIONS:\n"
            "The following are retrieved excerpts from "
            "older conversations. Use them only when "
            "relevant to the current question:\n\n"
            + memory_context
        )

    return prompt


# ==========================================
# DOCUMENT MANAGEMENT
# ==========================================

def load_document(path):

    global document_text, document_name

    path = path.strip().strip('"')

    if not os.path.isfile(path):
        print("\nError: File not found.")
        return

    extension = os.path.splitext(path)[1].lower()

    try:

        if extension == ".pdf":

            reader = PdfReader(path)
            extracted_text = ""

            print("\nReading PDF...")

            for page in reader.pages:
                extracted_text += (
                    page.extract_text() or ""
                ) + "\n"

        elif extension in [".txt", ".md", ".csv"]:

            with open(
                path,
                "r",
                encoding="utf-8-sig"
            ) as file:

                extracted_text = file.read()

        else:
            print("\nUnsupported document format.")
            print("Supported: PDF, TXT, MD, CSV")
            return

        if not extracted_text.strip():
            print("\nNo readable text found.")
            return

        document_text = extracted_text[:MAX_CHARS]
        document_name = os.path.basename(path)

        print("\nDocument loaded successfully!")
        print("Document:", document_name)

        if len(extracted_text) > MAX_CHARS:
            print(
                "\nOnly the first 6,000 characters "
                "are currently being used."
            )

    except Exception as error:
        print("\nDocument loading error:", error)


# ==========================================
# CONVERSATION MANAGEMENT
# ==========================================

def clear_conversation():

    global messages, session_id

    session_id = create_session()

    messages = [
        {
            "role": "system",
            "content": build_system_prompt()
        }
    ]

    print("\nNew conversation started.")
    print("Your previous memories have been preserved.")


# ==========================================
# START QWEN
# ==========================================

initialise_database()

session_id = get_latest_session()

messages = [
    {
        "role": "system",
        "content": build_system_prompt()
    }
]

messages.extend(load_recent_messages(session_id))

print("\n===================================")
print("          QWEN AI ASSISTANT")
print("===================================")

print("\nHello! I'm ready to chat.")
print("Your previous conversation is available.")
print("\nAVAILABLE COMMANDS:")
print("/loadpdf   - Load a document")
print("/unloadpdf - Remove current document")
print("/clear     - Start a new conversation")
print("/exit      - Close assistant")

print("\n===================================")


# ==========================================
# MAIN CHAT LOOP
# ==========================================

while True:

    question = input("\nYou: ").strip()

    if not question:
        continue

    command = question.lower()

    # EXIT

    if command in ["/exit", "quit", "exit", "bye"]:

        print("\nGoodbye!")
        break

    # LOAD DOCUMENT

    elif command == "/loadpdf":

        path = input(
            "\nEnter the full document path: "
        )

        load_document(path)
        continue

    # UNLOAD DOCUMENT

    elif command == "/unloadpdf":

        document_text = ""
        document_name = ""

        print("\nDocument removed.")
        print("You can continue chatting normally.")
        continue

    # START NEW CONVERSATION

    elif command == "/clear":

        clear_conversation()
        continue

    # RETRIEVE OLD MEMORIES

    memories = search_memories(
        question,
        session_id
    )

    memory_context = format_memories(memories)

    messages[0]["content"] = build_system_prompt(
        memory_context
    )

    # ADD USER MESSAGE

    messages.append({
        "role": "user",
        "content": question
    })

    # KEEP THE LIVE CHAT FROM GROWING FOREVER

    if len(messages) > RECENT_MESSAGES + 1:
         messages = [messages[0]] + messages[-RECENT_MESSAGES:]

    try:

        response = ollama.chat(
            model=MODEL,
            messages=messages,
            options={"num_ctx": CONTEXT_SIZE}
        )

        answer = response["message"]["content"]

        print("\nQwen:", answer)

        # SAVE BOTH SIDES OF THE CONVERSATION

        save_message(
            session_id,
            "user",
            question
        )

        save_message(
            session_id,
            "assistant",
            answer
        )

        messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as error:

        messages.pop()

        print("\nAI connection error:", error)