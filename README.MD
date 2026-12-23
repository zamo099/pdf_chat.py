Qwen – AI Notes and Document Assistant

Overview

Qwen is a locally running AI-powered assistant built using Python and Ollama. The application is designed to read, understand, organize, and process documents and unstructured notes.

The goal of the project was to create an assistant that can take messy, unorganized information and turn it into structured, useful output.

Features

- AI-powered document analysis: Reads and processes documents using a locally running Qwen language model.
- Messy notes processing: Understands unstructured notes, incomplete sentences, and disorganized information.
- Automatic summarization: Converts lengthy information into clear, concise summaries.
- Action item extraction: Identifies tasks and converts them into actionable items.
- Task organization: Organizes extracted action items into separate fields.
- Task ownership: Identifies and organizes assigned owners where available.
- Due dates: Extracts deadlines and due dates where available.
- Priority identification: Organizes tasks according to their priority.
- Notes management: Includes a dedicated Notes and Action Items interface.
- PDF support: Extracts text from PDF documents for AI processing.
- Local AI processing: Uses Ollama to run the Qwen model locally.

Problems Solved During Development

Several challenges were encountered and addressed during development:

1. Context limitations: Increased the model context size to support processing larger amounts of information.

2. Text truncation: Increased the maximum character limit and improved document handling to retain extracted document text instead of unnecessarily cutting it short.

3. Messy and unstructured notes: Improved the processing workflow so the assistant can interpret disorganized notes and identify meaningful information.

4. Action item extraction: Added functionality to identify tasks instead of producing summaries alone.

5. Structured output: Implemented JSON-based AI processing to organize extracted information into structured fields.

6. Notes management: Added a dedicated interface for viewing notes and extracted action items.

7. PDF processing: Worked on improving PDF text extraction and document handling.

8. Prompt management: Addressed duplicate system prompt issues to improve consistency in model interactions.

9. User interface: Added dedicated controls for accessing notes and action item functionality.

Technology Stack

- Python
- Ollama
- Qwen 2.5
- Tkinter
- PyPDF

Running the Application

1. Install Python.
2. Install Ollama.
3. Download the required Qwen model through Ollama.
4. Install the required Python dependencies.
5. Open the project in Visual Studio Code.
6. Run the application using Python.

Project Objective

This project demonstrates the practical application of local large language models (LLMs) in everyday productivity workflows.

It explores how AI can transform unstructured information into organized summaries, tasks, deadlines, and actionable information without relying on a cloud-based AI service.

Developer

Independent AI development project.

Project: Qwen – AI Notes and Document Assistant