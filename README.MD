# PDF Chat

A local command-line assistant that lets you chat with a PDF. It runs the Qwen 2.5 7B model through Ollama, so your documents and conversations stay on your own machine. Past chats are saved in a SQLite database, so the assistant remembers earlier conversations between sessions.

## Features

- Load a PDF and ask questions about its contents
- Runs fully locally using Ollama and qwen2.5:7b, with no cloud API needed
- Persistent memory of previous chats, stored in SQLite (qwen_memory.db)
- Simple slash-command interface in the terminal

## Requirements

- Python 3.10 or newer
- Ollama installed and running
- The Qwen model, pulled with: `ollama pull qwen2.5:7b`
- The Python packages the script imports, such as a PDF reader library and the Ollama Python client

## Installation

1. Clone the repository: `git clone https://github.com/zamo099/pdf_chat.py.git`
2. Open the folder in a terminal.
3. Install the dependencies with pip.
4. Make sure Ollama is running and the qwen2.5:7b model is downloaded.

## Usage

1. Start the script with Python.
2. Use the slash load command to load a PDF by giving it the file path.
3. Type your questions and read the answers.
4. Your conversation is saved automatically, and the assistant will remember it next time you run the script.

## How it works

The script extracts the text from your PDF and passes the relevant content to the Qwen model through Ollama along with your question. Each exchange is written to a SQLite database, and earlier conversations are loaded back in so the assistant keeps context across sessions.

## Current limitations

- Only one PDF can be loaded at a time. Loading a second PDF replaces the first.
- Responses can be slow, since the model runs locally on your own hardware.

## Roadmap

- Support loading several PDFs at once, with each chunk tagged by its file name
- Package the project as a standalone desktop or web app
- Add clearer setup instructions and a requirements file

## Author

Built by zamo099 as a portfolio project.