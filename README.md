# GenAI RAG Demo

A Retrieval-Augmented Generation (RAG) pipeline: it reads documents, finds the passages most relevant to a question and gives them to an LLM to answer from.

> **The source code is private.** This page shows what the project does and how well it works.
> Code walkthroughs and a demo are available on request:
> [email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20genai-rag-demo) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## What it does

- **Ingestion:** documents are split into chunks and embedded with open-source models.
- **Search:** a local FAISS vector index finds the most relevant chunks.
- **Answering:** the chunks are passed to the LLM as context. OpenAI, Azure OpenAI or a local model can be plugged in.
- **API:** a FastAPI endpoint for questions.

## Results

Runs fully locally, end to end, with automated tests.

## Tech stack

Python · sentence-transformers · FAISS · FastAPI

## Status

Complete demo project.

## Access to the code

The full source code is in a private repository. Access is given on request, read-only:
[email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20genai-rag-demo) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## License

Copyright (c) 2026 Rahul Gupta. All rights reserved. See [LICENSE](LICENSE).
