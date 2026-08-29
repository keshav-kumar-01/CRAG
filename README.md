# CRAG: Bare-Metal C RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) system engineered entirely from scratch in pure C. 

This project bypasses heavy Python frameworks by directly integrating `llama.cpp` for neural network inference and native `SQLite` for persistent vector storage. It is designed as a localized, highly optimized pipeline that reads raw text, extracts semantic embeddings, stores them permanently in a binary database, and synthesizes context-grounded answers using autoregressive generation—all within a microscopic memory footprint.

## Key Features

* **Native C Inference:** Direct integration with the `llama.cpp` C API using MSVC & CMake.
* **Embedded Vector Database:** Uses SQLite to store 768-dimensional float arrays as `BLOB`s, completely eliminating the need for external database servers and bypassing heavy document ingestion on subsequent runs.
* **Smart Document Chunking:** Custom memory-safe string parsing that splits large text files into 1,000-character blocks while strictly respecting word boundaries.
* **Dynamic Model Swapping:** Optimizes CPU RAM by loading the Encoder (`Nomic-Embed`) for retrieval, unloading it, and immediately loading the Decoder (`TinyLlama`) for generation.
* **Interactive Chat Interface:** A robust `while(1)` CLI loop featuring raw C cosine similarity math and OS-level standard error suppression for a pristine terminal experience.

## Prerequisites

* **C Compiler:** MSVC (Visual Studio Build Tools)
* **Build System:** CMake (v3.14+)
* **AI Models:** 
  * Download [Nomic-Embed-Text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) (`.gguf`)
  * Download [TinyLlama-1.1B-Chat](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) (`.gguf`)

## Quick Start

**1. Clone the Repository**
```bash
git clone [https://github.com/keshav-kumar-01/CRAG.git](https://github.com/keshav-kumar-01/CRAG.git)
cd CRAG
```
**2. Setup Directory Structure**
* Place your downloaded .gguf files into data/model/.
* Place the text file you want to analyze into data/docs/test.txt.
* (Note: The data/db/ folder will be generated automatically to store your SQLite database).

**3. Build the Project**
```bash
cmake -B build
cmake --build build --config Release
```
**4. Run the Pipeline**
* Execute the compiled binary directly, or use the provided batch script to launch the interactive chat interface:
```bash
.\run_rag.bat
```

## How it works
* Ingestion Phase: The system reads test.txt, chunks it, and passes each block through the Nomic encoder. The resulting embeddings are saved to rag.db.
Query Phase: User input is embedded into a query vector.

* Retrieval Phase: The system calculates the Cosine Similarity between the query vector and all SQLite database records to find the highest-scoring semantic match.

* Generation Phase: The top retrieved text chunk is formatted into ChatML alongside the user query and passed to TinyLlama to stream the final autoregressive response.

**Developed by Keshav Kumar**
