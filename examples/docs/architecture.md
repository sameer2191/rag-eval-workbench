# Reference Architecture

The support assistant runs a retrieval augmented generation pipeline for internal operations questions. Source documents are loaded from local markdown files and split into overlapping word-window chunks so each answer can be traced back to a specific chunk.

The workbench indexes every chunk with a hashed TF-IDF vector. Query text uses the same hashing function, and the retriever ranks chunks by cosine similarity. This gives a deterministic local retrieval baseline without a remote embedding API or vector database.

The answer synthesizer is extractive. It chooses sentences from the highest-ranked chunks that share terms with the question, then appends citations that include the source title and chunk identifier. If evidence is missing, the synthesizer returns an insufficient-evidence answer instead of inventing a response.

The benchmark runner connects loading, chunking, retrieval, synthesis, evaluation, trace writing, and dashboard generation in one offline workflow. The same interfaces can later be wrapped by FastAPI, Streamlit, LangChain, or MLflow without changing the standard-library demo path.
