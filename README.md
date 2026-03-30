# Local RAG — Work AI LM

A local Retrieval-Augmented Generation (RAG) pipeline that ingests documents (PDF, DOCX, PPTX, XLSX), builds a FAISS vector index, and queries them using a locally running LLM via LM Studio.

---

## Requirements

- Windows with **LM Studio** running (model loaded and server started)
- **WSL2** (Ubuntu) for running Python scripts
- **Anaconda** installed in WSL2

---

## 1. LM Studio Setup (Windows)

1. Open LM Studio and load a model (e.g. `qwen2.5-coder-7b-instruct`)
2. Go to **Local Server** tab and start the server
3. In server settings, set the bind address to **0.0.0.0** (so WSL2 can reach it)
4. Default port: `1234`

Verify from WSL2:
```bash
curl http://172.19.112.1:1234/api/v1/models
```

---

## 2. Conda Environment Setup (WSL2)

```bash
# Create environment
conda create -n localrag python=3.11 -y
conda activate localrag

# Install dependencies
pip install requests faiss-cpu sentence-transformers \
    pymupdf python-docx python-pptx openpyxl \
    tqdm pillow pytesseract
```

For OCR support also install Tesseract:
```bash
sudo apt install tesseract-ocr tesseract-ocr-ces -y
```

---

## 3. Ingest Documents

Place your documents (`.pdf`, `.docx`, `.pptx`, `.xlsx`) in a folder, then run:

```bash
conda activate localrag
cd ~/work-ai-lm

python app/ingest.py --input ~/work-ai-lm --out ~/work-ai-lm
```

With OCR enabled for images inside documents:
```bash
python app/ingest.py --input ~/work-ai-lm --out ~/work-ai-lm --ocr
```

**Output:**
```
~/work-ai-lm/
  extracted/
    chunks.jsonl       # all text chunks
    images/            # extracted images
  index/
    faiss.index        # vector index
    meta.json          # chunk metadata
```

---

## 4. Query Documents

```bash
conda activate localrag
cd ~/work-ai-lm

python app/query.py --index ~/work-ai-lm/index --ask "Your question here"
```

Example:
```bash
python app/query.py --index ~/work-ai-lm/index --ask "What are the STANAG requirements for medical evacuation?"
```

Options:
| Flag | Default | Description |
|------|---------|-------------|
| `--index` | `~/work-ai-lm/index` | Path to the FAISS index directory |
| `--ask` | *(required)* | Question to ask |
| `--topk` | `6` | Number of context chunks to retrieve |
| `--model` | `intfloat/multilingual-e5-base` | Embedding model |

---

## 5. LM Studio Base URL (WSL2)

When calling LM Studio from WSL2, use the Windows host IP instead of `localhost`:

```
http://172.19.112.1:1234
```

Check the current Windows host IP:
```bash
ip route | grep default | awk '{print $3}'
```

---

## Project Structure

```
work-ai-lm/
  app/
    ingest.py       # Document extraction + FAISS index builder
    query.py        # Semantic search + context retrieval
    llm_client.py   # LM Studio API client
  index/            # Generated after ingest
  extracted/        # Generated after ingest
  *.pdf             # Source documents
  README.md
```
