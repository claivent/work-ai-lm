import os
import re
import json
import hashlib
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

from tqdm import tqdm
from PIL import Image
import pytesseract

import fitz  # PyMuPDF
import docx
from docx.document import Document as DocxDocument
from pptx import Presentation
import openpyxl

import faiss
from sentence_transformers import SentenceTransformer


# ----------------------------
# Data structures
# ----------------------------
@dataclass
class Chunk:
    id: str
    text: str
    source_file: str
    source_type: str  # docx/xlsx/pptx/pdf/image-ocr
    location: str     # page=, slide=, sheet=, etc.
    extra: Dict[str, Any]


def sha1_id(*parts: str) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def clean_text(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    """
    Simple character-based chunker (offline, robust).
    """
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        j = min(i + max_chars, n)
        # try to cut on paragraph boundary
        cut = text.rfind("\n\n", i, j)
        if cut != -1 and cut > i + 300:
            j = cut
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        i = max(j - overlap, j)
    return chunks


# ----------------------------
# OCR
# ----------------------------
def ocr_image(image_path: str, lang: str = "ces+eng") -> str:
    try:
        img = Image.open(image_path)
        txt = pytesseract.image_to_string(img, lang=lang)
        return clean_text(txt)
    except Exception as e:
        return ""


# ----------------------------
# Extractors
# ----------------------------
def extract_pdf(path: str, images_out_dir: str, do_ocr_images: bool = True) -> List[Chunk]:
    chunks: List[Chunk] = []
    doc = fitz.open(path)
    basename = os.path.basename(path)

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_num = page_index + 1

        # text
        txt = clean_text(page.get_text("text"))
        for k, ctext in enumerate(chunk_text(txt)):
            cid = sha1_id(path, f"page:{page_num}", f"text:{k}", ctext[:80])
            chunks.append(Chunk(
                id=cid,
                text=ctext,
                source_file=basename,
                source_type="pdf",
                location=f"page={page_num}",
                extra={"kind": "page_text"}
            ))

        # images
        image_list = page.get_images(full=True)
        for img_i, img in enumerate(image_list):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            # convert CMYK to RGB if needed
            if pix.n - pix.alpha >= 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)

            out_name = f"{basename}.p{page_num}.img{img_i}.png"
            out_path = os.path.join(images_out_dir, out_name)
            pix.save(out_path)

            if do_ocr_images:
                ocr_txt = ocr_image(out_path)
                if ocr_txt:
                    for k, ctext in enumerate(chunk_text(ocr_txt, max_chars=900, overlap=120)):
                        cid = sha1_id(path, f"page:{page_num}", f"img:{img_i}", f"ocr:{k}", ctext[:80])
                        chunks.append(Chunk(
                            id=cid,
                            text=ctext,
                            source_file=basename,
                            source_type="pdf",
                            location=f"page={page_num}, image={img_i}",
                            extra={"kind": "image_ocr", "image_file": out_name}
                        ))

    doc.close()
    return chunks


def extract_docx(path: str, images_out_dir: str, do_ocr_images: bool = True) -> List[Chunk]:
    chunks: List[Chunk] = []
    basename = os.path.basename(path)

    d: DocxDocument = docx.Document(path)

    # paragraphs
    full_text = []
    for p in d.paragraphs:
        t = p.text.strip()
        if t:
            full_text.append(t)
    txt = clean_text("\n\n".join(full_text))
    for k, ctext in enumerate(chunk_text(txt)):
        cid = sha1_id(path, "docx:body", f"text:{k}", ctext[:80])
        chunks.append(Chunk(
            id=cid,
            text=ctext,
            source_file=basename,
            source_type="docx",
            location="body",
            extra={"kind": "paragraphs"}
        ))

    # tables (as TSV-ish text)
    for ti, table in enumerate(d.tables):
        rows = []
        for row in table.rows:
            cells = [clean_text(c.text) for c in row.cells]
            rows.append("\t".join(cells))
        ttxt = clean_text("\n".join(rows))
        if ttxt:
            for k, ctext in enumerate(chunk_text(ttxt, max_chars=1200, overlap=100)):
                cid = sha1_id(path, f"docx:table:{ti}", f"text:{k}", ctext[:80])
                chunks.append(Chunk(
                    id=cid,
                    text=ctext,
                    source_file=basename,
                    source_type="docx",
                    location=f"table={ti}",
                    extra={"kind": "table"}
                ))

    # embedded images (via rels)
    # python-docx doesn't expose images directly; we access package parts
    rels = d.part._rels
    img_count = 0
    for rel in rels.values():
        if "image" in rel.reltype:
            img_part = rel.target_part
            img_bytes = img_part.blob
            ext = os.path.splitext(img_part.partname)[1] or ".png"
            out_name = f"{basename}.img{img_count}{ext}"
            out_path = os.path.join(images_out_dir, out_name)
            with open(out_path, "wb") as f:
                f.write(img_bytes)

            if do_ocr_images:
                ocr_txt = ocr_image(out_path)
                if ocr_txt:
                    for k, ctext in enumerate(chunk_text(ocr_txt, max_chars=900, overlap=120)):
                        cid = sha1_id(path, f"docx:image:{img_count}", f"ocr:{k}", ctext[:80])
                        chunks.append(Chunk(
                            id=cid,
                            text=ctext,
                            source_file=basename,
                            source_type="docx",
                            location=f"image={img_count}",
                            extra={"kind": "image_ocr", "image_file": out_name}
                        ))

            img_count += 1

    return chunks


def extract_pptx(path: str, images_out_dir: str, do_ocr_images: bool = True) -> List[Chunk]:
    chunks: List[Chunk] = []
    basename = os.path.basename(path)

    pres = Presentation(path)

    for si, slide in enumerate(pres.slides):
        slide_no = si + 1

        # slide text
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                t = clean_text(shape.text)
                if t:
                    texts.append(t)
        stext = clean_text("\n\n".join(texts))
        for k, ctext in enumerate(chunk_text(stext, max_chars=900, overlap=120)):
            cid = sha1_id(path, f"slide:{slide_no}", f"text:{k}", ctext[:80])
            chunks.append(Chunk(
                id=cid,
                text=ctext,
                source_file=basename,
                source_type="pptx",
                location=f"slide={slide_no}",
                extra={"kind": "slide_text"}
            ))

        # images
        img_i = 0
        for shape in slide.shapes:
            if shape.shape_type == 13:  # PICTURE
                image = shape.image
                ext = image.ext or "png"
                out_name = f"{basename}.s{slide_no}.img{img_i}.{ext}"
                out_path = os.path.join(images_out_dir, out_name)
                with open(out_path, "wb") as f:
                    f.write(image.blob)

                if do_ocr_images:
                    ocr_txt = ocr_image(out_path)
                    if ocr_txt:
                        for k, ctext in enumerate(chunk_text(ocr_txt, max_chars=900, overlap=120)):
                            cid = sha1_id(path, f"slide:{slide_no}", f"img:{img_i}", f"ocr:{k}", ctext[:80])
                            chunks.append(Chunk(
                                id=cid,
                                text=ctext,
                                source_file=basename,
                                source_type="pptx",
                                location=f"slide={slide_no}, image={img_i}",
                                extra={"kind": "image_ocr", "image_file": out_name}
                            ))
                img_i += 1

    return chunks


def extract_xlsx(path: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    basename = os.path.basename(path)

    wb = openpyxl.load_workbook(path, data_only=True)
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]

        # read used range (simple)
        rows = []
        max_row = min(ws.max_row or 0, 5000)
        max_col = min(ws.max_column or 0, 80)

        for r in range(1, max_row + 1):
            row_vals = []
            empty_row = True
            for c in range(1, max_col + 1):
                v = ws.cell(row=r, column=c).value
                if v is None:
                    row_vals.append("")
                else:
                    empty_row = False
                    row_vals.append(str(v))
            if not empty_row:
                rows.append("\t".join(row_vals))

        text = clean_text("\n".join(rows))
        if text:
            for k, ctext in enumerate(chunk_text(text, max_chars=1400, overlap=150)):
                cid = sha1_id(path, f"sheet:{sheet_name}", f"text:{k}", ctext[:80])
                chunks.append(Chunk(
                    id=cid,
                    text=ctext,
                    source_file=basename,
                    source_type="xlsx",
                    location=f"sheet={sheet_name}",
                    extra={"kind": "sheet_values"}
                ))

    wb.close()
    return chunks


# ----------------------------
# Index building
# ----------------------------
def build_faiss_index(texts: List[str], model: SentenceTransformer) -> Tuple[faiss.IndexFlatIP, Any]:
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))
    return index, embeddings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Folder with documents")
    ap.add_argument("--out", default=os.path.expanduser("~/work-ai-lm"), help="Project output root")
    ap.add_argument("--ocr", action="store_true", help="Enable OCR on extracted images")
    ap.add_argument("--model", default="intfloat/multilingual-e5-base", help="Embedding model")
    args = ap.parse_args()

    input_dir = args.input
    out_root = args.out
    images_dir = os.path.join(out_root, "extracted", "images")
    chunks_path = os.path.join(out_root, "extracted", "chunks.jsonl")
    index_dir = os.path.join(out_root, "index")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    # load embedding model (downloads on first run; keep cached for offline use later)
    emb_model = SentenceTransformer(args.model)

    all_chunks: List[Chunk] = []

    # enumerate files
    exts = {".pdf", ".docx", ".pptx", ".xlsx"}
    files = []
    for root, _, fnames in os.walk(input_dir):
        for fn in fnames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in exts:
                files.append(os.path.join(root, fn))

    if not files:
        print("No supported files found (.pdf .docx .pptx .xlsx)")
        return

    for fpath in tqdm(files, desc="Extracting"):
        ext = os.path.splitext(fpath)[1].lower()
        try:
            if ext == ".pdf":
                all_chunks.extend(extract_pdf(fpath, images_dir, do_ocr_images=args.ocr))
            elif ext == ".docx":
                all_chunks.extend(extract_docx(fpath, images_dir, do_ocr_images=args.ocr))
            elif ext == ".pptx":
                all_chunks.extend(extract_pptx(fpath, images_dir, do_ocr_images=args.ocr))
            elif ext == ".xlsx":
                all_chunks.extend(extract_xlsx(fpath))
        except Exception as e:
            print(f"[WARN] Failed to process {fpath}: {e}")

    # write chunks.jsonl
    with open(chunks_path, "w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")

    # build FAISS
    texts = [c.text for c in all_chunks]
    meta = [asdict(c) for c in all_chunks]
    index, _ = build_faiss_index(texts, emb_model)

    faiss_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "meta.json")
    faiss.write_index(index, faiss_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone.")
    print(f"Chunks: {len(all_chunks)}")
    print(f"Chunks file: {chunks_path}")
    print(f"FAISS index: {faiss_path}")
    print(f"Meta: {meta_path}")


if __name__ == "__main__":
    main()