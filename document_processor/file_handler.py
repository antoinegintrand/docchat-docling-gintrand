import os
import hashlib
import pickle
import re
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain.schema import Document
from config import constants
from config.settings import settings
from utils.logging import logger


class DocumentProcessor:
    def __init__(self):
        self.headers = [("#", "Header 1"), ("##", "Header 2")]
        self.cache_dir = Path(settings.CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- VALIDATION ----------------
    def validate_files(self, files: List) -> None:
        """Validate the total size of the uploaded files."""
        total_size = sum(os.path.getsize(f.name) for f in files)
        if total_size > constants.MAX_TOTAL_SIZE:
            raise ValueError(
                f"Total size exceeds {constants.MAX_TOTAL_SIZE//1024//1024}MB limit"
            )

    # ---------------- MAIN ENTRYPOINT ----------------
    def process(self, files: List) -> List[Document]:
        """Process files with caching for subsequent queries"""
        self.validate_files(files)
        all_chunks: List[Document] = []
        seen_hashes = set()

        for file in files:
            try:
                with open(file.name, "rb") as f:
                    file_hash = self._generate_hash(f.read())

                cache_path = self.cache_dir / f"{file_hash}.pkl"

                if self._is_cache_valid(cache_path):
                    logger.info(f"Loading from cache: {file.name}")
                    chunks = self._load_from_cache(cache_path)
                else:
                    logger.info(f"Processing and caching: {file.name}")
                    chunks = self._process_file(file)
                    self._save_to_cache(chunks, cache_path)

                for chunk in chunks:
                    chunk_hash = self._generate_hash(chunk.page_content.encode())
                    if chunk_hash not in seen_hashes:
                        all_chunks.append(chunk)
                        seen_hashes.add(chunk_hash)

            except Exception as e:
                logger.error(f"Failed to process {file.name}: {str(e)}")
                continue

        logger.info(f"Total unique chunks: {len(all_chunks)}")

        # ---------------- DEBUG PUE ----------------
        for i, chunk in enumerate(all_chunks):
            if "PUE" in chunk.page_content or "Power Usage Effectiveness" in chunk.page_content:
                print(f"\n[CHUNK {i}]")
                print(chunk.page_content[:4000])

        return all_chunks

    # ---------------- FILE CONVERSION ----------------
    def _process_file(self, file) -> List[Document]:
        """Process file with Docling, preprocess tables, and split text safely, preserving tables."""
        if not file.name.endswith((".pdf", ".docx", ".txt", ".md")):
            logger.warning(f"Skipping unsupported file type: {file.name}")
            return []

        converter = DocumentConverter()
        markdown = converter.convert(file.name).document.export_to_markdown()

        # Preprocess tables (flatten for retrieval)
        markdown = self._extract_tables(markdown)

        # Step 1: Split text into blocks, keeping tables whole
        blocks = self._split_preserving_tables(markdown)

        # Step 2: Set up fine-grained splitter for non-table text
        fine_splitter = RecursiveCharacterTextSplitter(
            chunk_size=4000,      # ≈ ~1000 tokens
            chunk_overlap=200,    # small overlap to keep context
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        all_chunks: List[Document] = []
        for block in blocks:
            # Detect table blocks (heuristic: multiple pipes)
            if block.count("|") > 2:
                if block.strip():
                    all_chunks.append(Document(page_content=block))
            else:
                sub_chunks = fine_splitter.split_text(block)
                for sub_text in sub_chunks:
                    if sub_text.strip():
                        all_chunks.append(Document(page_content=sub_text))

        logger.info(f"Total chunks after table-aware split: {len(all_chunks)}")
        for i, c in enumerate(all_chunks[:5]):
            logger.debug(f"[Chunk {i}] Length: {len(c.page_content)} chars")

        return all_chunks

    def _split_preserving_tables(self, markdown_text: str) -> list[str]:
        """
        Split markdown into blocks, keeping tables intact.
        Tables are detected by lines starting with '|' and returned as one block.
        """
        blocks = []
        current_table = []

        for line in markdown_text.splitlines():
            if line.strip().startswith("|"):
                current_table.append(line)
            else:
                if current_table:
                    blocks.append("\n".join(current_table))
                    current_table = []
                if line.strip():
                    blocks.append(line)

        if current_table:
            blocks.append("\n".join(current_table))

        return blocks

    # ---------------- TABLE EXTRACTOR ----------------
    def _extract_tables(self, text: str) -> str:
        """
        Extracts tables from markdown text and returns text with:
        1) JSON version of the table (for structured storage)
        2) Full row text for retrieval (each row prepended with headers for semantic context)
        """
        lines = text.splitlines()
        current_table = []
        inside_table = False

        def flush_table():
            nonlocal current_table
            if not current_table:
                return ""

            table_block = "\n".join(current_table).strip()
            if table_block.count('|') < 2:  # skip invalid tables
                current_table = []
                return ""

            try:
                # Parse rows, skip separator-only lines
                rows = [
                    r.strip('| ').split('|')
                    for r in table_block.split('\n')
                    if '|' in r and not re.match(r'^\|[-\s]+\|$', r)
                ]
                if len(rows) < 2:
                    current_table = []
                    return ""

                headers = [h.strip() for h in rows[0]]
                data_rows = rows[1:]
                text_rows = []

                for r in data_rows:
                    row_text = []
                    for i, cell in enumerate(r):
                        key = headers[i] if i < len(headers) else f"col_{i}"
                        val = cell.strip()
                        if val in ("", "-"):
                            val = None
                        row_text.append(f"{key}: {val}")
                    text_rows.append(" | ".join(headers) + " | " + " | ".join(row_text))

                current_table = []
                return "\n".join(text_rows)

            except Exception:
                current_table = []
                return ""

        new_lines = []
        for line in lines:
            if re.search(r'^\s*\|', line):
                inside_table = True
                current_table.append(line)
            else:
                if inside_table:
                    new_lines.append(flush_table())
                    inside_table = False
                new_lines.append(line)
        if inside_table:
            new_lines.append(flush_table())

        tables = re.findall(r'<!-- TABLE_JSON_START -->', "\n".join(new_lines))
        print(f"[DEBUG] Extracted {len(tables)} tables")

        return "\n".join(new_lines)

    # ---------------- CACHE UTILS ----------------
    def _generate_hash(self, content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def _save_to_cache(self, chunks: List[Document], cache_path: Path):
        with open(cache_path, "wb") as f:
            pickle.dump(
                {"timestamp": datetime.now().timestamp(), "chunks": chunks},
                f,
            )

    def _load_from_cache(self, cache_path: Path) -> List[Document]:
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data["chunks"]

    def _is_cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        cache_age = datetime.now() - datetime.fromtimestamp(
            cache_path.stat().st_mtime
        )
        return cache_age < timedelta(days=settings.CACHE_EXPIRE_DAYS)
