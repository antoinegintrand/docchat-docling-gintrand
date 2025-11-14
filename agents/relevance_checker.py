# agents/relevance_checker.py
import logging
from typing import Any
from llama_cpp import Llama
from agents.local_llama import get_local_llama  # ✅ shared loader
from langchain.schema import Document

logger = logging.getLogger(__name__)


class RelevanceChecker:
    def __init__(self):
        """
        Initialize the relevance checker using the shared local LLaMA model.
        """
        print("=== Initializing RelevanceChecker ===")
        self.model: Llama = get_local_llama()  # ✅ reuse shared instance
        print("=== RelevanceChecker ready (using shared LLaMA model) ===")

    def check(self, question: str, retriever: Any, k: int = 3) -> str:
        """
        Check if the retrieved documents can answer the question.

        Returns one of:
            - "CAN_ANSWER" → documents fully answer the question.
            - "PARTIAL"    → documents partially answer the question.
            - "NO_MATCH"   → documents are irrelevant.
        """
        logger.debug(f"RelevanceChecker.check() called with question='{question}', k={k}")

        # Retrieve top documents
        top_docs = retriever.invoke(question)
        if not top_docs:
            logger.debug("No documents returned from retriever → NO_MATCH.")
            return "NO_MATCH"

        logger.debug(f"Retrieved {len(top_docs)} documents from retriever.")

        # Combine top k texts
        document_content = "\n\n".join(doc.page_content for doc in top_docs[:k])
        logger.debug(f"Built combined document text (length={len(document_content)} chars).")

        # --- Prompt construction ---
        prompt = f"""
You are an AI relevance checker between a user's question and provided document content.

Your task: choose exactly ONE label that best describes how well the document addresses the question.
Do NOT list multiple labels. Do NOT explain your answer.
Respond with ONLY one of the following, on a single line:

CAN_ANSWER  → if the documents fully answer the question.
PARTIAL     → if the documents mention the topic but do not fully answer it.
NO_MATCH    → if the documents do not discuss the topic at all.

Question:
{question}

Document content:
{document_content}

Your single label answer:
"""

        # ✅ Added debug preview of the prompt
        logger.debug(f"Prompt preview (first 400 chars): {prompt[:400].replace(chr(10), ' ')}...")
        ###### debug 1 
        # Find where the document content actually begins
        doc_start = prompt.find("Document content:")
        snippet = prompt[doc_start:doc_start+70000]  # first 400 chars of the actual document content
        print(f"[DEBUG] Total document content length: {len(document_content)} characters")
        print(f"[DEBUG] Document content preview:\n{snippet}")
        ###### debug 2 
        # docs = retriever.invoke(question)
        # print("[DEBUG] Top retrieved snippets:")
        # for i, d in enumerate(docs[:11]):
        #     print(f"Chunk {i+1}:\n{d.page_content[:400]}\n---")
        


        # --- Model inference ---
        try:
            logger.debug(f"Sending prompt to local LLaMA model... (prompt length={len(prompt)} chars)")
            response = self.model(prompt, max_tokens=20, temperature=0.0)
            logger.debug("Raw response received from model.")

            if isinstance(response, dict):
                logger.debug(f"Response keys: {list(response.keys())}")

            llm_response = (
                response.get("choices", [{}])[0].get("text", "").strip().upper()
            )
            logger.debug(f"Extracted model output: '{llm_response}'")

        except Exception as e:
            logger.error(f"Error during model inference: {e}")
            return "NO_MATCH"

        # --- Parse LLM output safely ---
        valid_labels = {"CAN_ANSWER", "PARTIAL", "NO_MATCH"}
        final_label = next((label for label in valid_labels if label in llm_response), "NO_MATCH")

        logger.debug(f"Final classification result: {final_label}")
        return final_label
