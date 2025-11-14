# agents/research_agent.py
from typing import Dict, List
from langchain.schema import Document
from .local_llama import get_local_llama

MAX_CHARS = 300000  # adjust to safely fit ~75,000–100,000 tokens
MAX_CHARS = 80000  # adjust for your VRAM

class ResearchAgent:
    def __init__(self):
        """
        Initialize the research agent using the shared local LLaMA model.
        """
        print("Initializing ResearchAgent with shared local LLaMA model...")
        self.model = get_local_llama()
        print("ResearchAgent ready.")

    def sanitize_response(self, response_text: str) -> str:
        """
        Clean and deduplicate the raw model output.
        - Trims whitespace and extra completions.
        - Removes repeated identical answer blocks.
        - Stops at the ###END### token if present.
        """
        if not response_text:
            return ""

        text = response_text.strip()

        # --- 1. Cut off at the stop token if present ---
        if "###END###" in text:
            text = text.split("###END###")[0]

        # --- 2. Split by double newlines to isolate repeated completions ---
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]

        # --- 3. Keep only first unique segments (deduplicate identical repeats) ---
        unique_parts = []
        for p in parts:
            if p not in unique_parts:
                unique_parts.append(p)

        cleaned = "\n\n".join(unique_parts)

        # --- 4. Normalize “None” to “not available” for consistency ---
        cleaned = cleaned.replace(" None", " not available")

        return cleaned.strip()


    def generate_prompt(self, question: str, context: str) -> str:
        """Build a clear prompt for answering a question based on context."""
        prompt = f"""
You are an AI assistant designed to provide precise and factual answers based on the given context.

**Instructions:**
- Answer the following question using only the provided context.
- Be clear, concise, and factual.
- Return as much information as you can get from the context to answer the question.
- End your response with the token: ###END### 

Example format:

Answer: <your answer here>

###END###

**Question:** {question}
**Context:**
{context}

**Provide your answer below:**
"""
        return prompt

    def generate(self, question: str, documents: List[Document]) -> Dict:
        """
        Generate a draft answer using the shared LLaMA model.

        Returns:
            dict: {
                "draft_answer": str,
                "context_used": str
            }
        """
        print(f"\n[DEBUG] ResearchAgent.generate called with question='{question}' and {len(documents)} documents.")

        # Combine and truncate context
        context = "\n\n".join([doc.page_content for doc in documents])
        if len(context) > MAX_CHARS:
            print(f"[DEBUG] Context too long ({len(context)} chars). Truncating to {MAX_CHARS} chars.")
            context = context[:MAX_CHARS]
        print(f"[DEBUG] Using context length: {len(context)} characters.")

        prompt = self.generate_prompt(question, context)
        print("[DEBUG] Prompt created for LLaMA model. Preview:\n", prompt[:500], "...\n")

        try:
            print("[DEBUG] Sending prompt to the shared local LLaMA model...")
            llm_response = self.model(prompt, max_tokens=300, temperature=0.3)
            print("[DEBUG] LLaMA model call returned.")

            # Extract text safely from possible response formats
            if isinstance(llm_response, dict):
                if "text" in llm_response:
                    answer_text = llm_response["text"]
                elif "choices" in llm_response and len(llm_response["choices"]) > 0:
                    answer_text = llm_response["choices"][0].get("text", "")
                elif "content" in llm_response:
                    answer_text = llm_response["content"]
                else:
                    answer_text = str(llm_response)
            elif isinstance(llm_response, str):
                answer_text = llm_response
            else:
                answer_text = ""

            print("[DEBUG] Extracted answer text from LLaMA response.")
            

            # --- DEBUG LINE: Print raw model output ---
            print("\n[DEBUG] RAW MODEL OUTPUT (before sanitization):\n", answer_text, "\n")


        except Exception as e:
            print(f"[ERROR] Exception during model inference: {e}")
            answer_text = "I cannot answer this question due to a model error."

        draft_answer = self.sanitize_response(answer_text) if answer_text else \
            "I cannot answer this question based on the provided documents."
        print(f"[DEBUG] Generated answer: {draft_answer}\n")

        return {
            "draft_answer": draft_answer,
            "context_used": context
        }
