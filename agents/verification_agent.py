# agents/verification_agent.py
from typing import Dict, List
from langchain.schema import Document
from .local_llama import get_local_llama

class VerificationAgent:
    def __init__(self):
        """
        Initialize the verification agent using the shared local LLaMA model.
        """
        print("Initializing VerificationAgent with shared local LLaMA model...")
        self.model = get_local_llama()
        print("VerificationAgent ready.")

    def sanitize_response(self, response_text: str) -> str:
        """Clean and strip the raw model output."""
        return response_text.strip()

    def generate_prompt(self, answer: str, context: str) -> str:
        """Build a strict prompt for verifying an answer against the context."""
        prompt = f"""
You are an AI assistant designed to verify the accuracy and relevance of answers based on provided context.

**Instructions:**
- Verify the following answer against the provided context.
- Check for:
  1. Direct/indirect factual support (YES/NO)
  2. Unsupported claims (list any if present)
  3. Contradictions (quote the exact lines or phrases from the context that conflict)
  4. Relevance to the question (YES/NO)
- Provide additional details or explanations where relevant.
- Respond in the exact format below, replacing placeholders with real information.
- Do NOT output "<...>" or "..." or "item1" — instead, quote actual content from the context.

**Format:**
Supported: YES or NO
Unsupported Claims: ["unsupported claim text", ...]
Contradictions: ["quoted contradictory text from context", ...]
Relevant: YES or NO
Additional Details: brief explanation or reasoning

**Answer:**
{answer}

**Context:**
{context}

Respond ONLY using the format above.
"""
        return prompt

    def parse_verification_response(self, response_text: str) -> Dict:
        """Parse the LLaMA model output into structured verification data."""
        try:
            lines = response_text.split('\n')
            verification = {}
            for line in lines:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().capitalize()
                    value = value.strip()
                    if key in {"Supported", "Unsupported claims", "Contradictions", "Relevant", "Additional details"}:
                        if key in {"Unsupported claims", "Contradictions"}:
                            if value.startswith('[') and value.endswith(']'):
                                items = value[1:-1].split(',')
                                items = [item.strip().strip('"').strip("'") for item in items if item.strip()]
                                verification[key] = items
                            else:
                                verification[key] = []
                        elif key == "Additional details":
                            verification[key] = value
                        else:
                            verification[key] = value.upper()

            # Ensure all expected keys exist
            for key in ["Supported", "Unsupported Claims", "Contradictions", "Relevant", "Additional Details"]:
                if key not in verification:
                    if key in {"Unsupported Claims", "Contradictions"}:
                        verification[key] = []
                    elif key == "Additional Details":
                        verification[key] = ""
                    else:
                        verification[key] = "NO"
            return verification

        except Exception as e:
            print(f"[ERROR] Parsing verification response failed: {e}")
            return {
                "Supported": "NO",
                "Unsupported Claims": [],
                "Contradictions": [],
                "Relevant": "NO",
                "Additional Details": "Failed to parse model response."
            }

    def format_verification_report(self, verification: Dict) -> str:
        """Format the structured verification dictionary into a human-readable report."""
        report = f"**Supported:** {verification.get('Supported', 'NO')}\n"
        report += f"**Unsupported Claims:** {', '.join(verification.get('Unsupported Claims', [])) or 'None'}\n"
        report += f"**Contradictions:** {', '.join(verification.get('Contradictions', [])) or 'None'}\n"
        report += f"**Relevant:** {verification.get('Relevant', 'NO')}\n"
        report += f"**Additional Details:** {verification.get('Additional Details', 'None')}\n"
        return report

    def check(self, answer: str, documents: List[Document]) -> Dict:
        """Verify an answer against the given documents and return a structured report."""
        print(f"[DEBUG] VerificationAgent.check() called with {len(documents)} documents.")
        context = "\n\n".join([doc.page_content for doc in documents])
        print(f"[DEBUG] Combined context length: {len(context)} characters.")

        prompt = self.generate_prompt(answer, context)
        print(f"[DEBUG] Prompt created. Length = {len(prompt)} characters.")
        print("[DEBUG] Sending prompt to shared local LLaMA model...")

        try:
            response = self.model(prompt, max_tokens=300, temperature=0.0)
            # Extract text safely
            if isinstance(response, dict) and "choices" in response and len(response["choices"]) > 0:
                llm_response = response["choices"][0].get("text", "")
            elif isinstance(response, str):
                llm_response = response
            else:
                llm_response = ""

        except Exception as e:
            print(f"[ERROR] LLaMA inference failed: {e}")
            llm_response = ""

        sanitized_response = self.sanitize_response(llm_response)
        verification_data = self.parse_verification_response(sanitized_response)
        formatted_report = self.format_verification_report(verification_data)
        print("[DEBUG] Final formatted verification report:")
        print(formatted_report)

        return {
            "verification_report": formatted_report,
            "context_used": context
        }
