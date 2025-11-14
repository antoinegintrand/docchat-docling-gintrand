import gradio as gr
import hashlib
from typing import List, Dict
import os
import time

from document_processor.file_handler import DocumentProcessor
from retriever.builder import RetrieverBuilder
from agents.workflow import AgentWorkflow
from config import constants, settings
from utils.logging import logger

# Example documents and questions
EXAMPLES = {
    "Google 2024 Environmental Report": {
        "question": "Retrieve the data center PUE efficiency values in Singapore 2nd facility in 2019 and 2022. Also retrieve regional average CFE in Asia pacific in 2023",
        "file_paths": ["examples/google-2024-environmental-report.pdf"]  
    },
    "DeepSeek-R1 Technical Report": {
        "question": "Summarize DeepSeek-R1 model's performance evaluation on all coding tasks against OpenAI o1-mini model",
        "file_paths": ["examples/DeepSeek Technical Report.pdf"]
    },    
    "Gintrand 2021 ApJ Paper": {
        "question": "What is a BRP solution?",
        "file_paths": ["examples/Gintrand_2021_ApJ_920_113.pdf"]
    }
}

def main():
    processor = DocumentProcessor()
    retriever_builder = RetrieverBuilder()
    workflow = AgentWorkflow()

    # Custom CSS
    css = """
    .title { font-size: 1.5em !important; text-align: center !important; color: #FFD700; }
    .subtitle { font-size: 1em !important; text-align: center !important; color: #FFD700; }
    .text { text-align: center; }
    """

    # Custom JS animation
    js = """
    function createGradioAnimation() {
        var container = document.createElement('div');
        container.id = 'gradio-animation';
        container.style.fontSize = '2em';
        container.style.fontWeight = 'bold';
        container.style.textAlign = 'center';
        container.style.marginBottom = '20px';
        container.style.color = '#eba93f';
        var text = 'Welcome to DocChat 🐥!';
        for (var i = 0; i < text.length; i++) {
            (function(i){
                setTimeout(function(){
                    var letter = document.createElement('span');
                    letter.style.opacity = '0';
                    letter.style.transition = 'opacity 0.1s';
                    letter.innerText = text[i];
                    container.appendChild(letter);
                    setTimeout(function() { letter.style.opacity = '0.9'; }, 50);
                }, i * 250);
            })(i);
        }
        var gradioContainer = document.querySelector('.gradio-container');
        gradioContainer.insertBefore(container, gradioContainer.firstChild);
        return 'Animation created';
    }
    """

    with gr.Blocks(theme=gr.themes.Citrus(), title="DocChat 🐥", css=css, js=js) as demo:
        gr.Markdown("## DocChat: powered by Docling 🐥 and LangGraph", elem_classes="subtitle")
        gr.Markdown("# How it works ✨:", elem_classes="title")
        gr.Markdown("📤 Upload your document(s), enter your query then hit Submit 📝", elem_classes="text")
        gr.Markdown("Or select an example from the drop-down menu, click Load Example then Submit 📝", elem_classes="text")
        gr.Markdown("⚠️ **Note:** DocChat only accepts '.pdf', '.docx', '.txt', '.md'", elem_classes="text")

        # Session state for document hashes & retriever
        session_state = gr.State({"file_hashes": frozenset(), "retriever": None})

        # Layout
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Example 📂")
                example_dropdown = gr.Dropdown(
                    label="Select an Example 🐥",
                    choices=list(EXAMPLES.keys()),
                    value=None
                )
                load_example_btn = gr.Button("Load Example 🛠️")
                files = gr.Files(label="📄 Upload Documents", file_types=constants.ALLOWED_TYPES)
                question = gr.Textbox(label="❓ Question", lines=3)
                submit_btn = gr.Button("Submit 🚀")
            with gr.Column():
                answer_output = gr.Textbox(label="🐥 Answer", interactive=False)
                verification_output = gr.Textbox(label="✅ Verification Report")
                timing_output = gr.Textbox(label="⏱️ Timing Info", interactive=False)

        # Load example function
        def load_example(example_key: str):
            if not example_key or example_key not in EXAMPLES:
                return [], ""
            ex_data = EXAMPLES[example_key]
            question = ex_data["question"]
            loaded_files = [path for path in ex_data["file_paths"] if os.path.exists(path)]
            for path in ex_data["file_paths"]:
                if not os.path.exists(path):
                    logger.warning(f"File not found: {path}")
            return loaded_files, question

        load_example_btn.click(fn=load_example, inputs=[example_dropdown], outputs=[files, question])

        # Process question with timing
        def process_question(question_text: str, uploaded_files: List, state: Dict):
            try:
                if not question_text.strip():
                    raise ValueError("❌ Question cannot be empty")
                if not uploaded_files:
                    raise ValueError("❌ No documents uploaded")

                timing_info = {}

                # --- File hashing ---
                start = time.time()
                current_hashes = _get_file_hashes(uploaded_files)
                timing_info["hashing_time"] = round(time.time() - start, 2)

                # --- Process documents & retriever ---
                if state["retriever"] is None or current_hashes != state["file_hashes"]:
                    start = time.time()
                    chunks = processor.process(uploaded_files)
                    timing_info["chunking_time"] = round(time.time() - start, 2)

                    start = time.time()
                    retriever = retriever_builder.build_hybrid_retriever(chunks)
                    timing_info["retriever_build_time"] = round(time.time() - start, 2)

                    state.update({"file_hashes": current_hashes, "retriever": retriever})
                else:
                    timing_info["chunking_time"] = 0
                    timing_info["retriever_build_time"] = 0

                # --- Run full pipeline with per-agent timing ---
                result = workflow.full_pipeline(question=question_text, retriever=state["retriever"])
                
                # Merge per-agent timings with preprocessing timings
                all_timings = timing_info.copy()
                agent_timings = result.get("timings", {})
                for k, v in agent_timings.items():
                    all_timings[k] = v
                all_timings["pipeline_time"] = result.get("pipeline_time", 0)

                # Format timing info
                timing_str = "\n".join([f"{k}: {v}s" for k, v in all_timings.items()])
                return result["draft_answer"], result["verification_report"], timing_str, state

            except Exception as e:
                logger.error(f"Processing error: {str(e)}")
                return f"❌ Error: {str(e)}", "", "", state

        submit_btn.click(
            fn=process_question,
            inputs=[question, files, session_state],
            outputs=[answer_output, verification_output, timing_output, session_state]
        )

    demo.launch(server_name="0.0.0.0", server_port=7860)


def _get_file_hashes(uploaded_files: List) -> frozenset:
    """Generate SHA-256 hashes for uploaded files."""
    hashes = set()
    for file in uploaded_files:
        with open(file.name, "rb") as f:
            hashes.add(hashlib.sha256(f.read()).hexdigest())
    return frozenset(hashes)


if __name__ == "__main__":
    main()
