import time
from langgraph.graph import StateGraph, END 
from typing import TypedDict, List, Dict
from .research_agent import ResearchAgent
from .verification_agent import VerificationAgent
from .relevance_checker import RelevanceChecker
from langchain.schema import Document
from langchain.retrievers import EnsembleRetriever
import logging

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    question: str
    documents: List[Document]
    draft_answer: str
    verification_report: str
    is_relevant: bool
    retriever: EnsembleRetriever
    timings: Dict[str, float]  # <-- Added to store per-agent timing

class AgentWorkflow:
    def __init__(self, fast_mode: bool = True, max_chunks: int = 20, skip_verification: bool = False):
        self.fast_mode = fast_mode
        self.max_chunks = max_chunks
        self.skip_verification = skip_verification

        self.researcher = ResearchAgent()
        self.verifier = VerificationAgent()
        self.relevance_checker = RelevanceChecker()
        self.compiled_workflow = self.build_workflow()  # Compile once during initialization
        
    def build_workflow(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("check_relevance", self._check_relevance_step)
        workflow.add_node("research", self._research_step)
        workflow.add_node("verify", self._verification_step)
        workflow.set_entry_point("check_relevance")
        workflow.add_conditional_edges(
            "check_relevance",
            self._decide_after_relevance_check,
            {"relevant": "research", "irrelevant": END}
        )
        workflow.add_edge("research", "verify")
        workflow.add_conditional_edges(
            "verify",
            self._decide_next_step,
            {"re_research": "research", "end": END}
        )
        return workflow.compile()
    
    def _check_relevance_step(self, state: AgentState) -> Dict:
        start = time.time()
        retriever = state["retriever"]
        classification = self.relevance_checker.check(
            question=state["question"], 
            retriever=retriever, 
            k=self.max_chunks
        )
        elapsed = time.time() - start
        timings = state.get("timings", {})
        timings["relevance_checker_time"] = round(elapsed, 2)

        if classification in ("CAN_ANSWER", "PARTIAL"):
            return {"is_relevant": True, "timings": timings}
        else:
            return {
                "is_relevant": False,
                "draft_answer": "This question isn't related (or there's no data) for your query.",
                "timings": timings
            }
    
    def full_pipeline(self, question: str, retriever: EnsembleRetriever):
        try:
            print(f"[DEBUG] Starting full_pipeline with question='{question}'")
            documents = retriever.invoke(question)
            logger.info(f"Retrieved {len(documents)} relevant documents")

            initial_state = AgentState(
                question=question,
                documents=documents,
                draft_answer="",
                verification_report="",
                is_relevant=False,
                retriever=retriever,
                timings={}
            )
            
            final_state = self.compiled_workflow.invoke(initial_state)
            
            # Calculate total pipeline time as sum of individual steps
            total_pipeline_time = sum(final_state["timings"].values())

            return {
                "draft_answer": final_state["draft_answer"],
                "verification_report": final_state["verification_report"],
                "timings": final_state["timings"],
                "pipeline_time": round(total_pipeline_time, 2)
            }
        except Exception as e:
            logger.error(f"Workflow execution failed: {e}")
            raise
    
    def _research_step(self, state: AgentState) -> Dict:
        start = time.time()
        print(f"[DEBUG] Entered _research_step with question='{state['question']}'")
        docs = state["documents"]
        if self.fast_mode:
            docs = docs[:self.max_chunks]
            print(f"[DEBUG] Fast mode: using top {len(docs)} chunks")

        result = self.researcher.generate(state["question"], docs)
        elapsed = time.time() - start
        timings = state.get("timings", {})
        timings["research_agent_time"] = round(elapsed, 2)

        print("[DEBUG] Researcher returned draft answer.")
        return {"draft_answer": result["draft_answer"], "timings": timings}
    
    def _verification_step(self, state: AgentState) -> Dict:
        start = time.time()
        if self.skip_verification:
            print("[DEBUG] Skipping verification step (fast mode)")
            elapsed = time.time() - start
            timings = state.get("timings", {})
            timings["verification_agent_time"] = round(elapsed, 2)
            return {"verification_report": "Skipped for fast CPU testing", "timings": timings}

        print("[DEBUG] Entered _verification_step. Verifying the draft answer...")
        docs = state["documents"]
        if self.fast_mode:
            docs = docs[:self.max_chunks]
            print(f"[DEBUG] Fast mode: verifying top {len(docs)} chunks")

        result = self.verifier.check(state["draft_answer"], docs)
        elapsed = time.time() - start
        timings = state.get("timings", {})
        timings["verification_agent_time"] = round(elapsed, 2)

        print("[DEBUG] VerificationAgent returned a verification report.")
        return {"verification_report": result["verification_report"], "timings": timings}
    
    def _decide_after_relevance_check(self, state: AgentState) -> str:
        decision = "relevant" if state["is_relevant"] else "irrelevant"
        print(f"[DEBUG] _decide_after_relevance_check -> {decision}")
        return decision
    
    def _decide_next_step(self, state: AgentState) -> str:
        verification_report = state["verification_report"]
        print(f"[DEBUG] _decide_next_step with verification_report='{verification_report}'")
        if "Supported: NO" in verification_report or "Relevant: NO" in verification_report:
            logger.info("[DEBUG] Verification indicates re-research needed.")
            return "re_research"
        else:
            logger.info("[DEBUG] Verification successful, ending workflow.")
            return "end"
