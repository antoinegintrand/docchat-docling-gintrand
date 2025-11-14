# retriever/builder.py
import logging
import os
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.embeddings import SentenceTransformerEmbeddings
from config.settings import settings

logger = logging.getLogger(__name__)

class RetrieverBuilder:
    def __init__(self):
        """Initialize the retriever builder with general-purpose dense embeddings."""
        try:
            print("=== Initializing RetrieverBuilder with dense embeddings ===")

            # Use a general-purpose dense model
            self.embeddings = SentenceTransformerEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )

            # Create a subdirectory for this embedding model
            self.model_tag = self.embeddings.model_name.replace("/", "_")
            self.persist_directory = os.path.join(
                settings.CHROMA_DB_PATH, self.model_tag
            )

            print(f"[INFO] Using Chroma DB path: {self.persist_directory}")
            print("=== Dense embeddings initialized successfully ===")

        except Exception as e:
            logger.error(f"Failed to initialize dense embeddings: {e}")
            raise

    def build_hybrid_retriever(self, docs):
        """Build a hybrid retriever combining BM25 (keyword) and dense embeddings (semantic) retrieval."""
        try:
            logger.info("Building hybrid retriever...")

            # --- 🔄 Updated: always build vector store from current docs to avoid stale content ---
            print("[INFO] Building Chroma vector store from current documents...")
            vector_store = Chroma.from_documents(
                documents=docs,
                embedding=self.embeddings,
                persist_directory=None  # in-memory only to avoid old docs
            )
            logger.info("Vector store ready (in-memory, current documents only).")

            # Keyword-based retriever
            bm25 = BM25Retriever.from_documents(
                documents=docs,
                k=50  # top K results
            )
            logger.info("BM25 retriever created successfully.")

            # Vector-based retriever
            vector_retriever = vector_store.as_retriever(
                search_kwargs={"k": settings.VECTOR_SEARCH_K}
            )
            logger.info("Vector retriever created successfully.")

            # --- 🧠 DEBUG SECTION ---
            question = "Retrieve the data center PUE efficiency values in Singapore 2nd facility in 2019 and 2022. Also retrieve regional average CFE in Asia pacific in 2023"

            # --- BM25 results ---
            bm25_results0 = bm25.invoke(question)
            print("\n--- BM25 top results ---")
            for d in bm25_results0[:5]:
                print(d.page_content[:200], "\n")

            # --- Check which docs contain 'Singapore 2nd facility' ---
            targ_text = 'Singapore | Location: 2nd facility'
            print("\n--- targ_text ---")
            for i, d in enumerate(docs):
                if targ_text in d.page_content:
                    print(f"Chunk {i} found: {d.page_content[:200]}")    

            # --- Vector results with scores ---
            print("\n--- Vector top 5 results with chunk number and score ---")
            vector_results_with_score = vector_store.similarity_search_with_score(question, k=5)
            for i, (d, score) in enumerate(vector_results_with_score, 1):
                print(f"[{i}] Score: {score:.4f} | Content preview: {d.page_content[:200]}\n")

            # --- Check chunk 309 specifically for vector store ---
            chunk_309_list = [doc for doc in docs if targ_text in doc.page_content]
            if chunk_309_list:
                chunk_309 = chunk_309_list[0]

                all_scores = vector_store.similarity_search_with_score(question, k=len(docs))
                for rank, (doc, score) in enumerate(all_scores, 1):
                    if doc.page_content == chunk_309.page_content:
                        print(f"\n--- Chunk 309 vector ---")
                        print(f"Rank: {rank}")
                        print(f"Score: {score:.4f}")
                        print(f"Content preview: {doc.page_content[:200]}")
                        break
            else:
                print("Chunk 309 not found in the documents.")

            # --- BM25 rank for chunk 309 ---
            bm25_results = bm25.invoke(question, k=50)
            chunk_309_list = [doc for doc in docs if targ_text in doc.page_content]

            if chunk_309_list:
                chunk_309 = chunk_309_list[0]
                # Find the rank of chunk_309 in bm25_results
                print("number of top bm25 :", len(bm25_results))
                rank = next((i+1 for i, d in enumerate(bm25_results) if d.page_content == chunk_309.page_content), None)
                if rank:
                    print(f"\n--- Chunk 309 BM25 ---")
                    print(f"Rank in BM25 results: {rank} (out of {len(bm25_results)})")
                    print(f"Content preview: {chunk_309.page_content[:200]}")
                else:
                    print("Chunk 309 not returned in BM25 top results")
            else:
                print("Chunk 309 not found in the documents")    
            # --- END DEBUG SECTION ---

            # Combine both retrievers
            hybrid_retriever = EnsembleRetriever(
                retrievers=[bm25, vector_retriever],
                weights=settings.HYBRID_RETRIEVER_WEIGHTS
            )
            logger.info("Hybrid retriever created successfully.")

            # Get hybrid results
            hybrid_results = hybrid_retriever.invoke(question, k=50)

            # --- Hybrid rank for chunk 309 ---
            if chunk_309_list:
                rank_hybrid = next((i+1 for i, d in enumerate(hybrid_results) if d.page_content == chunk_309.page_content), None)
                if rank_hybrid:
                    print(f"\n--- Chunk 309 HYBRID ---")
                    print(f"Rank in Hybrid results: {rank_hybrid} (out of {len(hybrid_results)})")
                else:
                    print("Chunk 309 not returned in Hybrid top results")
            # --- END print Hybrid rank for chunk 309 ---        

            return hybrid_retriever

        except Exception as e:
            logger.error(f"Failed to build hybrid retriever: {e}")
            raise
