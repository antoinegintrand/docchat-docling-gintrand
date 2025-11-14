# **DocChat** 📝🤖  
🚀 **AI-powered Multi-Agent RAG system for intelligent document querying with fact verification**  

![DocChat Cover Image](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/zSuj0yrlvjcVkkbW4frkNA/docchat-landing-page.png)

---

## **📌 Overview**  

**DocChat** is an **improved multi-agent Retrieval-Augmented Generation (RAG) system** designed to help users query **long, complex documents** with **accurate, fact-verified answers**. Unlike traditional chatbots like **ChatGPT or DeepSeek**, which may **hallucinate responses or struggle with structured data**, this version of DocChat **retrieves, verifies, and corrects answers** while running **fully locally** and handling documents more effectively.  

💡 **Key Features & Improvements:**  
✅ **Local Multi-Agent System** – The **Research Agent** and **Verification Agent** now run on **Granite (IBM LLM) locally**, removing the need for cloud API keys.  
✅ **Hybrid Retrieval with Enhanced Embeddings** – Combines **BM25 and vector search** with **all-MiniLM-L6-v2 embeddings** for faster and more accurate retrieval.  
✅ **Improved Preprocessing & Table Handling** – Documents, including **tables**, are now parsed more accurately for **better retrieval performance**.  
✅ **Handles Multiple Documents** – Dynamically selects the most relevant sections even when **multiple files** are uploaded.  
✅ **Scope Detection** – Reduces hallucinations by **rejecting out-of-scope queries**.  
✅ **Fact Verification** – Cross-checks answers against the source documents before returning a response.  
✅ **Web Interface with Gradio** – Seamless document upload and question-answering through a **user-friendly interface**.  

This version represents an **enhanced, local-first implementation** of the original DocChat code with **improved document processing and retrieval**.


---

## **📌 Performance Comparison: Initial vs Improved Preprocessing**  

The table below compares the performance of the **initial Markdown-only handler** and the **improved handler with table extraction, fine splitting, and table-preserving parsing**.  

**Test Context:** The test was performed on the **Google 2024 Environmental Report**, with the following query:  
> *"Retrieve the data center PUE efficiency values in Singapore 2nd facility in 2019 and 2022. Also retrieve regional average CFE in Asia Pacific in 2023."*  

| Feature / Metric | Initial Handler (Markdown only) | Improved Handler (Markdown + Table Extraction + Fine Splitting) |
|-----------------|-------------------------------|---------------------------------------------------------------|
| **Number of Chunks** | 267 | 2055 |
| **Vector Embedding (top chunk)** | score = 1.1369, rank = 12 | score = 0.6619, rank = 3 |
| **BM25 Rank (top chunk)** | 3 | 1 |
| **Hybrid Rank (top chunk)** | 12 | 1 |
| **Total Document Content Length** | 65,946 characters | 3,996 characters |

**Key Takeaways:**  
- The **improved handler** creates **more granular and structured chunks**, allowing precise retrieval of relevant tables.  
- Tables and structured data are **accurately captured**, improving both vector and hybrid search performance.  
- Retrieval ranks (Vector, BM25, Hybrid) are significantly better, making the **answers more accurate and relevant** for the query.

---

## **🛠️ How DocChat Works**  

### **1️⃣ Query Processing & Scope Analysis**  
- Users **upload documents** and **ask a question**.  
- DocChat **analyzes query relevance** and determines if the question is **within scope**.  
- If the query is **irrelevant**, DocChat **rejects it** instead of generating hallucinated responses.  

### **2️⃣ Multi-Agent Research & Retrieval**  
- **Docling** parses documents into a structured format (Markdown, JSON).  
- **LangChain & ChromaDB** handle **hybrid retrieval** (BM25 + vector embeddings).  
- Even when **multiple documents** are uploaded, **DocChat finds the most relevant sections** dynamically.  

### **3️⃣ Answer Generation & Verification**  
- **Research Agent** generates an answer using retrieved content.  
- **Verification Agent** cross-checks the response against the source document.  
- If **verification fails**, a **self-correction loop** re-runs retrieval and research.  

### **4️⃣ Response Finalization**  
- **If the answer passes verification**, it is displayed to the user.  
- **If the question is out of scope**, DocChat informs the user instead of hallucinating.  

---

## **🎯 Why Use DocChat Instead of ChatGPT or DeepSeek?**  

| Feature | **ChatGPT/DeepSeek** ❌ | **DocChat** ✅ |
|---------|-----------------|---------|
| Retrieves from uploaded documents | ❌ No | ✅ Yes |
| Handles multiple documents | ❌ No | ✅ Yes |
| Extracts structured data from PDFs | ❌ No | ✅ Yes |
| Prevents hallucinations | ❌ No | ✅ Yes |
| Fact-checks answers | ❌ No | ✅ Yes |
| Detects out-of-scope queries | ❌ No | ✅ Yes |

🚀 **DocChat is built for enterprise-grade document intelligence, research, and compliance workflows.**  

---

## **📦 Installation**  

### **Prerequisites**
- Install Docker
- For GPU acceleration, ensure **NVIDIA drivers** and **CUDA** are installed
- Minimum VRAM recommended: depends on your local Granite LLM
- download the file granite-3.1-8b-instruct-q4_k_m.gguf from **Hugging Face** and put it in the models folder
 

### **1️⃣ Clone the Repository**  
```bash
git clone https://github.com/antoinegintrand/docchat-docling-gintrand.git docchat
cd docchat
```

### **2️⃣ Set Up Docker Environment using and install dependencies **  

```bash
docker build --no-cache -t docchat .
```

### **5️⃣ Run the Application** 
```bash
docker run --rm -it --gpus all -p 7860:7860 -v ${PWD}:/app -w /app docchat python3 app.py 
```

DocChat will be accessible at `http://127.0.0.1:7860/`.


## 🖥️ Usage Guide  

1️⃣ **Upload one or more documents** (PDF, DOCX, TXT, Markdown).  

2️⃣ **Enter a question** related to the document.  

3️⃣ **Click "Submit"** – DocChat retrieves, analyzes, and verifies the response.  

4️⃣ **Review the answer & verification report** for confidence.  

5️⃣ **If the question is out of scope**, DocChat will inform you instead of fabricating an answer.  



## 📜 License  

This project is licensed under a Customed Non-Commercial License – check LICENSE for more details.

---

## 💬 Contact & Support  

📧 **Email:** [antoine.gintrand@gmail.com]  


## Acknowledgments
This project is based on the original [DocChat](https://github.com/HaileyTQuach/docchat-docling) by HaileyTQuach. Improvements and modifications have been made in this version.
