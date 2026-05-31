import os
import json
import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
import chromadb
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# We import helpers from ingest
from ingest import get_embedding_function, get_collection_name

def configure_gemini():
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)

def search_ddg(query, num_results=3):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
    try:
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, 'html.parser')
        results = []
        for div in soup.find_all('div', class_='result__body')[:num_results]:
            snippet_el = div.find('a', class_='result__snippet')
            title_el = div.find('a', class_='result__a')
            if title_el and snippet_el:
                title = title_el.text.strip()
                link = title_el['href']
                snippet = snippet_el.text.strip()
                
                # Clean redirects
                if "uddg=" in link:
                    try:
                        link = link.split("uddg=")[1].split("&")[0]
                        link = requests.utils.unquote(link)
                    except Exception:
                        pass
                elif link.startswith('//'):
                    link = 'https:' + link
                    
                results.append({
                    "title": title,
                    "link": link,
                    "snippet": snippet
                })
        return results
    except Exception as e:
        print(f"Error scraping DuckDuckGo: {e}")
        return []

class RAGEngine:
    def __init__(self):
        self.load_config()
        self.client = chromadb.PersistentClient(path=self.db_dir)
        self.trace = []
        self.history = []

    def load_config(self):
        with open("config.json", "r") as f:
            self.config = json.load(f)
        
        self.db_dir = self.config["chroma_db_dir"]
        self.distance_threshold = self.config["distance_threshold"]
        self.emb_model = self.config["embedding_model"]
        self.gen_model_name = self.config["generation_model"]
        self.class_model_name = self.config["classification_model"]
        self.collection_name = get_collection_name(self.emb_model)
        self.emb_fn = get_embedding_function(self.emb_model)

    def log_trace(self, step_type, message):
        self.trace.append({
            "type": step_type,
            "message": message
        })

    def is_ingested(self) -> bool:
        try:
            self.load_config()
            collections = self.client.list_collections()
            names = [c.name for c in collections]
            if self.collection_name not in names:
                return False
            col = self.client.get_collection(self.collection_name, embedding_function=self.emb_fn)
            return col.count() > 0
        except Exception:
            return False

    def check_file_ingested(self, filename) -> bool:
        try:
            if not self.is_ingested():
                return False
            col = self.client.get_collection(self.collection_name, embedding_function=self.emb_fn)
            res = col.get(where={"source": filename}, limit=1)
            return len(res["ids"]) > 0
        except Exception:
            return False

    def _is_greeting(self, query: str) -> bool:
        clean = query.strip().lower().replace(".", "").replace("!", "")
        greetings = {"hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening", "yo"}
        return clean in greetings

    def _is_gemini_model(self, model_name: str) -> bool:
        return model_name.startswith("models/") or "gemini" in model_name.lower()

    def classify_query(self, query: str) -> str:
        if self._is_greeting(query):
            return "greeting"

        prompt = f"""You are a query classifier for a QA chatbot specialized in the MAS E-Payments User Protection Guidelines.
Your job is to determine whether the user's query is relevant to e-payments, financial institutions, user liability, unauthorized transactions, erroneous transactions, digital security tokens, notification alerts, or MAS e-payments regulations.

Examples of ON-TOPIC queries:
- What is the cooling-off period for token activation?
- Who is liable for unauthorized transactions?
- How to report an erroneous transaction?
- What are high-risk activities under MAS guidelines?
- Does the guidelines cover credit cards?

Examples of OFF-TOPIC queries:
- What is the capital of France?
- What is the minimum bending radius of optical fiber?
- Write a python script to sort a list.
- Tell me about IoT cybersecurity guide.
- Explain quantum computing.

Respond with EXACTLY "on-topic" or "off-topic". Do not include any other words, punctuation, markdown formatting, or explanation.

User query: "{query}"
Classification:"""

        if self._is_gemini_model(self.class_model_name):
            try:
                configure_gemini()
                model = genai.GenerativeModel(self.class_model_name)
                response = model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.0,
                        max_output_tokens=100
                    )
                )
                result = response.text.strip().lower()
                if "on-topic" in result:
                    return "on-topic"
                return "off-topic"
            except Exception as e:
                print(f"Gemini classifier error: {e}")
                return "on-topic"
        else:
            try:
                url = "http://localhost:11434/api/generate"
                r = requests.post(url, json={
                    "model": self.class_model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0}
                }, timeout=15)
                r.raise_for_status()
                result = r.json()["response"].strip().lower()
                if "on-topic" in result:
                    return "on-topic"
                return "off-topic"
            except Exception as e:
                print(f"Ollama classifier error: {e}")
                if "connection refused" in str(e).lower() or "connectionerror" in str(e).lower():
                    raise RuntimeError(
                        f"Could not connect to Ollama. Make sure Ollama is running locally and "
                        f"the model '{self.class_model_name}' has been pulled."
                    )
                return "on-topic"

    def rewrite_query(self, query: str) -> str:
        """
        Generates an optimized search query using the generator model.
        """
        prompt = f"""You are a search query optimizer for a technical document RAG system.
The user is querying a regulatory guideline about E-Payments User Protection.
Rewrite the user's query to make it more descriptive, keyword-rich, and optimized for semantic vector search.
Return ONLY the rewritten query text. Do not include any headers, explanation, quotes, or markdown formatting.

Original Query: {query}
Rewritten Query:"""

        if self._is_gemini_model(self.gen_model_name):
            configure_gemini()
            model = genai.GenerativeModel(self.gen_model_name)
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.0
                )
            )
            return response.text.strip()
        else:
            try:
                url = "http://localhost:11434/api/generate"
                r = requests.post(url, json={
                    "model": self.gen_model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0}
                }, timeout=15)
                r.raise_for_status()
                return r.json()["response"].strip()
            except Exception:
                return query

    def clear_history(self):
        self.history = []

    def condense_query(self, query: str) -> str:
        """
        Rewrites a follow-up query into a standalone query using the conversation history.
        """
        if not self.history:
            return query

        self.log_trace("ACT", "Condensing user query based on conversation history.")
        history_parts = []
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "Assistant"
            history_parts.append(f"{role}: {turn['content']}")
        history_text = "\n".join(history_parts)

        prompt = f"""You are a conversation assistant.
Given the following conversation history and a follow-up question, rewrite the follow-up question to be a standalone question that can be understood without the conversation history.
Do NOT answer the question. Return ONLY the rewritten standalone question text. Do not add quotes, markdown formatting, or explanations.

Conversation History:
{history_text}

Follow-up Question: {query}
Standalone Question:"""

        try:
            condensed = self._generate_response(prompt)
            condensed = condensed.strip().strip('"').strip("'")
            self.log_trace("OBSERVE", f"Standalone query formulated: '{condensed}'")
            return condensed
        except Exception as e:
            self.log_trace("OBSERVE", f"Query condensation failed: {str(e)}. Using original query.")
            return query

    def _parse_chroma_results(self, results) -> list:
        chunks = []
        if not results or not results.get("documents") or not results["documents"][0]:
            return chunks
        
        docs = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if "distances" in results and results["distances"] else [0.0] * len(docs)
        
        for i in range(len(docs)):
            dist = distances[i]
            sim = max(0.0, min(1.0, 1.0 - dist))
            chunks.append({
                "text": docs[i],
                "page": metadatas[i].get("page", 0),
                "source": metadatas[i].get("source", ""),
                "distance": dist,
                "similarity": sim
            })
        return chunks

    def _merge_chunks(self, chunks1: list, chunks2: list) -> list:
        seen = set()
        merged = []
        for c in chunks1 + chunks2:
            key = c["text"].strip()
            if key not in seen:
                seen.add(key)
                merged.append(c)
            else:
                for m in merged:
                    if m["text"].strip() == key:
                        if c["similarity"] > m["similarity"]:
                            m["similarity"] = c["similarity"]
                            m["distance"] = c["distance"]
                        break
        return merged

    def rerank_chunks(self, query: str, chunks: list) -> list:
        cohere_key = os.getenv("COHERE_API_KEY")
        if not cohere_key:
            self.log_trace("REASON", "COHERE_API_KEY not found in environment. Skipping reranking.")
            return chunks

        self.log_trace("ACT", f"Sending {len(chunks)} chunks to Cohere Rerank API with query: '{query}'")
        try:
            url = "https://api.cohere.com/v1/rerank"
            headers = {
                "Authorization": f"Bearer {cohere_key}",
                "Content-Type": "application/json"
            }
            documents = [c["text"] for c in chunks]
            data = {
                "model": "rerank-english-v3.0",
                "query": query,
                "documents": documents,
                "top_n": len(chunks)
            }
            r = requests.post(url, headers=headers, json=data, timeout=15)
            r.raise_for_status()
            res = r.json()
            
            reranked_chunks = []
            for item in res.get("results", []):
                idx = item["index"]
                score = item["relevance_score"]
                chunk = chunks[idx].copy()
                chunk["rerank_score"] = score
                chunk["similarity"] = score  # overwrite similarity with rerank relevance score for routing check
                reranked_chunks.append(chunk)
            
            # Append any chunks that were missed by the reranker (safety fallback)
            returned_indices = {item["index"] for item in res.get("results", [])}
            for idx, chunk in enumerate(chunks):
                if idx not in returned_indices:
                    chunk["rerank_score"] = 0.0
                    chunk["similarity"] = 0.0
                    reranked_chunks.append(chunk)
            
            top_score = reranked_chunks[0]["similarity"] if reranked_chunks else 0.0
            self.log_trace("OBSERVE", f"Cohere Rerank returned scores. Top rerank score: {top_score:.4f}")
            return reranked_chunks
        except Exception as e:
            self.log_trace("OBSERVE", f"Cohere Rerank API call failed: {str(e)}. Falling back to vector search similarity.")
            return chunks

    def _generate_response(self, prompt: str) -> str:
        if self._is_gemini_model(self.gen_model_name):
            configure_gemini()
            model = genai.GenerativeModel(self.gen_model_name)
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(temperature=0.2)
            )
            return response.text.strip()
        else:
            url = "http://localhost:11434/api/generate"
            r = requests.post(url, json={
                "model": self.gen_model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2}
            }, timeout=30)
            r.raise_for_status()
            return r.json()["response"].strip()

    def query(self, query: str) -> dict:
        self.load_config()
        self.trace = []

        # 0. Conversation Memory Query Condensation
        condensed_query = self.condense_query(query)

        # 1. Input Guardrail: Classification
        self.log_trace("ACT", f"Classifying query topic: '{condensed_query}'")
        try:
            classification = self.classify_query(condensed_query)
        except Exception as e:
            self.log_trace("OBSERVE", f"Classification failed: {str(e)}")
            return {
                "answer": str(e),
                "guardrailed": True,
                "source_chunks": [],
                "trace": self.trace
            }

        if classification == "greeting":
            self.log_trace("OBSERVE", "Query classified as 'greeting'.")
            self.log_trace("REASON", "User greeted the bot. Bypassing search pipeline and returning a friendly introduction.")
            self.log_trace("ACT", "Formulating greeting response.")
            self.log_trace("OBSERVE", "Greeting response formulated.")
            answer = "Hello! I am a specialized hybrid assistant for the MAS E-Payments User Protection Guidelines. How can I help you today?"
            self.history.append({"role": "user", "content": query})
            self.history.append({"role": "assistant", "content": answer})
            return {
                "answer": answer,
                "guardrailed": False,
                "source_chunks": [],
                "trace": self.trace
            }

        if classification == "off-topic":
            self.log_trace("OBSERVE", "Query classified as 'off-topic'.")
            self.log_trace("REASON", "Query is unrelated to IoT cybersecurity, telecom cabling, or network infrastructure. Blocking via Input Guardrail.")
            return {
                "answer": "I'm sorry, I can only answer questions related to the E-Payments User Protection Guidelines (e.g., unauthorized transactions, erroneous transactions, financial institution duties, account holder duties, and liability caps).",
                "guardrailed": True,
                "source_chunks": [],
                "trace": self.trace
            }

        self.log_trace("OBSERVE", "Query classified as 'on-topic'. Proceeding to document retrieval pipeline.")

        # 2. Initial ChromaDB Query
        self.log_trace("ACT", f"Querying ChromaDB for: '{condensed_query}'")
        try:
            col = self.client.get_collection(self.collection_name, embedding_function=self.emb_fn)
            results = col.query(query_texts=[condensed_query], n_results=5)
            chunks = self._parse_chroma_results(results)
        except Exception as e:
            self.log_trace("OBSERVE", f"ChromaDB query failed: {str(e)}")
            chunks = []
            
        top_sim = max([c["similarity"] for c in chunks]) if chunks else 0.0
        self.log_trace("OBSERVE", f"Retrieved {len(chunks)} chunks. Top similarity: {top_sim:.4f}")

        # 3. Query Rewriting Check (Threshold 0.5)
        active_query = condensed_query
        if top_sim < 0.5:
            self.log_trace("REASON", f"Top similarity {top_sim:.4f} is below 0.5 threshold. Attempting query rewrite.")
            self.log_trace("ACT", "Calling LLM to rewrite query.")
            rewritten = self.rewrite_query(condensed_query)
            self.log_trace("OBSERVE", f"Rewritten query: '{rewritten}'")
            active_query = rewritten
            
            self.log_trace("ACT", f"Querying ChromaDB again with rewritten query: '{rewritten}'")
            try:
                results2 = col.query(query_texts=[rewritten], n_results=5)
                chunks2 = self._parse_chroma_results(results2)
                chunks = self._merge_chunks(chunks, chunks2)
                new_top_sim = max([c["similarity"] for c in chunks]) if chunks else 0.0
                self.log_trace("OBSERVE", f"Retrieved {len(chunks2)} chunks from rewritten query. Combined unique chunks: {len(chunks)}. New top similarity: {new_top_sim:.4f}")
            except Exception as e:
                self.log_trace("OBSERVE", f"Second ChromaDB query failed: {str(e)}")
        else:
            self.log_trace("REASON", f"Top similarity {top_sim:.4f} is >= 0.5. Query rewriting skipped.")

        # 4. Cohere Reranking
        cohere_key = os.getenv("COHERE_API_KEY")
        if cohere_key and chunks:
            self.log_trace("REASON", "COHERE_API_KEY is configured. Proceeding to rerank chunks.")
            chunks = self.rerank_chunks(active_query, chunks)
            chunks = sorted(chunks, key=lambda x: x["similarity"], reverse=True)
            top_score = chunks[0]["similarity"] if chunks else 0.0
        else:
            if not cohere_key:
                self.log_trace("REASON", "Cohere API key not found in environment. Using vector search similarity directly.")
            top_score = max([c["similarity"] for c in chunks]) if chunks else 0.0

        # Construct history text to pass into LLM prompts
        history_parts = []
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "Assistant"
            history_parts.append(f"{role}: {turn['content']}")
        history_text = "\n".join(history_parts) if history_parts else "No previous conversation history."

        # 5. Score Cutoff Routing (Threshold 0.5)
        if top_score >= 0.5:
            self.log_trace("REASON", f"Top relevance score {top_score:.4f} is >= 0.5. Answering using local document context.")
            self.log_trace("ACT", "Formulating answer using local document chunks.")
            
            context_chunks = chunks[:5]
            context_parts = []
            for i, c in enumerate(context_chunks):
                context_parts.append(f"Chunk {i+1} (Source: {c['source']}, Page {c['page']}):\n{c['text']}")
            context_text = "\n\n".join(context_parts)
            
            prompt = f"""You are a specialized technical assistant answering questions about the MAS E-Payments User Protection Guidelines in Singapore.
You must answer the question using ONLY the provided local document context. You may also refer to the conversation history to maintain context.

Local Document Context:
{context_text}

Conversation History:
{history_text}

User Question: {query}

Rules:
1. Base your answer strictly on the provided local document context. Do not assume or extrapolate.
2. If the context does not contain the answer, say "I cannot find the answer in the provided documents."
3. You MUST cite the source document and page number for facts you extract using bracketed citations, e.g. [E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf, Page 5]. Cite page numbers as they appear in the metadata. Do not cite if the fact is not in the source.
4. Keep your answer professional, clear, and concise.

Answer:"""
            
            try:
                answer = self._generate_response(prompt)
                self.log_trace("OBSERVE", "Local-grounded answer generated successfully.")
                self.history.append({"role": "user", "content": query})
                self.history.append({"role": "assistant", "content": answer})
                return {
                    "answer": answer,
                    "guardrailed": False,
                    "source_chunks": context_chunks,
                    "trace": self.trace
                }
            except Exception as e:
                self.log_trace("OBSERVE", f"Local generation failed: {str(e)}")
                return {
                    "answer": f"Error generating local answer: {str(e)}",
                    "guardrailed": True,
                    "source_chunks": [],
                    "trace": self.trace
                }

        else:
            self.log_trace("REASON", f"Top score {top_score:.4f} is below 0.5. Falling back to web search grounding.")
            self.log_trace("ACT", f"Executing web search for query: '{condensed_query}'")
            
            web_results = search_ddg(condensed_query, num_results=5)
            self.log_trace("OBSERVE", f"Web search returned {len(web_results)} snippets.")
            
            if not web_results:
                self.log_trace("REASON", "Web search returned zero results. Bypassing and returning error.")
                return {
                    "answer": "I'm sorry, but I could not retrieve web search results to answer your question.",
                    "guardrailed": True,
                    "source_chunks": [],
                    "trace": self.trace
                }
                
            self.log_trace("ACT", "Formulating wide web-grounded answer using LLM.")
            
            web_parts = []
            for i, res in enumerate(web_results):
                web_parts.append(f"Source {i+1}: {res['title']}\nURL: {res['link']}\nSnippet: {res['snippet']}")
            web_context_text = "\n\n".join(web_parts)
            
            prompt = f"""You are a specialized technical assistant answering questions about topics related to Singapore's MAS E-Payments User Protection Guidelines or payment system standards.
You are tasked with providing wide, detailed explanations using the provided web search snippets. You may also refer to the conversation history to maintain context.

Search Results:
{web_context_text}

Conversation History:
{history_text}

User Question: {query}

Rules:
1. Answer the question using the provided web search results. Provide a wide, detailed, and comprehensive explanation.
2. Restrict your answer strictly to details relevant to e-payments, financial institutions (FIs), user protection, unauthorized transactions, or payment systems in Singapore.
3. If the search results do not contain the answer, or if the question is off-topic/unrelated to e-payments or MAS guidelines, reply exactly with: "I'm sorry, I can only answer questions related to MAS E-Payments User Protection Guidelines."
4. You MUST cite your source URLs for any facts you extract in bracketed citations in your text, e.g. [Source: domain.com] or end your answer with a citation list: "Sources: [title](URL)".

Answer:"""
            
            try:
                answer = self._generate_response(prompt)
                
                if "I'm sorry, I can only answer questions related to MAS E-Payments" in answer or "I'm sorry, I can only answer questions related to the E-Payments" in answer or "I'm sorry, I can only answer questions related to e-payments" in answer.lower():
                    self.log_trace("OBSERVE", "LLM determined search results are off-topic or insufficient. Guardrail applied.")
                    return {
                        "answer": "I'm sorry, I can only answer questions related to MAS E-Payments User Protection Guidelines.",
                        "guardrailed": True,
                        "source_chunks": [],
                        "trace": self.trace
                    }
                    
                self.log_trace("OBSERVE", "Search-grounded answer generated successfully with wider details.")
                
                # Format web results to match front-end source chunk structure
                web_source_chunks = []
                for res in web_results:
                    web_source_chunks.append({
                        "text": res["snippet"],
                        "page": 0,
                        "source": res["link"],
                        "distance": 0.0,
                        "similarity": 1.0,
                        "is_web": True
                    })
                    
                self.history.append({"role": "user", "content": query})
                self.history.append({"role": "assistant", "content": answer})
                return {
                    "answer": answer,
                    "guardrailed": False,
                    "source_chunks": web_source_chunks,
                    "trace": self.trace
                }
            except Exception as e:
                self.log_trace("OBSERVE", f"Search grounded generation failed: {str(e)}")
                return {
                    "answer": f"Error generating answer with search grounding: {str(e)}",
                    "guardrailed": True,
                    "source_chunks": [],
                    "trace": self.trace
                }
