import os
import sys
import json
from datasets import Dataset
from dotenv import load_dotenv

# Load env variables
load_dotenv()

# Add parent path if needed
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_engine import RAGEngine
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas import evaluate

class RawGeminiEmbeddings:
    def __init__(self, model_name: str, api_key: str):
        self.model_name = model_name
        self.api_key = api_key

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        if not texts:
            return []
        response = genai.embed_content(
            model=self.model_name,
            content=texts,
            task_type="retrieval_document"
        )
        return response["embedding"]

    def embed_query(self, text: str) -> list[float]:
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        response = genai.embed_content(
            model=self.model_name,
            content=text,
            task_type="retrieval_query"
        )
        return response["embedding"]

def run_ragas_evaluation(progress_callback=None):
    """
    Runs Ragas evaluation on the 10 golden questions.
    progress_callback is a function taking (current_index, total_count)
    """
    # 1. Load golden questions
    if not os.path.exists("golden_set.json"):
        raise FileNotFoundError("golden_set.json not found in the workspace root.")
        
    with open("golden_set.json", "r") as f:
        gold_set = json.load(f)

    # 2. Run our RAGEngine to gather answers and contexts
    engine = RAGEngine()
    
    questions = []
    answers = []
    contexts_list = []
    ground_truths = []
    
    total = len(gold_set)
    for idx, item in enumerate(gold_set):
        if progress_callback:
            progress_callback(idx + 1, total)
            
        q = item["question"]
        gt = item["ground_truth"]
        
        # Query our engine
        # We must clear history to keep evaluation turns isolated and clean
        engine.clear_history()
        res = engine.query(q)
        
        # Extract answer
        ans = res["answer"]
        # Extract context texts
        ctx = [c["text"] for c in res.get("source_chunks", [])]
        
        questions.append(q)
        answers.append(ans)
        contexts_list.append(ctx)
        ground_truths.append(gt)

    # 3. Create Dataset for Ragas
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)

    # 4. Run Ragas evaluate asynchronously inside an event loop
    import asyncio
    from ragas import aevaluate

    async def run_eval_async():
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        # Configure generator/evaluator LLM
        eval_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.0
        )
        ragas_llm = LangchainLLMWrapper(eval_llm)

        # Configure Embeddings model using Raw Gemini SDK directly (avoids LangChain gRPC timeouts)

        with open("config.json", "r") as f:
            config = json.load(f)
        emb_model = config["embedding_model"]
        if not (emb_model.startswith("models/") or "gemini" in emb_model.lower()):
            emb_model = "models/gemini-embedding-2"

        eval_embeddings = RawGeminiEmbeddings(model_name=emb_model, api_key=api_key)
        ragas_embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

        # Configure the metrics with LLM and Embeddings
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        for metric in metrics:
            metric.llm = ragas_llm
            if hasattr(metric, "embeddings"):
                metric.embeddings = ragas_embeddings

        from ragas.run_config import RunConfig
        run_config = RunConfig(
            max_workers=2,
            timeout=120,
            max_retries=10
        )

        return await aevaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            run_config=run_config
        )

    result = asyncio.run(run_eval_async())
    
    # 6. Format and save results
    df = result.to_pandas()
    
    # Calculate average scores from DataFrame
    avg_scores = {}
    for metric_name in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric_name in df.columns:
            import numpy as np
            val = df[metric_name].mean()
            # Handle NaN values
            avg_scores[metric_name] = float(val) if not np.isnan(val) else 0.0
        else:
            avg_scores[metric_name] = 0.0

    questions_breakdown = []
    for i in range(len(df)):
        import numpy as np
        def get_score_val(col, idx):
            if col in df:
                val = df[col].iloc[idx]
                return float(val) if not np.isnan(val) else 0.0
            return 0.0

        questions_breakdown.append({
            "id": i + 1,
            "question": df["user_input"].iloc[i] if "user_input" in df else df["question"].iloc[i],
            "ground_truth": df["reference"].iloc[i] if "reference" in df else df["ground_truth"].iloc[i],
            "contexts": (df["retrieved_contexts"].iloc[i] if "retrieved_contexts" in df else df["contexts"].iloc[i]) if isinstance(df["retrieved_contexts"].iloc[i] if "retrieved_contexts" in df else df["contexts"].iloc[i], list) else list(df["retrieved_contexts"].iloc[i] if "retrieved_contexts" in df else df["contexts"].iloc[i]),
            "answer": df["response"].iloc[i] if "response" in df else df["answer"].iloc[i],
            "scores": {
                "faithfulness": get_score_val("faithfulness", i),
                "answer_relevancy": get_score_val("answer_relevancy", i),
                "context_precision": get_score_val("context_precision", i),
                "context_recall": get_score_val("context_recall", i)
            }
        })
        
    final_output = {
        "scores": avg_scores,
        "questions": questions_breakdown
    }
    
    os.makedirs("scratch", exist_ok=True)
    with open("scratch/eval_results.json", "w") as f:
        json.dump(final_output, f, indent=2)
        
    return final_output

if __name__ == "__main__":
    print("Running test Ragas evaluation...")
    def cb(curr, tot):
        print(f"Progress: {curr}/{tot}")
    res = run_ragas_evaluation(cb)
    print("Scores:")
    print(res["scores"])
