import os
import json
import uvicorn
import threading
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Load env variables
load_dotenv()

try:
    from rag_engine import RAGEngine
except ImportError:
    RAGEngine = None

app = FastAPI(title="MAS E-Payments User Protection Guidelines Hub")
engine = None

def get_engine():
    global engine
    if engine is None:
        if RAGEngine is None:
            raise RuntimeError("RAGEngine could not be loaded.")
        engine = RAGEngine()
    return engine

class QueryRequest(BaseModel):
    query: str

class ConfigUpdateRequest(BaseModel):
    embedding_model: str
    generation_model: str
    distance_threshold: float

@app.get("/api/status")
def get_status():
    try:
        eng = get_engine()
        eng.load_config()
        
        pdf_files = [
            "E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf"
        ]
        
        documents_status = []
        for pdf in pdf_files:
            ingested = eng.check_file_ingested(pdf)
            documents_status.append({
                "filename": pdf,
                "ingested": ingested
            })
            
        return {
            "status": "ready" if eng.is_ingested() else "not_ingested",
            "has_api_key": bool(os.getenv("GEMINI_API_KEY")),
            "has_cohere_key": bool(os.getenv("COHERE_API_KEY")),
            "config": eng.config,
            "documents": documents_status
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "has_api_key": bool(os.getenv("GEMINI_API_KEY")),
            "has_cohere_key": bool(os.getenv("COHERE_API_KEY")),
            "documents": []
        }

@app.get("/api/config")
def get_config():
    try:
        with open("config.json", "r") as f:
            config_data = json.load(f)
        return config_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read config: {str(e)}")

@app.post("/api/config")
def update_config(req: ConfigUpdateRequest):
    try:
        with open("config.json", "r") as f:
            config_data = json.load(f)
        
        emb_options = [opt["value"] for opt in config_data.get("embedding_model_options", [])]
        gen_options = [opt["value"] for opt in config_data.get("generation_model_options", [])]
        
        if req.embedding_model not in emb_options:
            raise HTTPException(status_code=400, detail=f"Invalid embedding model '{req.embedding_model}'")
        if req.generation_model not in gen_options:
            raise HTTPException(status_code=400, detail=f"Invalid generation model '{req.generation_model}'")
            
        config_data["embedding_model"] = req.embedding_model
        config_data["generation_model"] = req.generation_model
        
        if req.generation_model.startswith("models/") or "gemini" in req.generation_model.lower():
            config_data["classification_model"] = "gemini-2.5-flash"
        else:
            config_data["classification_model"] = req.generation_model
            
        config_data["distance_threshold"] = req.distance_threshold
        
        with open("config.json", "w") as f:
            json.dump(config_data, f, indent=2)
            
        eng = get_engine()
        eng.load_config()
        
        return {"status": "success", "config": config_data}
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update config: {str(e)}")

@app.post("/api/clear_history")
def clear_history():
    try:
        eng = get_engine()
        eng.clear_history()
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Evaluation State & Endpoints
eval_state = {
    "status": "idle",
    "current_question": 0,
    "total_questions": 10,
    "error": None,
    "results": None
}

def background_evaluation():
    global eval_state
    try:
        from evaluator import run_ragas_evaluation
        
        def progress_cb(curr, tot):
            global eval_state
            eval_state["current_question"] = curr
            eval_state["total_questions"] = tot
            
        results = run_ragas_evaluation(progress_callback=progress_cb)
        
        eval_state["status"] = "completed"
        eval_state["results"] = results
    except Exception as e:
        eval_state["status"] = "failed"
        eval_state["error"] = str(e)

@app.post("/api/evaluate/run")
def run_evaluation():
    global eval_state
    if eval_state["status"] == "running":
        return {"status": "already_running"}
        
    eval_state["status"] = "running"
    eval_state["current_question"] = 0
    eval_state["total_questions"] = 10
    eval_state["error"] = None
    eval_state["results"] = None
    
    t = threading.Thread(target=background_evaluation)
    t.start()
    return {"status": "started"}

@app.get("/api/evaluate/status")
def get_evaluation_status():
    global eval_state
    if eval_state["status"] in ["idle", "completed"]:
        try:
            if os.path.exists("scratch/eval_results.json"):
                with open("scratch/eval_results.json", "r") as f:
                    eval_state["results"] = json.load(f)
                eval_state["status"] = "completed"
        except Exception:
            pass
    return eval_state

@app.post("/api/query")
def query_rag(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        eng = get_engine()
        result = eng.query(req.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ingest")
def trigger_ingest():
    try:
        from ingest import ingest_pdf_files
        with open("config.json", "r") as f:
            cfg = json.load(f)
        
        pdf_files = [
            "docs/E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf"
        ]
        
        # Check files exist
        for pdf in pdf_files:
            if not os.path.exists(pdf):
                raise HTTPException(status_code=404, detail=f"Required PDF file not found at: {pdf}")
            
        ingest_pdf_files(pdf_files, cfg["chroma_db_dir"], cfg["embedding_model"])
        
        eng = get_engine()
        eng.load_config()
        
        return {"status": "success", "message": "All document files ingested successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)

static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
