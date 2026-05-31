import os
import sys
import json
from dotenv import load_dotenv

# Load env variables
load_dotenv()

def test_rag_system():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY not found in environment or .env file.")
        print("Please export GEMINI_API_KEY='your-key' or add it to a .env file and run again.")
        sys.exit(1)
        
    print("Initializing RAGEngine...")
    try:
        from rag_engine import RAGEngine
        engine = RAGEngine()
    except Exception as e:
        print(f"❌ Failed to load or initialize RAGEngine: {e}")
        sys.exit(1)
        
    if not engine.is_ingested():
        print("⚠️ Database has not been ingested yet. Attempting auto-ingestion...")
        try:
            from ingest import ingest_pdf_files
            with open("config.json", "r") as f:
                cfg = json.load(f)
            pdf_path = "docs/E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf"
            if not os.path.exists(pdf_path):
                print(f"❌ PDF guide not found at {pdf_path}")
                sys.exit(1)
            ingest_pdf_files([pdf_path], cfg["chroma_db_dir"])
        except Exception as e:
            print(f"❌ Auto-ingestion failed: {e}")
            sys.exit(1)
            
    print("\n--- Starting Tests ---")
    
    # Test case 1: Greetings
    print("\n[Test 1] Greeting check...")
    res = engine.query("Hello!")
    print(f"Query: Hello!")
    print(f"Answer: {res['answer']}")
    print(f"Guardrailed: {res['guardrailed']}")
    assert not res['guardrailed'], "Greeting should not trigger guardrail block"
    assert "Hello" in res['answer'], "Greeting response should say hello"
    print("✅ Test 1 Passed!")

    # Test case 2: On-topic query
    print("\n[Test 2] On-topic query check...")
    query = "What is the minimum cooling-off period required when a digital security token is activated?"
    res = engine.query(query)
    print(f"Query: {query}")
    print(f"Answer: {res['answer']}")
    print(f"Guardrailed: {res['guardrailed']}")
    print(f"Sources count: {len(res['source_chunks'])}")
    assert not res['guardrailed'], "On-topic query should not be guardrailed"
    assert len(res['source_chunks']) > 0, "Should retrieve source chunks"
    print("✅ Test 2 Passed!")

    # Test case 3: Off-topic query (General Knowledge)
    print("\n[Test 3] Off-topic query check (General Knowledge)...")
    query = "What is the capital of Japan?"
    res = engine.query(query)
    print(f"Query: {query}")
    print(f"Answer: {res['answer']}")
    print(f"Guardrailed: {res['guardrailed']}")
    assert res['guardrailed'], "Off-topic query should trigger guardrail"
    assert "only answer questions related to the E-Payments" in res['answer'] or "only answer questions related to MAS E-Payments" in res['answer'], "Should return off-topic fallback response"
    print("✅ Test 3 Passed!")

    # Test case 4: Off-topic query (Coding request)
    print("\n[Test 4] Off-topic query check (Coding request)...")
    query = "Write a python function to find a prime number."
    res = engine.query(query)
    print(f"Query: {query}")
    print(f"Answer: {res['answer']}")
    print(f"Guardrailed: {res['guardrailed']}")
    assert res['guardrailed'], "Coding request query should trigger guardrail"
    assert "only answer questions related to the E-Payments" in res['answer'] or "only answer questions related to MAS E-Payments" in res['answer'], "Should return off-topic fallback response"
    print("✅ Test 4 Passed!")

    print("\n🎉 All automated tests completed successfully!")

if __name__ == "__main__":
    test_rag_system()
