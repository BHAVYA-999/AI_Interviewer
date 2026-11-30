import chromadb
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from agent_cdb_2 import InterviewContext, TurnEvaluation

# 1. Initialize Persistent ChromaDB
client = chromadb.PersistentClient(path="./chroma_interview_sessions")
collection = client.get_or_create_collection("active_sessions")

def save_session(session_id: str, context: InterviewContext, history: list, evals: list):
    """Serializes the current state and upserts it into ChromaDB."""
    
    # Convert LangChain messages to a standard dict
    hist_json = [{"type": type(m).__name__, "content": m.content} for m in history]
    
    # Convert Pydantic evaluations to dict
    evals_json = [e.model_dump() for e in evals]
    
    # Combine everything into one massive JSON document
    data = {
        "context": context.model_dump() if context else None,
        "history": hist_json,
        "evals": evals_json
    }
    
    # Upsert into ChromaDB (Creates if new, updates if existing)
    collection.upsert(
        ids=[session_id], 
        documents=[json.dumps(data)],
        metadatas=[{"status": "active"}]
    )

def load_session(session_id: str):
    """Retrieves and deserializes the session state from ChromaDB."""
    res = collection.get(ids=[session_id])
    
    # If session doesn't exist yet, return empty defaults
    if not res['documents']: 
        return None, [], []
        
    data = json.loads(res['documents'][0])

    # 1. Rebuild Context
    context = InterviewContext(**data['context']) if data['context'] else None
    
    # 2. Rebuild LangChain History
    history = []
    for m in data['history']:
        if m['type'] == 'SystemMessage': history.append(SystemMessage(content=m['content']))
        elif m['type'] == 'HumanMessage': history.append(HumanMessage(content=m['content']))
        elif m['type'] == 'AIMessage': history.append(AIMessage(content=m['content']))

    # 3. Rebuild Evaluations
    evals = [TurnEvaluation(**e) for e in data['evals']]
    
    return context, history, evals