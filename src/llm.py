import ollama
from .config import OLLAMA_MODEL, OLLAMA_HOST

def ask(system,prompt):
    try:
        c=ollama.Client(host=OLLAMA_HOST)
        r=c.chat(model=OLLAMA_MODEL,messages=[{'role':'system','content':system},{'role':'user','content':prompt}],options={'temperature':0.2})
        return r['message']['content']
    except Exception: return None

def understand(text):
    ans=ask('Extract the goal, urgency and requested analysis from this enterprise request. Be concise.',text)
    return {'interpretation':ans or text,'llm_used':bool(ans)}

def plan(context):
    return ask('You are a cautious enterprise project operations assistant. Give a short action plan. Never claim to have executed actions.',context) or '1. Review the highest-risk issues.\n2. Confirm team capacity.\n3. Agree any reassignment with the team lead.\n4. Update the tracker only after human approval. (Local LLM unavailable; fallback plan.)'
