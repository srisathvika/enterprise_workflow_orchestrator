from collections import Counter
import pandas as pd
from typing import TypedDict
from langgraph.graph import StateGraph, END
from .llm import understand, plan
from .model import train_and_evaluate_random_forest
class State(TypedDict,total=False):
    request:str; train:list; test:list; understanding:dict; risk:dict; capacity:dict; plan:str; supervisor:dict

def a1(s): return {'understanding':understand(s['request'])}
def a2(s):
    try: return {'risk':train_and_evaluate_random_forest(pd.DataFrame(s['train']),pd.DataFrame(s['test']))}
    except Exception as e: return {'risk':{'mode':'training/evaluation error','error':str(e),'risk_level':'Unknown'}}
def a3(s):
    df=pd.DataFrame(s['train']); col=next((c for c in ['assignee','assignee_name','owner','developer'] if c in df.columns),None)
    if not col: return {'capacity':{'message':'No assignee field found; capacity analysis unavailable in this dataset view.'}}
    counts=Counter(df[col].fillna('Unassigned').astype(str))
    return {'capacity':{'assignee_column':col,'top_workloads':[{'assignee':k,'records':v} for k,v in counts.most_common(5)],'caution':'Record count is only a workload proxy.'}}
def a4(s): return {'plan':plan(str({'request':s['request'],'risk':s.get('risk'),'capacity':s.get('capacity')}))}
def a5(s): return {'supervisor':{'status':'Pending human approval','approval_required':True,'note':'No real enterprise action is executed by this coursework prototype.'}}
def run(request,tr,te):
    g=StateGraph(State)
    for n,f in [('understanding',a1),('risk',a2),('capacity',a3),('planning',a4),('supervisor',a5)]:g.add_node(n,f)
    g.set_entry_point('understanding');g.add_edge('understanding','risk');g.add_edge('risk','capacity');g.add_edge('capacity','planning');g.add_edge('planning','supervisor');g.add_edge('supervisor',END)
    return g.compile().invoke({'request':request,'train':tr.to_dict('records'),'test':te.to_dict('records')})
