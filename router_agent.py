from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal, Dict, Any
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from sql_agent import run_sql_agent_pipeline
from rag_agent import run_rag_system_pipeline
from failed_query import FailedQueryLogger
from probing_agent import ProbingAgentNode

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("TOGETHER_API_KEY")

class UnifiedState(TypedDict):
    query: str
    route_decision: str
    sql_result: Any
    rag_result: str
    final_result: str
    probing_result: str
    
    # Metadata
    system_used: str
    error_message: str
    success: bool

class QueryRouter:
    def __init__(self, llm):
        self.llm = llm
        self.router_prompt = ChatPromptTemplate.from_template("""
            ## You are a query router that determines whether a user question should be handled by SQL agent, RAG System, or Invalid Input node:
                                                              
            A) **SQL_AGENT:** For questions about structured data, analytics, calculations, aggregations, filtering, or database queries
                                                                
                ### **Below I am giving you SQL Table Column Description, which you can use to decide when to choose SQL agent depending upon user query only**:
                
                -  Fiscal_Week - Fiscal Week values with first 4 digits denoting fiscal year and last 2 digits denoting week number from 1 to 52/53
                -  LOB (Line of Business) - Each of the product areas within ISG and CSG, with values like Dimension, Inspiron, Latitude, Optiplex, Servers, and Precision Workstations, Departmental and Workgroup Servers, Enterprise Servers, and PowerVault storage etc.
                -  SR (Service Request) - Represents No. of Incidents or Cases for a Queue and LOB
                -  Capacity_Code - Unique 4-digit identifier for a queue
                -  Combined_Queue_Name - Textual description or name of the queue
                -  Plan - Column to identify Actuals vs Forecast Plan with values like 'Actual' and corresponding Plan names. If the value is 'Actual' it denotes that the metrics in the subsequent columns are all Actual numbers. If not, the metrics in the subsequent columns represent the target numbers which were set for the particular queue.
                -  ACT (Average Case Time) - The average time in minutes it takes to resolve a SR
                -  Workload - Calculated field in minutes, SR * ACT
                -  ASU (Active Service Unit) - No. of Units in the field still under a warranty contract
                -  ICR (Initial Contact Rate) - A percentage value giving reduction in SRs to be done post ICR adjustment
                -  UCR (Unassisted Case Rate) - A percentage value giving reduction in SRs to be done post UCR adjustment or due to unassisted cases handled by chatbots
                -  SR_Adj - Adjusted No. of SRs post decrease due to ICR / UCR
                -  Workload_Adj - Calculated field in minutes, SR_Adj * ACT
                -  Utilization - Queue-level percentage utilization, decided by Region / Country the queue serves
                -  Weekly working hours - Total FTE hours each agent is supposed to work for a queue in a week
                -  Contacts - The no. of incoming contacts for the queue for different channels like Voice / Chat / Email/ Social Media etc.
                -  AHT (Average Handle Time) - Average Handle Time or AHT is a metric used in contact centres to measures the average duration of one transaction. It usually starts from the customer beginning the interaction and covers hold time, talk time, and any other related tasks during the conversation
                -  SL (Service Level) - Percentage value giving a measure of what percentage of Voice / Chat contacts were handled withing the acceptable time as per targets decided by Service-Level agreement with customer
                -  AUX1_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on IT / Facilities work deliberately chosing  not to accept calls
                -  AUX2_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Break / Personal Work deliberately chosing  not to accept calls
                -  AUX3_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Lunch / Dinner 
                -  AUX4_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent in Meetings deliberately chosing  not to accept calls
                -  AUX5_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent in Trainings / Coaching deliberately chosing  not to accept calls
                -  AUX6_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Case Work deliberately chosing  not to accept calls
                -  AUX7_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Admin / Project Work deliberately chosing  not to accept calls
                -  AUX8_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Alternate Channel (Handling contacts coming from other than the primary channel of the queue) Work deliberately chosing  not to accept calls
                -  AUX9_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Outbound Contacts / Calls
                -  AUX0_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Other Work deliberately chosing  not to accept calls
                -  StaffTime - Total time to be spent by all agents working on the queue in the week, including both Productive and Non-Productive time	
                -  HeadCount - Final no. of agents assigned in the queue
                -  HES/ESG - Filter for business organisation whether HES (High End Storage) or ESG (Enterprise Solutions Group)
                                                              
            
            B) **RAG_SYSTEM:** For questions about a self-help guide / document / presentation / training material related to eWFM, Workforce management, WFO, Bread Supervisor, Segments and segment codes.
                                                              
            C) **INVALID_INPUT:** 
                For queries that are:
                - Completely unrelated to business operations, data analysis, or company processes
                - Personal conversations or casual chat
                - Inappropriate, offensive, or harmful content
                - Gibberish, unclear, or malformed inputs
                - Questions outside the scope of business/organizational context                                                 
                                                              
            ## Examples:
            - "What are the metrics / features which had the most deviation and by how much for Queue  'APJ HES Connectivity' for fiscall weeks 202601 and 202501?" -> SQL_AGENT
            - "Give me the Workload for each LOB (Line of Business) for Queue 'APJ HES Connectivity' for Fiscal_Week 202407?" -> SQL_AGENT
            - "How did the SR (Service Request) and ACT (Average Case Time) change for Queue 'GLOBAL DPD Networker' from Fiscal_Week 202425 and 202403 by LOB" -> SQL_AGENT
            - "How I can submit 'request time off' for all day request" -> RAG_SYSTEM
            - "When is Global Scheduler being decommissioned?" -> RAG_SYSTEM
            - "How to View & Override Waitlisted Requests" -> RAG_SYSTEM
            - "What's the weather like today?" -> INVALID_INPUT
            - "Tell me a joke" -> INVALID_INPUT
            - "How do I cook pasta?" -> INVALID_INPUT
            - "asdfghjkl" -> INVALID_INPUT
            
            ## User Query: {query}
            
            Respond with only: SQL_AGENT, RAG_SYSTEM, or INVALID_INPUT
            """
        )
    
    def route_query(self, query: str) -> Literal["SQL_AGENT", "RAG_SYSTEM", "INVALID_INPUT"]:
        try:
            prompt = self.router_prompt.invoke({"query": query})
            response = self.llm.invoke(prompt).content.strip()
            
            if "SQL_AGENT" in response.upper():
                return "SQL_AGENT"
            
            if "RAG_SYSTEM" in response.upper():
                return "RAG_SYSTEM"
            
            else:
                return "INVALID_INPUT"      
            
        except Exception as e:
            print(f"Router error: {e}")
            return "INVALID_INPUT" 
         

def router_node(state: UnifiedState) -> UnifiedState:
    """Router node that decides which system to use"""
    query = state["query"]
    
    router = QueryRouter(llm)  
    
    route = router.route_query(query)

    print(f"Routing to: {route}")
    print("="*50)
    
    return {
        **state,
        "route_decision": route
    }

def sql_agent_node(state: UnifiedState) -> UnifiedState:
    query = state["probing_result"]
    
    try:
        print(f"Executing SQL Agent for: {query}")
        
        result = run_sql_agent_pipeline(query)
        
        if hasattr(result, 'content'):
            sql_result = result.content
        elif isinstance(result, dict) and 'content' in result:
            sql_result = result['content']
        else:
            sql_result = str(result)
        
        return {
            **state,
            "sql_result": result,
            "final_result": sql_result,
            "system_used": "SQL_AGENT",
            "success": True
        }
        
    except Exception as e:
        error_msg = f"SQL Agent Error: {str(e)}"
        print(error_msg)
        
        return {
            **state,
            "error_message": error_msg,
            "system_used": "SQL_AGENT",
            "success": False
        }
    
def probing_agent_node(state: UnifiedState) -> UnifiedState:
    query = state["query"]
    
    try:
        
        result = ProbingAgentNode.run_probing_node(query)
        
        return {
            **state,
            "probing_result": result
        }
        
    except Exception as e:
        error_msg = f"Probing Agent Error: {str(e)}"
        print(error_msg)
        
        return {
            **state,
            "error_message": error_msg,
            "success": False
        }

def rag_system_node(state: UnifiedState) -> UnifiedState:
    query = state["query"]
    
    try:
        print(f"Executing RAG System for: {query}")
        
        result = run_rag_system_pipeline(query)
        
        rag_result = str(result)
        
        return {
            **state,
            "rag_result": result,
            "final_result": rag_result,
            "system_used": "RAG_SYSTEM",
            "success": True
        }
        
    except Exception as e:
        error_msg = f"RAG System Error: {str(e)}"
        print(error_msg)
        
        return {
            **state,
            "error_message": error_msg,
            "system_used": "RAG_SYSTEM",
            "success": False
        }
    
def invalid_input_node(state: UnifiedState) -> UnifiedState:
    error_msg =  """I'm sorry, but I can only help with business-related queries. Your question appears to be outside my area of expertise.",
Please rephrase your question to focus on business operations, data analysis, or company procedures."""

    return {
        **state,
        "final_result": error_msg,
        "success": False
    }

def error_handler_node(state: UnifiedState) -> UnifiedState:
    error_msg = state["error_message"]
    
    return {
        **state,
        "final_result": f"Error: {error_msg}",
        "success": False
    }

def route_condition(state: UnifiedState) -> Literal["probing_agent", "rag_system", "invalid_input"]:
    route = state["route_decision"]
    if route == "SQL_AGENT":
        return "probing_agent"
    
    if route == "RAG_SYSTEM":
        return "rag_system"
    
    else:
        return "invalid_input"

def check_for_errors(state: UnifiedState) -> Literal["error_handler", "end"]:
    if state.get("error_message"):
        return "error_handler"
    return "end"


class UnifiedQuerySystemLangGraph:
    def __init__(self, llm):
        self.llm = llm
        self.app = self._build_graph()

    
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(UnifiedState)
        
        workflow.add_node("router", router_node)

        workflow.add_node("probing_agent", probing_agent_node)
        workflow.add_node("sql_agent", sql_agent_node)
        workflow.add_node("rag_system", rag_system_node)
        workflow.add_node("invalid_input", invalid_input_node)
        workflow.add_node("error_handler", error_handler_node)
        
        workflow.set_entry_point("router")
        
        workflow.add_conditional_edges(
            "router",
            route_condition,
            {
                "probing_agent": "probing_agent",
                "rag_system": "rag_system",
                "invalid_input": "invalid_input"
            }
        )
        
        workflow.add_conditional_edges(
            "sql_agent",
            check_for_errors,
            {
                "error_handler": "error_handler",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "rag_system", 
            check_for_errors,
            {
                "error_handler": "error_handler",
                "end": END
            }
        )

        workflow.add_edge("probing_agent", "sql_agent")
        workflow.add_edge("error_handler", END)
        workflow.add_edge("invalid_input", END)
        
        return workflow.compile()
    
    def query(self, user_query: str) -> Dict[str, Any]:

        initial_state = {
            "query": user_query,
            "route_decision": "",
            "sql_result": None,
            "rag_result": "",
            "final_result": "",
            "system_used": "",
            "error_message": "",
            "success": False
        }
        
        try:
            result = self.app.invoke(initial_state)
            
            return {
                "query": user_query,
                "answer": result["final_result"],
                "system_used": result["system_used"],
                "success": result["success"],
                "route_decision": result["route_decision"]
            }
        except Exception as e:
            print(f"Workflow execution error: {e}")
            return {
                "query": user_query,
                "answer": f"System error: {str(e)}",
                "system_used": "ERROR",
                "success": False,
                "route_decision": "ERROR"
            }

if __name__ == "__main__":

    logger = FailedQueryLogger()

    llm = ChatOpenAI(
        model_name="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        openai_api_base="https://api.together.xyz/v1",
        temperature=0
    )
    
    unified_system = UnifiedQuerySystemLangGraph(llm)
    
    query = "What was the Actual SR change by week in fiscal quarter 2026Q1"
    
    print(f"\n" + "="*50)
    print(f"Query: {query}")
    print("="*50)
    
    result = unified_system.query(query)

    keywords = [
        "rephrase your question",
        "no results found",
        "outside my area",
        "unable to find"
    ]
    
    # Check and save if it's a failed query
    was_failure = logger.check_and_save_query(
        user_query=query,
        system_response=result['answer'],
        failure_keywords=keywords
    )
    
    if was_failure:
        print("🔴 Query failed and has been logged to database")
    else:
        print("✅ Query processed successfully")

    
    print("="*50)
    print(f"Success: {result['success']}")
    print(f"Answer: {result['answer']}") 

