from langchain_community.utilities.sql_database import SQLDatabase
from langchain_core.tools import BaseTool
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
import json, re, os
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

os.environ["OPENAI_API_KEY"] = os.getenv("TOGETHER_API_KEY")

llm = ChatOpenAI(
    model_name="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    openai_api_base="https://api.together.xyz/v1",
    temperature=0,
    top_p= 1.0
)

class QueryAssessment(Enum):
    EXECUTABLE = "executable"
    NEEDS_CLARIFICATION = "needs_clarification"
    IMPOSSIBLE = "impossible"

@dataclass
class QueryAnalysis:
    assessment: QueryAssessment
    missing_information: List[str]
    suggested_clarifications: List[str]
    completed_query: Optional[str] = None

@dataclass
class ClarificationRequest:
    question: str
    context: Optional[str] = None
    suggested_answers: List[str] = field(default_factory=list)
    required: bool = True


class QueryAnalysisError(Exception):
    pass

class ProbingAgentNode(BaseTool):
    name: str = "probing_agent"
    description: str = "Analyzes a user query against database context and asks probing questions if query is incomplete."

    llm_chain: Any = None
    db: SQLDatabase = None
    db_context: str = ""
    max_clarification_rounds: int = 3

    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, llm_chain, db: SQLDatabase, max_clarification_rounds: int = 3, **kwargs):
        super().__init__(
            llm_chain=llm_chain,
            db=db,
            max_clarification_rounds=max_clarification_rounds,
            db_context="",  
            **kwargs
        )
        self.db_context = self.db.get_context()

    def _call_llm_judge(self, user_query: str) -> QueryAnalysis:

        # history_context = ""
        # if conversation_history:
        #     history_context = f"\n\nCONVERSATION HISTORY:\n" + "\n".join(conversation_history)

        prompt = f"""
        You are a database query analyst. Your job is to determine if a user's natural language query can be executed against the given database schema, and if not, what clarifications are needed.

        DATABASE SCHEMA:
        {self.db_context}

        USER QUERY: "{user_query}"

        Analyze the query and provide your assessment in the following JSON format:
        {{
            "assessment": "executable|needs_clarification|impossible",
            "missing_information": ["list missing pieces"],
            "suggested_clarifications": ["list of clarifying questions"],
            "completed_query": "filled-in query if possible, else null"
        }}

        **ASSESSMENT CRITERIA:**
        - "executable": Query has all necessary information to generate SQL
        - "needs_clarification": Query intent is clear but missing required filters/parameters
        - "impossible": Cannot be answered with available database tables/columns

        **IMPORTANT RULES:**
        1. For queries involving counts, totals, or other aggregations, ensure that the required grouping dimensions (e.g., LOB, Queue, Fiscal Week, or Plan) are specified.
        2. If a query mentions metrics that exist in multiple contexts, clarification is needed
        3. Consider business logic - some combinations might not make sense
        4. Be specific about what information is missing

        **Examples:**
        - "What is headcount" → needs_clarification (For which LOB? or which queue? or which Plan?)
        - "What is workload for fiscal week 202501" → needs_clarification (For which LOB? or which queue? or which Plan?)
        - "Give me the Workload for each LOB for Queue "APJ HES Connectivity" for Fiscal_Week 202601?" → executable (has all needed info)  
        - "What was the SR, ACT and Workload for Queue 'GLOBAL HES Vplex' in Fiscal_Week 202504?" → executable (has all needed info)
        - "What are the metrics / features which had the most deviation and by how much for Queue 'GLOBAL HES Vplex' for fiscal weeks 202601 and 202501 by LOB?" → executable (has all needed info)
        - "Show me SR by unicorn status" → impossible (unicorn status not in schema)
        """

        llm_output = self.llm_chain.invoke({"prompt": prompt})
            
        if hasattr(llm_output, "content"):
            response_text = llm_output.content
        else:
            response_text = str(llm_output)

        match = re.search(r"```json\s*(\{.*\})\s*```", response_text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            match = re.search(r"(\{.*\})", response_text, re.DOTALL)
            if match:
                json_str = match.group(1)
            else:
                raise ValueError("No JSON found in LLM output")  
        
        data = json.loads(json_str)

        return QueryAnalysis(
            assessment=QueryAssessment(data["assessment"]),
            missing_information=data.get("missing_information", []),
            suggested_clarifications=data.get("suggested_clarifications", []),
            completed_query=data.get("completed_query")
        )

    def create_clarification_request(self, analysis: QueryAnalysis) -> ClarificationRequest:
        """
        Create a user-friendly clarification request.
        
        Args:
            analysis: Query analysis result
            
        Returns:
            ClarificationRequest object
        """
        if not analysis.suggested_clarifications:
            raise QueryAnalysisError("No clarifications available")
            
        primary_question = analysis.suggested_clarifications[0]
        
        return ClarificationRequest(
            question=primary_question,
            context=None,
            required=True
        )

    def _run(self, query: str, **kwargs) -> Union[str, Dict[str, Any]]:
        # conversation_history = kwargs.get("conversation_history", [])

        analysis = self._call_llm_judge(query)

        if analysis.assessment == QueryAssessment.IMPOSSIBLE:
            output = {
                "action": "IMPOSSIBLE_QUERY",
                "message": "This query cannot be answered with the available data.",
                "missing_info": analysis.missing_information
            }

        elif analysis.assessment == QueryAssessment.NEEDS_CLARIFICATION:
            clarification_request = self.create_clarification_request(analysis)
            output = {
                "action": "ASK_USER",
                "question": clarification_request.question,
                "context": clarification_request.context,
                "missing_information": analysis.missing_information
            }

        else:  
            output = {
                "action": "EXECUTE",
                "query": analysis.completed_query or query
            }

        if output.get("action") == "ASK_USER":
            question = output.get("question", "")
            
            print(f"Question: {question}")
            user_answer = input("Your answer: ") 
            
            qa_pair = f"Question: {question}\nAnswer: {user_answer}"
            
            final_prompt = f"""
            Based on the original user question and the clarification provided, generate a single, complete user question.
            
            ORIGINAL USER QUESTION: {query}
            
            CLARIFICATION:
            {qa_pair}
            
            Generate a final single user question that incorporates all the information:
            """
            
            llm_output = self.llm_chain.invoke({"prompt": final_prompt})
            
            if hasattr(llm_output, "content"):
                final_question = llm_output.content.strip()
            else:
                final_question = str(llm_output).strip()
            
            return final_question
        
        elif output.get("action") == "EXECUTE":
            return output.get("query", "")
        
        else:
            return output.get("message", "Unable to process the query")
        
    def run_probing_node(user_question:str):

        prompt_template = PromptTemplate(
            input_variables=["prompt"],
            template="{prompt}"
        )

        llm_chain = prompt_template | llm

        db = SQLDatabase.from_uri("sqlite:///olivia_data_2.db")

        probing_node = ProbingAgentNode(llm_chain=llm_chain, db=db)

        run_output = probing_node._run(user_question)

        return run_output