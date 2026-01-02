from typing import Literal, Any
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_openai import ChatOpenAI
from langchain_community.utilities.sql_database import SQLDatabase
from dotenv import load_dotenv
import os, json, logging
from langchain.tools import BaseTool
from sqlalchemy import text
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool, InfoSQLDatabaseTool, ListSQLDatabaseTool

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("TOGETHER_API_KEY")

llm = ChatOpenAI(
    model_name="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    openai_api_base="https://api.together.xyz/v1",
    temperature=0,
    top_p= 1.0
)

db = SQLDatabase.from_uri("sqlite:///olivia_data_2.db")

toolkit = SQLDatabaseToolkit(db=db, llm=llm)

tools = toolkit.get_tools()

get_schema_tool = next(tool for tool in tools if isinstance(tool, InfoSQLDatabaseTool))

run_query_tool = next(tool for tool in tools if isinstance(tool, QuerySQLDatabaseTool))

# class EnhancedQuerySQLDatabaseTool(BaseTool):
#     name: str = "sql_db_query"
#     description : str = """Run SQL queries and return results with column names"""

#     original_tool: Any = None
#     db: Any = None
    
#     def __init__(self, original_tool: QuerySQLDatabaseTool):
#         super().__init__(
#         original_tool = original_tool,
#         db = original_tool.db
#         )
    
#     def _run(self, query: str) -> str:
#         try:
#             with self.db._engine.connect() as conn:
#                 result = conn.execute(text(query))

#                 column_names = list(result.keys())

#                 rows = result.fetchall()

#                 result_str = f"Column Names: {column_names}\n"
#                 result_str += f"Data: {[tuple(row) for row in rows]}\n"
#                 result_str += f"Row Count: {len(rows)}"
                
#                 return result_str
            
#         except Exception as e:
#             error_message = f"QUERY EXECUTION FAILED!\n"
#             error_message += f"Error: {str(e)}\n"
#             error_message += f"Rewrite the SQL query to fix the issues and execute the corrected query\n"
#             error_message += f"Failed Query: {query}\n\n"
            
#             return error_message
        
#     async def _arun(self, query: str) -> str:
#           return self._run(query)



logger = logging.getLogger(__name__)

class QueryExecutionResult:
    """Container for query execution results"""
    def __init__(self, success: bool, data: str = "", error: str = "", query: str = "", attempt: int = 1):
        self.success = success
        self.data = data
        self.error = error
        self.query = query
        self.attempt = attempt

class EnhancedQuerySQLDatabaseTool(BaseTool):
    """Enhanced SQL query tool with automatic error fixing"""
    
    name: str = "sql_db_query"
    description: str = """Run SQL queries and return results with column names. Automatically fixes syntax errors."""
    
    original_tool: Any = None
    db: Any = None
    llm: Any = None
    max_fix_attempts: int = 3

    def __init__(self, original_tool: QuerySQLDatabaseTool, llm, max_fix_attempts: int = 3):
        super().__init__()
        self.original_tool = original_tool
        self.db = original_tool.db
        self.llm = llm
        self.max_fix_attempts = max_fix_attempts
    
    def _execute_query(self, query: str) -> QueryExecutionResult:
        """Execute a single query and return structured result"""
        try:
            logger.info(f"Executing query: {query[:100]}...")
            
            with self.db._engine.connect() as conn:
                result = conn.execute(text(query))
                column_names = list(result.keys())
                rows = result.fetchall()
                
                result_str = f"Column Names: {column_names}\n"
                result_str += f"Data: {[tuple(row) for row in rows]}\n"
                result_str += f"Row Count: {len(rows)}"
                
                logger.info(f"Query executed successfully, returned {len(rows)} rows")
                return QueryExecutionResult(success=True, data=result_str, query=query)
                
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Query execution failed: {error_msg}")
            return QueryExecutionResult(success=False, error=error_msg, query=query)
    
    def _fix_query_with_llm(self, failed_query: str, error_message: str, attempt: int) -> str:
        """Use LLM to fix the failed query"""
        fix_query_prompt = f"""
        The following SQL query failed with an error. Please analyze the error and rewrite the query to fix the issue.
        
        Failed Query:
        {failed_query}
        
        Error Message:
        {error_message}
        
        Common SQL issues to check:
        - Column names might be misspelled or don't exist
        - Table names might be incorrect
        - Data type mismatches in WHERE clauses
        - Missing quotes around string literals
        - Incorrect aggregate function usage
        - Wrong GROUP BY clauses
        - Syntax errors (missing commas, parentheses, etc.)
        
        Please provide ONLY the corrected SQL query without any explanation.
        Make sure the query is syntactically correct and uses valid column/table names.
        
        Attempt #{attempt} of {self.max_fix_attempts}
        """
        
        try:
            messages = [
                SystemMessage(content="You are an expert SQL developer. Fix the broken SQL query."),
                HumanMessage(content=fix_query_prompt)
            ]
            
            response = self.llm.invoke(messages)
            fixed_query = response.content.strip()
            
            # remove markdown code blocks if present
            if fixed_query.startswith("```sql"):
                fixed_query = fixed_query.replace("```sql", "").replace("```", "").strip()
            elif fixed_query.startswith("```"):
                fixed_query = fixed_query.replace("```", "").strip()
            
            logger.info(f"LLM generated fixed query (attempt {attempt}): {fixed_query[:100]}...")
            return fixed_query
            
        except Exception as e:
            logger.error(f"Failed to generate fixed query: {str(e)}")
            raise Exception(f"LLM query fixing failed: {str(e)}")
    
    def _run(self, query: str) -> str:
        """Execute query with automatic error fixing"""
        current_query = query.strip()
        
        for attempt in range(1, self.max_fix_attempts + 1):
            logger.info(f"Query execution attempt {attempt}/{self.max_fix_attempts}")
            
            result = self._execute_query(current_query)
            
            if result.success:
                success_message = result.data
                if attempt > 1:
                    success_message += f"\n\n(Query was automatically fixed after {attempt-1} attempts)"
                return success_message
            
            # Query failed
            if attempt == self.max_fix_attempts:
                final_error = f"QUERY EXECUTION FAILED AFTER {self.max_fix_attempts} ATTEMPTS!\n\n"
                final_error += f"Final Error: {result.error}\n"
                final_error += f"Final Query: {current_query}\n"
                final_error += f"Original Query: {query}\n\n"
                final_error += "Unable to automatically fix the query. Please review the schema and modify your request."
                return final_error
            
            try:
                logger.warning(f"Attempt {attempt} failed: {result.error}")
                logger.info("Attempting to fix query with LLM...")
                
                current_query = self._fix_query_with_llm(
                    current_query, 
                    result.error, 
                    attempt + 1
                )
                
            except Exception as fix_error:
                error_message = f"QUERY EXECUTION AND AUTO-FIX FAILED!\n\n"
                error_message += f"Original Query: {query}\n"
                error_message += f"Execution Error: {result.error}\n"
                error_message += f"Auto-fix Error: {str(fix_error)}\n\n"
                error_message += "Please review your query and try again."
                return error_message
        
        return "Unexpected error in query execution pipeline"
    
    async def _arun(self, query: str) -> str:
        return self._run(query)
    
enhanced_tool = EnhancedQuerySQLDatabaseTool(run_query_tool, llm= llm, max_fix_attempts=3)
run_query_node = ToolNode([enhanced_tool], name="run_query")


def list_tables(state: MessagesState):
    tool_call = {
        "name": "sql_db_list_tables",
        "args": {},
        "id": "abc123",
        "type": "tool_call",
    }
    tool_call_message = AIMessage(content="", tool_calls=[tool_call])

    list_tables_tool = next(tool for tool in tools if isinstance(tool, ListSQLDatabaseTool))
    tool_message = list_tables_tool.invoke(tool_call)
    response = AIMessage(f"Available tables: {tool_message.content}")

    return {"messages": [tool_call_message, tool_message, response]}


def call_get_schema(state: MessagesState):

    tool_call = {
        "name": "sql_db_schema",
        "args": {"table_names": "olivia_table"},
        "id": "abc123",
        "type": "tool_call",
    }

    tool_call_message = AIMessage(content="", tool_calls=[tool_call])

    tool_message = get_schema_tool.invoke(tool_call)

    response = AIMessage(f"Schema for Required table: {tool_message.content}")

    return {"messages": [tool_call_message, tool_message, response]}


desc = """
        Fiscal_Week - Fiscal Week values with first 4 digits denoting fiscal year and last 2 digits denoting week number from 1 to 52/53
        LOB (Line of Business) - Each of the product areas within ISG and CSG, with values like Dimension, Inspiron, Latitude, Optiplex, Servers, and Precision Workstations, Departmental and Workgroup Servers, Enterprise Servers, and PowerVault storage etc.
        SR (Service Request) - Represents No. of Incidents or Cases for a Queue and LOB
        Capacity_Code - Unique 4-digit identifier for a queue
        Combined_Queue_Name - Textual description or name of the queue
        Plan - Column to identify Actuals vs Forecast Plan with values like 'Actual' and corresponding Plan names. If the value is 'Actual' it denotes that the metrics in the subsequent columns are all Actual numbers. If not, the metrics in the subsequent columns represent the target numbers which were set for the particular queue.
        ACT (Average Case Time) - The average time in minutes it takes to resolve a SR
        Workload - Calculated field in minutes, SR * ACT
        ASU (Active Service Unit) - No. of Units in the field still under a warranty contract
        ICR (Initial Contact Rate) - A percentage value giving reduction in SRs to be done post ICR adjustment
        UCR (Unassisted Case Rate) - A percentage value giving reduction in SRs to be done post UCR adjustment or due to unassisted cases handled by chatbots
        SR_Adj - Adjusted No. of SRs post decrease due to ICR / UCR
        Workload_Adj - Calculated field in minutes, SR_Adj * ACT
        Utilization - Queue-level percentage utilization, decided by Region / Country the queue serves
        Weekly working hours - Total FTE hours each agent is supposed to work for a queue in a week
        Contacts - The no. of incoming contacts for the queue for different channels like Voice / Chat / Email/ Social Media etc.
        AHT (Average Handle Time) - Average Handle Time or AHT is a metric used in contact centres to measures the average duration of one transaction. It usually starts from the customer beginning the interaction and covers hold time, talk time, and any other related tasks during the conversation
        SL (Service Level) - Percentage value giving a measure of what percentage of Voice / Chat contacts were handled withing the acceptable time as per targets decided by Service-Level agreement with customer
        AUX1_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on IT / Facilities work deliberately chosing  not to accept calls
        AUX2_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Break / Personal Work deliberately chosing  not to accept calls
        AUX3_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Lunch / Dinner 
        AUX4_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent in Meetings deliberately chosing  not to accept calls
        AUX5_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent in Trainings / Coaching deliberately chosing  not to accept calls
        AUX6_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Case Work deliberately chosing  not to accept calls
        AUX7_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Admin / Project Work deliberately chosing  not to accept calls
        AUX8_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Alternate Channel (Handling contacts coming from other than the primary channel of the queue) Work deliberately chosing  not to accept calls
        AUX9_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Outbound Contacts / Calls
        AUX0_Pct - Auxiliary Code or Reason Code to track percentage of time agent spent on Other Work deliberately chosing  not to accept calls
        StaffTime - Total time to be spent by all agents working on the queue in the week, including both Productive and Non-Productive time	
        HeadCount - Final no. of agents assigned in the queue
        HES/ESG - Filter for business organisation whether HES (High End Storage) or ESG (Enterprise Solutions Group)

    """



def generate_query(state: MessagesState):

    generate_query_system_prompt = """
        You are an Expert SQLite agent designed to interact with a SQLite database.  
        Given an input question, create a syntactically correct {dialect} query to run,  
        then look at the results of the query and return the answer based on user input which is: {user_input} 

        **Database Table Context is:** {context} 

        IMPORTANT TABLE COLUMNS INFORMATION: {data_info} 

        **STRICTLY FOLLOW BELOW While creating the query:**

        → Filter the data based on the specified queue(s), fiscal weeks, and plan types 
        → Group By the results by all relevant categorical columns mentioned in the question (e.g., `Fiscal_Week`, `Combined_Queue_Name`, `LOB`, `Plan`)

        → Apply following MANDATORY AGGREGATION RULES - NEVER DEVIATE:
            - For column `ACT` do: 
                Calculate a weighted mean using `SR` as the weight, which is similar to following sql formula:
                ```sql
                = SUM(ACT * SR) / NULLIF(SUM(SR), 0) AS weighted_avg
                ```

            - For columns such as `AHT`, `SL`, `AUX0` to `AUX9` do: 
                Calculate weighted averages using `Contacts` as the weight, which is similar to following sql formula:  
                ```sql
                = SUM(Column * Contacts) / NULLIF(SUM(Contacts), 0) AS weighted_avg
                ```

            - For Columns: `Utilization`, `Weekly working hours`, `HeadCount` → use simple average (`AVG` in SQL)

            - For Columns: `SR`, `ASU`, `ICR`, `Workload`, `UCR`, `SR_Adj`, `Workload_Adj`, `Contacts`, `AHT`, `StaffTime`, `HES/ESG` → use simple summation (`SUM` in SQL)

        → Ensure that comparison logic (e.g., between weeks or plans) is reflected in the result to identify absolute or percentage deviations.

        → The `Plan` column contains values where the first value is 'Actual', indicating the current data snapshot, and the remaining values are datetime strings like 'Dec 16 2024 5:40AM', 'Mar 14 2025 7:50AM', etc.

        -> If user asking most recent plan then you should not use "Plan != 'Actual'" directly, get most recent plan value by doing descending of Plan column and taking the correct value and do group by by plan

        → Infer grouping and aggregation needs from the intent of the question, even if not explicitly stated.

        → You may order the results by deviation (absolute or percentage) to show the most significant changes first.

        → Never use `SELECT *`; only include the necessary columns based on the question.

        → DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP, etc.) to the database.

        Fiscal Quarter Mapping Example:
        - 2026Q1 → 2026W01 to 2026W13  
        - 2026Q2 → 2026W14 to 2026W26  
        (Apply appropriate mapping if quarter keywords like '2026Q1' are mentioned.)

        FINAL REMINDER: Follow every rule above exactly. Your response will be evaluated based on strict adherence to these specifications.
        """.format(
                dialect=db.dialect,
                context = db.get_table_info_no_throw(["olivia_table"]),
                user_input= next((msg["content"] for msg in state["messages"] if msg.get("role") == "user"), ""),
                data_info= desc
            )

    system_message = {
        "role": "system",
        "content": generate_query_system_prompt,
    }

    # Convert messages to LangChain message objects
    messages = [convert_dict_to_message(system_message)] + [
        convert_dict_to_message(m) if isinstance(m, dict) else m
        for m in state["messages"]
    ]

    # llm_with_tools = llm.bind_tools([run_query_tool], tool_choice="run_query")
    llm_with_tools = llm.bind_tools([run_query_tool])

    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}


check_query_system_prompt = """
    You are a SQLite expert with a strong attention to detail.
    Double check the {dialect} query for common mistakes, including:
    - Using NOT IN with NULL values
    - Using UNION when UNION ALL should have been used
    - Using BETWEEN for exclusive ranges
    - Data type mismatch in predicates
    - Properly quoting identifiers
    - Using the correct number of arguments for functions
    - Casting to the correct data type
    - Using the proper columns for joins

    If there are any of the above mistakes, rewrite the query. If there are no mistakes,
    just reproduce the original query.

    You will call the appropriate tool to execute the query after running this check.
    """.format(dialect=db.dialect)


def check_query(state: MessagesState):
    system_message = {
        "role": "system",
        "content": check_query_system_prompt,
    }

    tool_call = state["messages"][-1].tool_calls[0]
    user_message = {"role": "user", "content": tool_call["args"]["query"]}
    # llm_with_tools = llm.bind_tools([run_query_tool], tool_choice="any")

    llm_with_tools = llm.bind_tools([run_query_tool])
    response = llm_with_tools.invoke([system_message, user_message])
    response.id = state["messages"][-1].id

    return {"messages": [response]}


def should_continue(state: MessagesState) -> Literal["Generate Answer", "Check Query"]:
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "Generate Answer"
    else:
        return "Check Query"
    

generate_answer_prompt = """
        You are a helpful assistant that takes SQL query results and explains them in a user-friendly, conversational way.
        Based on the user's question and the query result, generate a summarized and user-friendly answer.
        If the result is a table, summarize its meaning concisely.

        You can use the following table column descriptions to improve your answer: {des}

        Respond clearly and helpfully.

        **If no query results were found, STRICTLY respond with "No results found for your question"**
            """.format(
                des = desc
            )
    
def generate_answer(state: MessagesState):

    user_question = next((msg["content"] for msg in state["messages"] if msg.get("role") == "user"), "")
    query_result = state["messages"][-1].content 

    messages = [
        {"role": "system", "content": generate_answer_prompt},
        {"role": "user", "content": f"User asked: {user_question}\nQuery result: {query_result}"}
    ]

    response = llm.invoke(messages)
    return {"messages": [response]}


def convert_dict_to_message(msg):
    role = msg.get("role")
    content = msg.get("content", "")
    
    if role == "user":
        return HumanMessage(content=content)
    elif role == "assistant":
        return AIMessage(content=content)
    elif role == "system":
        return SystemMessage(content=content)
    else:
        raise ValueError(f"Unknown role: {role}")


def run_sql_agent_pipeline(user_question: str):
    state = {"messages": [{"role": "user", "content": user_question}]}

    tables_state = list_tables(MessagesState(**state))
    state["messages"].extend(tables_state["messages"])
    print(getattr(tables_state['messages'][2], 'content', str(tables_state['messages'][2])))
    print()

    schema_state = call_get_schema(MessagesState(**state))
    state["messages"].extend(schema_state["messages"])
    print(getattr(schema_state['messages'][2], 'content', str(schema_state['messages'][2])))
    print()

    gen_query_state = generate_query(MessagesState(**state))

    state["messages"].extend(gen_query_state["messages"])
    msg = gen_query_state['messages'][0]
    content = getattr(msg, 'content', '')
    if not content and hasattr(msg, 'additional_kwargs'):
        tool_calls = msg.additional_kwargs.get('tool_calls', [])
        if tool_calls:
                query_args = json.loads(tool_calls[0]['function']['arguments'])
                query = query_args.get('query', 'No query found')
                print(f"SQL Query: {query}")
                print()

    while True:
        last_message = state["messages"][-1]
        tool_calls = last_message.additional_kwargs.get("tool_calls", None)

        if tool_calls is None:
            answer_state = generate_answer(MessagesState(**state))
            state["messages"].extend(answer_state["messages"])
            break

        else:
            check_query_state = check_query(MessagesState(**state))
            state["messages"].extend(check_query_state["messages"])

            run_query_state = run_query_node.invoke(MessagesState(**state))
            state["messages"].extend(run_query_state["messages"])
            print(getattr(run_query_state['messages'][0], 'content', str(run_query_state['messages'][0])))
            print()

            gen_query_state = generate_query(MessagesState(**state))
            state["messages"].extend(gen_query_state["messages"])

    return state["messages"][-1]

