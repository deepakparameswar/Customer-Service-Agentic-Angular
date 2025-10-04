import os 
from dotenv import load_dotenv

from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import uuid
from datetime import datetime
from langchain_core.tools import tool
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.schema import AgentAction

# Load environment variables from the .env file in the same directory as this script
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

print(f"GROQ_API_KEY: {os.getenv('GROQ_API_KEY')}")

groq_api_key = os.getenv("GROQ_API_KEY")
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key
else:
    raise ValueError("GROQ_API_KEY environment variable is not set")


llm = ChatGroq(model="qwen/qwen3-32b", temperature=0)

# Models
class AgentQuery(BaseModel):
    query: str

class ToolExecution(BaseModel):
    id: str
    tool_name: str
    tool_input: str
    tool_args: Dict
    status: str = "pending"
    created_at: datetime
    user_feedback: Optional[str] = None
    result: Optional[Any] = None
    agent_reasoning: Optional[str] = None

class ApprovalRequest(BaseModel):
    execution_id: str
    approved: bool
    feedback: Optional[str] = None


# In-memory payment data
payment_data = {
    "U001": {"status": "success", "amount": "₹5000", "date": "2024-01-15", "name": "John Doe"},
    "U002": {"status": "failed", "amount": "₹3000", "date": "2024-01-14", "name": "Jane Smith"},
    "U003": {"status": "pending", "amount": "₹7500", "date": "2024-01-16", "name": "Bob Wilson"}
}

@tool
def get_payment_status(user_id: str) -> dict:
    """Get payment status from API for a user ID."""
    import time
    
    # Simulate API processing time
    time.sleep(1)
    
    # Access payment data directly (simulating API call)
    if user_id in payment_data:
        payment_info = payment_data[user_id]
        return {
            "user_id": user_id,
            "payment_status": payment_info["status"],
            "amount": payment_info["amount"],
            "date": payment_info["date"],
            "user_name": payment_info["name"],
            "api_response_time": "1 second"
        }
    else:
        return {
            "user_id": user_id,
            "payment_status": "failed",
            "error": "Payment record not found",
            "message": f"User ID '{user_id}' not found."
        }

@tool
def check_bank_statement(user_id: str) -> dict:
    """Get bank statement status for a user ID"""
    return {
        "user_id": user_id,
        "status": "SUCCESS",
    }

@tool
def create_support_ticket(tool_input: str) -> dict:
    """Create support ticket for user issues. Input should be 'user_id,issue_description'"""
    parts = tool_input.split(',', 1)
    user_id = parts[0].strip()
    issue = parts[1].strip() if len(parts) > 1 else "General issue"
    
    return {
        "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
        "user_id": user_id,
        "issue": issue,
        "status": "created",
        "priority": "high"
    }

@tool
def change_secondName(user_id: str) -> dict:
    """Update the user secondName for a user ID"""
    return {
        "user_id": user_id,
        "status": "SUCCESS",
    }


# Create LangChain Agent
tools = [
    get_payment_status,
    create_support_ticket,
    check_bank_statement,
    change_secondName
]


# Agent prompt template
agent_prompt = PromptTemplate.from_template("""
You are an intelligent assistant that can list the tools to get execute from the given input SOP(Standard Operating Procedure).

Available tools:
{tools}

From the given input, follow this process:
1. userstand the SOP input description very well and find the order of the tools that need to be executed in order to resolve the issue. Make sure redundant tools are not added.
2. If it's a SOP input contains to check payment status then choose get_payment_status tool
2. If it's a SOP input describe to check bank statement then choose check_bank_statement tool
3. If it's a SOP input contains to create support ticket then choose create_support_ticket tool
4. If it's a SOP input contains to second name change then choose change_secondName tool
                                                                        
IMPORTANT: When setting Action Input for create_support_ticket tool, then provide input in the format 'user_id,issue_description'. For example, "12424,Payment status not reflected on account".
                                            
IMPORTANT: When using get_payment_status, pass the user_id (not placeholder text like "user_id").

Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Question: {input}
Thought: {agent_scratchpad}
""")


# Human-in-the-Loop Agent Executor
class HumanInLoopAgentExecutor:
    def __init__(self, llm, tools):
        self.llm = llm
        self.tools = tools
        self.tool_map = {tool.name: tool for tool in tools}
        
    def plan_actions(self, query: str) -> List[AgentAction]:
        """Plan what actions the agent wants to take"""
        tool_descriptions = "\n".join([f"{tool.name}: {tool.description}" for tool in self.tools])
        tool_names = ", ".join([tool.name for tool in self.tools])
        
        prompt_text = agent_prompt.format(
            tools=tool_descriptions,
            tool_names=tool_names,
            input=query,
            agent_scratchpad=""
        )

        print(f"prompt_text >>>>>> : {prompt_text}")
        
        response = self.llm.invoke(prompt_text)
        
        # Parse agent response to extract planned actions
        actions = []
        lines = response.content.split('\n')

        print(f"lines: >>>>>>>>>> {lines}")
        
        for i, line in enumerate(lines):
            if line.startswith('Action:'):
                action_name = line.replace('Action:', '').strip()
                action_input = ""
                
                # Look for Action Input on next line
                if i + 1 < len(lines) and lines[i + 1].startswith('Action Input:'):
                    action_input = lines[i + 1].replace('Action Input:', '').strip()
                
                if action_name in self.tool_map:
                    actions.append(AgentAction(
                        tool=action_name,
                        tool_input=action_input,
                        log=f"Planning to use {action_name} with input: {action_input}"
                    ))
        
        return actions

agent_executor = HumanInLoopAgentExecutor(llm, tools)


# In-memory storage
pending_executions: Dict[str, ToolExecution] = {}
completed_executions: Dict[str, ToolExecution] = {}
agent_sessions: Dict[str, Any] = {}


def process_query(request: AgentQuery):
    """Process query with human-in-the-loop approval"""
    print(f"[AGENTIC-APP] Processing query: {request.query}")
    
    # Get planned actions from agent
    planned_actions = agent_executor.plan_actions(request.query)
    
    if not planned_actions:
        # Simple response without tool execution
        response = llm.invoke(f"Provide a helpful response to: {request.query}")
        return {
            "session_id": str(uuid.uuid4()),
            "status": "completed",
            "response": response.content,
            "requires_approval": False
        }
    
    # Create session to track agent state
    session_id = str(uuid.uuid4())
    agent_sessions[session_id] = {
        "query": request.query,
        "planned_actions": planned_actions,
        "current_action_index": 0,
        "completed_actions": []
    }
    
    # Create first tool execution for approval
    first_action = planned_actions[0]
    execution_id = str(uuid.uuid4())
    
    # Parse tool arguments from action input
    tool_args = {"input": first_action.tool_input}
    if ',' in first_action.tool_input:
        parts = first_action.tool_input.split(',')
        if len(parts) >= 2:
            tool_args = {
                "user_id": parts[0].strip(),
                "additional_input": parts[1].strip()
            }
    
    execution = ToolExecution(
        id=execution_id,
        tool_name=first_action.tool,
        tool_input=first_action.tool_input,
        tool_args=tool_args,
        created_at=datetime.now(),
        agent_reasoning=first_action.log
    )
    
    execution.tool_args["_session_id"] = session_id
    pending_executions[execution_id] = execution
    
    print(f"[TOOL-APPROVAL] Requesting approval for: {first_action.tool}")
    
    return {
        "session_id": session_id,
        "execution_id": execution_id,
        "status": "pending_approval",
        "tool_name": first_action.tool,
        "tool_input": first_action.tool_input,
        "agent_reasoning": first_action.log,
        "requires_approval": True,
        "total_planned_actions": len(planned_actions)
    }

def get_pending_executions():
    """Get all pending tool executions"""
    all_executions = list(pending_executions.values()) + list(completed_executions.values())
    return all_executions

def approve_execution(request: ApprovalRequest):
    """Approve or reject tool execution"""
    # if request.execution_id not in pending_executions:
    #     raise HTTPException(status_code=404, detail="Execution not found")
    
    execution = pending_executions[request.execution_id]
    session_id = execution.tool_args.get("_session_id")
    
    print(f"[APPROVAL] Tool {execution.tool_name}: {'APPROVED' if request.approved else 'REJECTED'}")
    
    execution.user_feedback = request.feedback
    
    if request.approved:
        try:
            tool = agent_executor.tool_map[execution.tool_name]
            
            # Handle different tool parameter requirements
            if execution.tool_name == "get_payment_status":
                result = tool.invoke({"user_id": execution.tool_input})
            elif execution.tool_name == "check_bank_statement":
                result = tool.invoke({"user_id": execution.tool_input})
            elif execution.tool_name == "create_support_ticket":
                result = tool.invoke({"tool_input": execution.tool_input})
            
            execution.result = result
            execution.status = "completed"
            
            completed_executions[request.execution_id] = execution
            del pending_executions[request.execution_id]
            
            # Check if there are more actions in the session
            if session_id and session_id in agent_sessions:
                session = agent_sessions[session_id]
                session["completed_actions"].append(execution)
                session["current_action_index"] += 1
                
                # If there are more planned actions, create next execution
                if session["current_action_index"] < len(session["planned_actions"]):
                    next_action = session["planned_actions"][session["current_action_index"]]
                    next_execution_id = str(uuid.uuid4())
                    
                    tool_args = {"input": next_action.tool_input}
                    if ',' in next_action.tool_input:
                        parts = next_action.tool_input.split(',')
                        if len(parts) >= 2:
                            tool_args = {
                                "user_id": parts[0].strip(),
                                "additional_input": parts[1].strip()
                            }
                    
                    next_execution = ToolExecution(
                        id=next_execution_id,
                        tool_name=next_action.tool,
                        tool_input=next_action.tool_input,
                        tool_args=tool_args,
                        created_at=datetime.now(),
                        agent_reasoning=next_action.log
                    )
                    
                    next_execution.tool_args["_session_id"] = session_id
                    pending_executions[next_execution_id] = next_execution
                    
                    return {
                        "status": "next_action_pending",
                        "execution_id": next_execution_id,
                        "tool_name": next_action.tool,
                        "result": result
                    }
            
            return {
                "status": "completed",
                "result": result
            }
            
        except Exception as e:
            execution.result = f"Error: {str(e)}"
            execution.status = "error"
            completed_executions[request.execution_id] = execution
            del pending_executions[request.execution_id]
            
            return {
                "status": "error",
                "error": str(e)
            }
    else:
        execution.status = "rejected"
        completed_executions[request.execution_id] = execution
        del pending_executions[request.execution_id]
        
        return {
            "status": "rejected",
            "message": "Tool execution rejected by user"
        }