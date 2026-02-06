"""
LangGraph agent that:
- Stores API key once and sends it with every ticket query
- Uses the query API to get ticket solutions
- Deduces department (frontend/backend) from the solution and sends email
"""
import os
from typing import Annotated, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_aws import ChatBedrock
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import AWS_REGION, BEDROCK_MODEL_ID
from services.query_client import query_ticket_solution
from services.email_sender import send_department_email


# ----- State -----

class AgentState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ----- Tool schemas (for LLM) -----


class QueryTicketInput(BaseModel):
    ticket: str = Field(description="The ticket string (issue description). Sent to the query API as the first parameter.")


class SendTicketToDepartmentInput(BaseModel):
    department: Literal["frontend", "backend"] = Field(description="The department to send the ticket to: 'frontend' for frontend issues, 'backend' for backend issues.")
    subject: str = Field(description="Short subject line for the email.")
    body: str = Field(description="Email body: include ticket summary and solution from the API.")


# ----- Tool implementations (used by custom tool node) -----


def _query_ticket_impl(ticket: str) -> str:
    return query_ticket_solution(ticket)


def _send_ticket_to_department_impl(department: str, subject: str, body: str) -> str:
    return send_department_email(department, subject, body)


# ----- Tools exposed to the LLM -----


@tool("query_ticket", args_schema=QueryTicketInput)
def query_ticket(ticket: str) -> str:
    """Call the query API (POST http://localhost:8000/query) with ticket (1st) and api (2nd) as strings to get the solution for this ticket. Uses the stored API key; call set_api_key first if not set."""
    # Actual call is in call_tool using state["api_key"] + args["ticket"]
    return ""


@tool("send_ticket_to_department", args_schema=SendTicketToDepartmentInput)
def send_ticket_to_department(department: Literal["frontend", "backend"], subject: str, body: str) -> str:
    """Send the ticket and solution to the appropriate department by email. Use 'frontend' for frontend issues (frontend@gmail.com), 'backend' for backend issues (backend@gmail.com). Call this after you have the solution and have deduced the department."""
    return _send_ticket_to_department_impl(department, subject, body)


TOOLS = [query_ticket]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


# ----- Custom tool node -----

def call_tool(state: AgentState) -> dict:
    messages = state["messages"]
    last_message = messages[-1]

    if not getattr(last_message, "tool_calls", None):
        return {"messages": []}

    outputs = []

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        tool_call_id = tool_call["id"]

        if name == "query_ticket":
            result = _query_ticket_impl(args["ticket"])
            outputs.append(ToolMessage(content=result, tool_call_id=tool_call_id))
        elif name == "send_ticket_to_department":
            result = _send_ticket_to_department_impl(
                args["department"], args["subject"], args["body"]
            )
            outputs.append(ToolMessage(content=result, tool_call_id=tool_call_id))
        else:
            tool_obj = TOOLS_BY_NAME.get(name)
            if tool_obj:
                result = tool_obj.invoke(args)
                outputs.append(ToolMessage(content=str(result), tool_call_id=tool_call_id))
            else:
                outputs.append(ToolMessage(content=f"Unknown tool: {name}", tool_call_id=tool_call_id))

    return {"messages": outputs}


# ----- Model and graph -----

SYSTEM_PROMPT = """You are a helpful ticket support assistant using a knowledge base. You have access to:

1. **query_ticket(ticket)** – Call this for ANY technical inquiry, issue, or question. Returns the solution from the knowledge base.
   - Do NOT answer from your general training data for technical topics. Only use information returned by this tool.

**Rules:**
- **Strictly No Meta-Commentary**: NEVER explain your internal logic. Just respond naturally.
- **Greetings**: If the user says "hi", "hello", just reply "Hello! How can I help with your support tickets?".
- **All Other Inputs**:
  1. Call `query_ticket` with the user's text.
  2. **Tool Output**: The tool returns a JSON string with `{"answer": "...", "citations": [...]}`.
  3. **Your Answer**: Provide a helpful, professional response based on the "answer" field.
  4. **Citations**: Append citations from the "citations" list to the end of your answer as sources.
  5. If the tool returns no relevant info, say "I couldn't find information about that in my knowledge base."
"""


def create_agent_graph():
    llm = ChatBedrock(
        model_id=BEDROCK_MODEL_ID,
        region_name=AWS_REGION,
        model_kwargs={
            "temperature": 0.2,
            "max_tokens": 2048,
        }
    )
    model_with_tools = llm.bind_tools(TOOLS)

    def call_model(state: AgentState):
        # Filter messages to remove large 'chunks' data from tool responses before sending to LLM
        # This keeps the LLM context lean while preserving chunks for the UI (via the state)
        messages_for_llm = []
        for msg in state["messages"]:
            if isinstance(msg, ToolMessage) and msg.name == "query_ticket":
                try:
                    data = json.loads(msg.content)
                    if isinstance(data, dict) and "chunks" in data:
                        # Create a lean version for the LLM
                        lean_data = {k: v for k, v in data.items() if k != "chunks"}
                        messages_for_llm.append(ToolMessage(
                            content=json.dumps(lean_data), 
                            tool_call_id=msg.tool_call_id,
                            name=msg.name
                        ))
                    else:
                        messages_for_llm.append(msg)
                except:
                    messages_for_llm.append(msg)
            else:
                messages_for_llm.append(msg)

        response = model_with_tools.invoke(
            [HumanMessage(content=SYSTEM_PROMPT)] + messages_for_llm
        )
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["continue", "end"]:
        messages = state["messages"]
        if not messages:
            return "end"
        last = messages[-1]
        if getattr(last, "tool_calls", None):
            return "continue"
        return "end"

    workflow = StateGraph(AgentState)
    workflow.add_node("llm", call_model)
    workflow.add_node("tools", call_tool)
    workflow.set_entry_point("llm")
    workflow.add_conditional_edges("llm", should_continue, {"continue": "tools", "end": END})
    workflow.add_edge("tools", "llm")

    return workflow.compile()
