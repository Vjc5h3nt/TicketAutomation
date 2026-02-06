import os
import json
from langchain_core.messages import HumanMessage
from agent.graph import create_agent_graph
from dotenv import load_dotenv

# Set the working directory to the email folder to resolve imports correctly
# (Assuming this script is run from TicketAutomation-main/email)
load_dotenv()

def test_query():
    user_input = "NxGen RPA - Automation Anywhere- Event Management - IND01rpabrp330 machine VDI was locked"
    print(f"Testing query: {user_input}")
    
    agent = create_agent_graph()
    state = {"messages": [HumanMessage(content=user_input)]}
    
    print("Running agent...")
    try:
        # We'll use the full stream to see what's happening
        for i, event in enumerate(agent.stream(state, stream_mode="values")):
            print(f"\n--- Event {i} ---")
            last_msg = event["messages"][-1]
            print(f"Role: {type(last_msg).__name__}")
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                print(f"Tool Calls: {last_msg.tool_calls}")
            else:
                print(f"Content: {last_msg.content[:200]}...")
    except Exception as e:
        print(f"Error during agent execution: {e}")

if __name__ == "__main__":
    test_query()
