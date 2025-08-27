
"""
Advanced LangGraph Agent Example with Tools
"""
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing import Annotated, TypedDict, Literal
import json

load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def get_weather(location: str) -> str:
    """Get the current weather for a location."""
    # This is a mock function - in reality you'd call a weather API
    return f"The weather in {location} is sunny with a temperature of 72°F"

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        result = eval(expression)
        return f"The result of {expression} is {result}"
    except:
        return "Error: Invalid mathematical expression"

def create_advanced_agent():
    """Create an advanced agent with tools"""
    # Initialize Gemini model
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )
    
    # Bind tools to the model
    tools = [get_weather, calculate]
    llm_with_tools = llm.bind_tools(tools)
    
    def should_continue(state: State) -> Literal["tools", "__end__"]:
        messages = state["messages"]
        last_message = messages[-1]
        if last_message.tool_calls:
            return "tools"
        return "__end__"
    
    def call_model(state: State):
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    # Create tool node
    tool_node = ToolNode(tools)
    
    # Build the graph
    workflow = StateGraph(State)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")
    
    return workflow.compile()

def run_advanced_example():
    """Run the advanced agent example"""
    print("🚀 Advanced LangGraph Agent with Tools")
    print("=" * 50)
    
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ Error: GOOGLE_API_KEY not found")
        return
    
    try:
        agent = create_advanced_agent()
        
        # Example with tool usage
        messages = [
            SystemMessage(content="You are a helpful assistant with access to tools."),
            HumanMessage(content="What's the weather like in New York and what's 25 * 4?")
        ]
        
        print("🔄 Processing request with tools...")
        result = agent.invoke({"messages": messages})
        
        print("\n💬 Conversation:")
        for msg in result["messages"]:
            if hasattr(msg, 'content') and msg.content:
                role = msg.__class__.__name__.replace('Message', '').lower()
                print(f"{role}: {msg.content}")
    
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    run_advanced_example()
