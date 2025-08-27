
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict

# Load environment variables
load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]

def create_agent():
    """Create a LangGraph agent with OpenRouter"""
    # Initialize OpenRouter model
    llm = ChatOpenAI(
        model="z-ai/glm-4.5-air:free",  # Free model on OpenRouter
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0.7
    )
    
    def chatbot(state: State):
        """Main chatbot function"""
        return {"messages": [llm.invoke(state["messages"])]}
    
    # Create the graph
    graph_builder = StateGraph(State)
    graph_builder.add_node("chatbot", chatbot)
    graph_builder.set_entry_point("chatbot")
    graph_builder.add_edge("chatbot", END)
    
    return graph_builder.compile()

def main():
    """Main function to run the agent"""
    print("🤖 LangGraph Agent with OpenRouter")
    print("=" * 40)
    
    # Check if API key is set
    if not os.getenv("OPENROUTER_API_KEY"):
        print("❌ Error: OPENROUTER_API_KEY not found in environment variables")
        print("Please set your OpenRouter API key in the Secrets tab")
        return
    
    # Create the agent
    try:
        agent = create_agent()
        print("✅ Agent created successfully!")
        print("\n💬 Chat with the AI! Type 'quit' to exit.\n")
        
        # Initialize conversation with system message
        messages = [SystemMessage(content="You are a helpful AI assistant FOR ORAGNIC FARMING AGENT.")]
        
        while True:
            # Get user input
            user_input = input("You: ").strip()
            
            # Check if user wants to quit
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Add user message
            messages.append(HumanMessage(content=user_input))
            
            try:
                # Get agent response
                result = agent.invoke({"messages": messages})
                agent_response = result["messages"][-1].content
                
                print(f"AI: {agent_response}\n")
                
                # Add agent response to conversation history
                messages.extend(result["messages"])
                
            except Exception as e:
                print(f"❌ Error getting response: {e}\n")
        
    except Exception as e:
        print(f"❌ Error creating agent: {e}")
        print("Make sure your OPENROUTER_API_KEY is valid")

if __name__ == "__main__":
    main()
