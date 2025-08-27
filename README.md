
# LangGraph AI Agents with Gemini

This project demonstrates how to build AI agents using LangGraph with Google's Gemini LLM.

## Setup

1. **Get a Google API Key:**
   - Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Copy the API key

2. **Set your API key:**
   - Go to the Secrets tab in Replit
   - Add a new secret with key: `GOOGLE_API_KEY`
   - Paste your API key as the value

3. **Run the examples:**
   ```bash
   python main.py          # Basic agent
   python agent_example.py # Advanced agent with tools
   ```

## Features

- **Basic Agent** (`main.py`): Simple conversational agent
- **Advanced Agent** (`agent_example.py`): Agent with tool capabilities
- **Tools**: Weather lookup and calculator functions
- **State Management**: Persistent conversation state

## Files

- `main.py` - Basic LangGraph agent setup
- `agent_example.py` - Advanced agent with tools
- `.env` - Environment variables template
- `README.md` - This file

## Next Steps

- Add more tools (web search, file operations, etc.)
- Implement memory and persistence
- Create multi-agent workflows
- Add custom prompt templates
