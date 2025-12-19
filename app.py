"""
FastAPI Server with Chat Interface
===================================
A web-based chatbot interface powered by LLM agents.

Features:
1. FastAPI for high-performance async API endpoints
2. Embedded HTML chat interface
3. POST endpoints for natural language queries
4. Integration with LangChain agent system
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent import create_agent, query_agent
import os

# Create FastAPI app
app = FastAPI(title="FSU CS Research Chatbot")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the agent
print("Initializing LLM agent...")
try:
    agent = create_agent()
    print("✓ Agent ready!")
except Exception as e:
    print(f"Error creating agent: {e}")
    print("Make sure ANTHROPIC_API_KEY is set!")
    agent = None


# ========== REQUEST/RESPONSE MODELS ==========

class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    message: str


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    response: str
    vega_spec: dict = None


# ========== API ENDPOINTS ==========

@app.get("/", response_class=HTMLResponse)
async def home():
    """
    Serve the chat interface HTML page.
    This is embedded directly in the Python file for simplicity.
    """
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>FSU CS Research Chatbot</title>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">

        <!-- Vega-Lite for visualizations -->
        <script src="https://cdn.jsdelivr.net/npm/vega@5"></script>
        <script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>
        <script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>

        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f5f5f5;
            }

            h1 {
                color: #1f77b4;
                text-align: center;
            }

            #chat-container {
                background: white;
                border-radius: 8px;
                padding: 20px;
                margin-bottom: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }

            #messages {
                height: 300px;
                overflow-y: auto;
                border: 1px solid #ddd;
                padding: 15px;
                margin-bottom: 15px;
                border-radius: 4px;
                background: #fafafa;
            }

            .message {
                margin-bottom: 15px;
                padding: 10px;
                border-radius: 4px;
            }

            .user-message {
                background: #e3f2fd;
                text-align: right;
            }

            .agent-message {
                background: #f5f5f5;
            }

            #input-container {
                display: flex;
                gap: 10px;
            }

            #user-input {
                flex: 1;
                padding: 12px;
                border: 1px solid #ddd;
                border-radius: 4px;
                font-size: 14px;
            }

            button {
                padding: 12px 24px;
                background: #1f77b4;
                color: white;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                font-size: 14px;
            }

            button:hover {
                background: #155a8a;
            }

            button:disabled {
                background: #ccc;
                cursor: not-allowed;
            }

            #visualization {
                background: white;
                border-radius: 8px;
                padding: 20px;
                margin-top: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }

            .sample-queries {
                background: #fff3cd;
                border: 1px solid #ffc107;
                border-radius: 4px;
                padding: 15px;
                margin-bottom: 20px;
            }

            .sample-query {
                display: inline-block;
                background: white;
                padding: 8px 12px;
                margin: 5px;
                border-radius: 4px;
                cursor: pointer;
                border: 1px solid #ddd;
            }

            .sample-query:hover {
                background: #f0f0f0;
            }
        </style>
    </head>
    <body>
        <h1>🤖 FSU CS Research Chatbot</h1>
        <p style="text-align: center; color: #666;">
            Ask questions about FSU Computer Science research papers and get AI-powered insights
        </p>

        <div class="sample-queries">
            <strong>Sample Questions (click to try):</strong><br>
            <span class="sample-query" onclick="askQuestion('Show me the number of papers by year')">
                📊 Papers by year
            </span>
            <span class="sample-query" onclick="askQuestion('Show me papers by research field')">
                🔬 Papers by field
            </span>
            <span class="sample-query" onclick="askQuestion('What are the citation statistics?')">
                📈 Citation stats
            </span>
        </div>

        <div id="chat-container">
            <div id="messages"></div>
            <div id="input-container">
                <input
                    type="text"
                    id="user-input"
                    placeholder="Ask a question about the research data..."
                    onkeypress="if(event.key === 'Enter') sendMessage()"
                >
                <button onclick="sendMessage()" id="send-btn">Send</button>
            </div>
        </div>

        <div id="visualization"></div>

        <script>
            const messagesDiv = document.getElementById('messages');
            const userInput = document.getElementById('user-input');
            const sendBtn = document.getElementById('send-btn');
            const vizDiv = document.getElementById('visualization');

            function addMessage(text, isUser) {
                const msgDiv = document.createElement('div');
                msgDiv.className = 'message ' + (isUser ? 'user-message' : 'agent-message');
                msgDiv.innerHTML = '<strong>' + (isUser ? 'You' : 'Agent') + ':</strong><br>' + text;
                messagesDiv.appendChild(msgDiv);
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            }

            async function askQuestion(question) {
                userInput.value = question;
                await sendMessage();
            }

            async function sendMessage() {
                const message = userInput.value.trim();
                if (!message) return;

                // Disable input while processing
                userInput.disabled = true;
                sendBtn.disabled = true;

                // Show user message
                addMessage(message, true);
                userInput.value = '';

                try {
                    // Send to backend
                    const response = await fetch('/chat', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({message: message})
                    });

                    const data = await response.json();

                    // Show agent response
                    addMessage(data.response, false);

                    // Render visualization if provided
                    if (data.vega_spec) {
                        vizDiv.innerHTML = '<h3>Generated Visualization:</h3>';
                        vegaEmbed('#visualization', data.vega_spec, {actions: true});
                    }

                } catch (error) {
                    addMessage('Error: ' + error.message, false);
                } finally {
                    // Re-enable input
                    userInput.disabled = false;
                    sendBtn.disabled = false;
                    userInput.focus();
                }
            }

            // Welcome message
            addMessage('Hello! I can help you analyze FSU CS research data. Try asking a question!', false);
        </script>
    </body>
    </html>
    """


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a chat message and return agent response.

    Args:
        request: ChatRequest with user message

    Returns:
        ChatResponse with agent reply and optional Vega-Lite spec
    """
    if not agent:
        return ChatResponse(
            response="Sorry, the agent is not initialized. Please check your Anthropic API key.",
            vega_spec=None
        )

    # Query the agent
    result = query_agent(agent, request.message)

    return ChatResponse(
        response=result["response"],
        vega_spec=result.get("vega_spec")
    )


# ========== RUN SERVER ==========

if __name__ == "__main__":
    import uvicorn

    print("\n" + "="*60)
    print("Starting FastAPI server...")
    print("Open your browser to: http://localhost:8000")
    print("="*60 + "\n")

    uvicorn.run(
        app,
        host="localhost",
        port=8000,
        log_level="info"
    )
