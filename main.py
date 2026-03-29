import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from chatbot import ChatbotManager
from analytics_agent import AnalyticsAgent

load_dotenv()

app = FastAPI(title="CivicFlow AI Service")

# Allow requests from the frontend and backend
allowed_origins = os.getenv("ALLOWED_ORIGINS", "https://civicflow-mu.vercel.app").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chatbot_manager = ChatbotManager()
analytics_agent = AnalyticsAgent()

class ChatRequest(BaseModel):
    message: str
    user_id: str
    role: str

@app.on_event("startup")
async def startup_db_client():
    await chatbot_manager.connect()
    await analytics_agent.connect()

@app.on_event("shutdown")
async def shutdown_db_client():
    await chatbot_manager.close()
    await analytics_agent.close()

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        response = await chatbot_manager.process_message(
            message=request.message,
            user_id=request.user_id,
            role=request.role
        )
        return {"response": response}
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail="An error occurred while processing the request.")

@app.post("/api/chat/stream")
async def chat_endpoint_stream(request: ChatRequest):
    return StreamingResponse(
        chatbot_manager.process_message_stream(
            message=request.message,
            user_id=request.user_id,
            role=request.role
        ),
        media_type="text/plain"
    )

class AnalyticsRequest(BaseModel):
    query: str

@app.post("/api/analytics")
async def analytics_endpoint(request: AnalyticsRequest):
    try:
        response = await analytics_agent.process_query(request.query)
        return {"response": response}
    except Exception as e:
        print(f"Error in analytics endpoint: {e}")
        raise HTTPException(status_code=500, detail="Error processing analytical query.")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
