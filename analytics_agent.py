import os
import certifi
from motor.motor_asyncio import AsyncIOMotorClient
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from bson import ObjectId
from datetime import datetime, timedelta

class AnalyticsAgent:
    def __init__(self):
        self.client = None
        self.db = None
        # Using 8b for consistency and speed, similar to chatbot.py
        self.llm = ChatGroq(
            temperature=0.1,
            model_name="llama-3.1-8b-instant",
            groq_api_key=os.getenv("GROQ_API_KEY")
        )

    async def connect(self):
        mongo_uri = os.getenv("MONGO_URI")
        self.client = AsyncIOMotorClient(mongo_uri, tlsCAFile=certifi.where())
        self.db = self.client.get_default_database()
        print("Analytics Agent connected to MongoDB.")

    async def get_context_data(self):
        """Fetch a broad slice of system state for RAG-lite reasoning."""
        # 1. Zone Health
        zones = await self.db["zones"].find().to_list(length=10)
        zone_info = [f"Zone: {z.get('name')} | Health: {z.get('healthScore')}% | Status: {z.get('status')}" for z in zones]
        
        # 2. Recent Issues/Complaints
        recent_complaints = await self.db["complaints"].find({"status": "pending"}).sort("createdAt", -1).to_list(length=5)
        comp_info = [f"Complaint: {c.get('type')} at {c.get('location')} - '{c.get('description')[:100]}...'" for c in recent_complaints]
        
        # 3. Task Anomalies (Issue Reported)
        issue_tasks = await self.db["tasks"].find({"status": "Issue Reported"}).sort("createdAt", -1).to_list(length=5)
        task_info = [f"Issue: {t.get('title')} in {t.get('location')} - '{t.get('issueDescription')}'" for t in issue_tasks]

        return {
            "zones": "\n".join(zone_info),
            "complaints": "\n".join(comp_info),
            "issues": "\n".join(task_info)
        }

    async def process_query(self, query: str) -> str:
        data = await self.get_context_data()
        
        system_prompt = """You are the CivicFlow Intelligence Specialist. 
Your role is to analyze the current state of the waste management system and provide high-level, actionable insights.

CURRENT SYSTEM DATA:
--- ZONES PERFORMANCE ---
{zones}

--- PENDING COMPLAINTS (RAG CONTEXT) ---
{complaints}

--- RECENT TASK ISSUES ---
{issues}
---

INSTRUCTIONS:
1. Synthesize the data above to answer the user's query.
2. If query asks for a trend, look for patterns in complaints or issues.
3. Be professional, direct, and focus on operational efficiency.
4. If the question is purely about a specific zone, focus on its health and recent issues.

Human: {query}
Intelligence Report:"""

        prompt = ChatPromptTemplate.from_template(system_prompt)
        chain = prompt | self.llm | StrOutputParser()
        
        response = await chain.ainvoke({
            "zones": data["zones"],
            "complaints": data["complaints"],
            "issues": data["issues"],
            "query": query
        })
        
        return response

    async def close(self):
        if self.client:
            self.client.close()
