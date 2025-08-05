import os
import json
import asyncio
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled

# Load environment variables
load_dotenv()
BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError("Please set BASE_URL, API_KEY, and MODEL_NAME.")

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)
set_tracing_disabled(disabled=True)

# --- Models for structured outputs ---
class TrendingNews(BaseModel):
    headlines: List[str]
    topic: str
    summary: str

class FactCheckResult(BaseModel):
    claim: str
    verdict: str
    sources: List[str]
    summary: str

class NewsSummary(BaseModel):
    article_text: str
    bullet_points: List[str]

# --- Tools ---
@function_tool
def get_trending_news(topic: str) -> str:
    """Simulate fetching trending news headlines for a topic."""
    headlines = [
        f"{topic} breakthrough announced",
        f"{topic} startup raises funding",
        f"Experts debate {topic} impact",
        f"{topic} in global news",
    ]
    summary = f"Trending topics in {topic}: {', '.join(headlines[:2])}."
    return json.dumps({"headlines": headlines, "topic": topic, "summary": summary})

@function_tool
def fact_check_claim(claim: str) -> str:
    """Simulate fact-checking a claim using RAG."""
    sources = [
        "https://news.example.com/article1",
        "https://blog.example.com/post2",
    ]
    if "OpenAI" in claim and "Apple" in claim:
        verdict = "Unclear"
        summary = "No official confirmation. Sources suggest ongoing talks."
    else:
        verdict = "Refuted"
        summary = "No evidence found to support the claim."
    return json.dumps({"claim": claim, "verdict": verdict, "sources": sources, "summary": summary})

@function_tool
def summarize_news(article_text: str) -> str:
    """Simulate summarizing a news article."""
    bullet_points = [
        "Key event described in the article.",
        "Major stakeholders involved.",
        "Potential impact discussed.",
        "Expert opinions summarized.",
        "Next steps outlined.",
    ]
    return json.dumps({"article_text": article_text, "bullet_points": bullet_points})

# --- Specialist Agents ---
trending_agent = Agent(
    name="Trending News Agent",
    handoff_description="Specialist agent for trending news headlines",
    instructions="""
    You are a trending news specialist. Use get_trending_news to fetch headlines for a topic.
    Group similar topics, rank by frequency, and provide a brief summary.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[get_trending_news],
    output_type=TrendingNews
)

fact_checker_agent = Agent(
    name="Fact Checker Agent",
    handoff_description="Specialist agent for verifying news claims",
    instructions="""
    You verify claims using fact_check_claim. Retrieve and summarize sources to support or refute the claim.
    Always explain your verdict.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[fact_check_claim],
    output_type=FactCheckResult
)

summarizer_agent = Agent(
    name="News Summarizer Agent",
    handoff_description="Specialist agent for summarizing news articles",
    instructions="""
    You summarize lengthy news content into 3–5 bullet points using summarize_news.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[summarize_news],
    output_type=NewsSummary
)

# --- Conversation Agent ---
news_sense_agent = Agent(
    name="Conversation Agent",
    instructions="""
    You are the entry point for user queries about news.
    Identify intent: "Get Trending", "Verify Claim", "Summarize Topic".
    Route to the correct specialist agent.
    """,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    handoffs=[trending_agent, fact_checker_agent, summarizer_agent]
)

# --- Main Function ---
async def main():
    queries = [
        "What's trending in AI today?",
        "Is OpenAI partnering with Apple?",
        "Summarize this article about AI breakthroughs.",
    ]
    for query in queries:
        print("\n" + "="*50)
        print(f"QUERY: {query}")
        result = await Runner.run(news_sense_agent, query)
        print("\nFINAL RESPONSE:")
        output = result.final_output
        if hasattr(output, "headlines"):
            print("\n📰 TRENDING NEWS 📰")
            print(f"Topic: {output.topic}")
            print("Headlines:")
            for i, headline in enumerate(output.headlines, 1):
                print(f"  {i}. {headline}")
            print(f"\nSummary: {output.summary}")
        elif hasattr(output, "verdict"):
            print("\n✅ FACT CHECK RESULT ✅")
            print(f"Claim: {output.claim}")
            print(f"Verdict: {output.verdict}")
            print("Sources:")
            for i, src in enumerate(output.sources, 1):
                print(f"  {i}. {src}")
            print(f"\nSummary: {output.summary}")
        elif hasattr(output, "bullet_points"):
            print("\n📝 NEWS SUMMARY 📝")
            for i, bp in enumerate(output.bullet_points, 1):
                print(f"  {i}. {bp}")
        else:
            print(output)

if __name__ == "__main__":
    asyncio.run(main())