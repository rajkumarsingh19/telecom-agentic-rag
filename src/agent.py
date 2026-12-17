"""OpenAI-compatible iterative tool-calling agent using OpenRouter."""
import json
from openai import OpenAI
from src.config import get_api_key, load_config
from src.tools import TelecomTools

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search local telecom Markdown policies and SLA documents. Use this to retrieve facts and numeric terms.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to find in the documents"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate a numeric expression using basic arithmetic. Use only numbers grounded in retrieved documents or the user question.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Arithmetic expression, e.g. 1250 * 0.08"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
]

class Agent:
    def __init__(self):
        self.config = load_config()
        self.client = OpenAI(
            api_key=get_api_key(),
            base_url=self.config["llm"]["base_url"],
            default_headers={"X-Title": "Telecom Agentic RAG"},
        )
        self.tools = TelecomTools()

    def run(self, question: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a telecom policy and SLA assistant. Use search_docs for "
                    "document facts. Use calculator for arithmetic. For multi-step "
                    "questions, retrieve the relevant terms before calculating. "
                    "Do not invent policy terms. State when evidence is insufficient. "
                    "Cite every factual policy claim with the exact source filename "
                    "shown in tool observations, formatted as [source: filename]. "
                    "Explain calculations briefly and distinguish assumptions."
                ),
            },
            {"role": "user", "content": question},
        ]
        max_rounds = self.config["llm"]["max_tool_rounds"]
        for _ in range(max_rounds):
            response = self.client.chat.completions.create(
                model=self.config["llm"]["model"],
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=self.config["llm"]["temperature"],
                max_tokens=self.config["llm"]["max_tokens"],
            )
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                return message.content or "The model returned no text answer."

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments)
                    if name == "search_docs":
                        observation = self.tools.search_docs(arguments["query"])
                    elif name == "calculator":
                        observation = self.tools.calculator(arguments["expression"])
                    else:
                        observation = f"Unknown tool: {name}"
                except Exception as exc:
                    observation = f"Tool error: {type(exc).__name__}: {exc}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(observation),
                })

        return (
            "Stopped because the maximum tool-call rounds were reached. "
            "Please narrow the question or increase llm.max_tool_rounds."
        )
