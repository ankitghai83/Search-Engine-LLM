import gradio as gr
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchRun,
)
from langchain_classic.agents import initialize_agent, AgentType
from dotenv import load_dotenv

load_dotenv()

## Arxiv and Wikipedia tools
arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

search = DuckDuckGoSearchRun(name="Search")

tools = [search, arxiv, wiki]


def chat(message, history, api_key):
    if not api_key:
        return "Please enter your Groq API key in the box below the chat."

    try:
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name="openai/gpt-oss-120b",
        )

        agent = initialize_agent(
            tools,
            llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

        result = agent.invoke({"input": message})
        answer = result["output"]

        # Show which tools the agent used
        steps = result.get("intermediate_steps", [])
        used = []
        for action, _observation in steps:
            if action.tool not in used:
                used.append(action.tool)
        if used:
            answer += f"\n\n_Tools used: {', '.join(used)}_"

        return answer

    except Exception as e:
        return f"Error: {e}"


demo = gr.ChatInterface(
    fn=chat,
    title="🔎 LangChain - Chat with search",
    description=(
        "A chatbot that can search the web, Wikipedia and Arxiv. "
        "Enter your Groq API key below to start."
    ),
    additional_inputs=[
        gr.Textbox(label="Groq API Key", type="password", placeholder="gsk_..."),
    ],
    examples=[
        ["What is machine learning?", ""],
        ["Find a recent paper on retrieval augmented generation", ""],
    ],
)

if __name__ == "__main__":
    demo.launch()
