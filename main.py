from langchain.tools import tool
from langchain.chat_models import init_chat_model
from datetime import datetime
import os

# Configure LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_PROJECT"] = "test-agent"

from typing import Any, List
from langchain_core.callbacks.base import BaseCallbackHandler
from video_fetcher import yt_transcript_fetcher_tool

class MyCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized: dict[str, Any], prompts: List[str], **kwargs: Any) -> None:
        # This will print the exact prompt list sent to the LLM
        print(f"LLM started with prompts: {prompts}")

# When running your graph, pass the callback in the config
# response = graph.invoke({"input": "some input"}, config={'callbacks': [MyCallback()]})


model = init_chat_model(
    "gemini-3-flash-preview",
    model_provider="google_genai",
    temperature=0
)

@tool
def save_md_to_file(content: str, date: datetime) -> None:
    """Save content to a markdown file

    Args:
        content (str): The content to save.
        date (datetime): The date used to name the file.
    """
    os.makedirs("data/summary", exist_ok=True)
    with open(f"data/summary/{date.strftime("%Y-%m-%d")}.md", "w", encoding="utf-8") as f:
        f.write(content)

# Augment the LLM with tools
tools = [yt_transcript_fetcher_tool.fetch_subscribed_videos, save_md_to_file]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
import operator


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

from langchain.messages import SystemMessage


def llm_call(state: dict):
    """LLM decides whether to call a tool or not"""

    # Build the full prompt
    prompt_messages = [
        SystemMessage(
            content=f"""
You are a helpful assistant tasked to write a daily summary of the user's YouTube subscriptions. 
You should categorize the video based on their title and content and generate a clear, concise, and informative summary in MD format.
The output should be well-structured and easy to read.
The output should be written in Chinese.
After the summary is generated, save it to a markdown file.

Today's date is {datetime.now().strftime("%Y-%m-%d")}.
"""
        )
    ] + state["messages"]

    return {
        "messages": [
            model_with_tools.invoke(prompt_messages)
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

from langchain.messages import ToolMessage


def tool_node(state: dict):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}


from typing import Literal
from langgraph.graph import StateGraph, START, END


def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END


def main():
    # Build workflow
    agent_builder = StateGraph(MessagesState)

    # Add nodes
    agent_builder.add_node("llm_call", llm_call)
    agent_builder.add_node("tool_node", tool_node)

    # Add edges to connect nodes
    agent_builder.add_edge(START, "llm_call")
    agent_builder.add_conditional_edges(
        "llm_call",
        should_continue,
        ["tool_node", END]
    )
    agent_builder.add_edge("tool_node", "llm_call")

    # Compile the agent
    agent = agent_builder.compile()

    # Show the agent
    from IPython.display import Image, display
    display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

    # Invoke
    from langchain.messages import HumanMessage
    messages = [HumanMessage(content="Summarize videos from my YouTube subscriptions uploaded today.")]
    messages = agent.invoke({"messages": messages}, config={'callbacks': [MyCallback()]})
    for m in messages["messages"]:
        m.pretty_print()


if __name__ == "__main__":
    main()
