from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool


load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
# response = llm.invoke("What is the meaning of life?")
# print(response)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool,save_tool]
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can i help you research? Follow your query with 'save' to save the output to a file. ")
raw_response = agent_executor.invoke({"query": query})
# DEBUG: Show raw output
# print("\n--- Raw response ---")
# print(raw_response)

try:
    # Parse the output string directly
    structured_response = parser.parse(raw_response.get("output"))
    print("Topic:", structured_response.topic)
    print("Summary:", structured_response.summary)
    print("Sources:", structured_response.sources)
    print("Tools used:", structured_response.tools_used)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)