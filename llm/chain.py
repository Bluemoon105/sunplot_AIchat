from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from llm.client import get_llm
from llm.prompt import get_system_prompt

def build_chain():
    llm = get_llm()
    sys = get_system_prompt()
    system = SystemMessagePromptTemplate.from_template(sys.content)
    human = HumanMessagePromptTemplate.from_template("{user}")
    prompt = ChatPromptTemplate.from_messages([system, human])
    return prompt | llm | StrOutputParser()
