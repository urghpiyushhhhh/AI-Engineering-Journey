I want to make a multi system 
first i want to make a single agent system
it will have one llm (groq)
which will have 2 tools
one will be a web_search using Tavily. you will find all the api keys inside the env file
and another will be a python calculator 

there will  be one ask llm function
llm will decide which tool to call and how many times
there will be max attempt of 5

then we will convert this to a multi agent system without langgraph
in the multi agent there will be 3 ask llm functions
first will be a manager llm
its only job will be to decide which helper llm to use
second will be a ask_search_llm, which has access to the search tool
third will be a ask_calc_llm, which has access to the python calculator 

the role of each ask llm can be given using a system prompt manager will also have a notes of the file where it will keep track of the response by the helper llm

finally we will have a token usage in these also
in the end we will compare both the systems and see which uses more tokens
for test prepare a complex query which involves search and calculator (may be more than once)
if you have doubts, then ask