
from typing import TypedDict
from langgraph.graph import END, StateGraph

class State(TypedDict):
    number : int

def double(state: State) -> dict:
    print("in DOUBLE")
    print(state["number"])
    return {"number": state["number"] * 2}

def finish(state: State) -> dict:
    print("in FINISH")
    print(state["number"])
    return {"number": state["number"]}

def decision(state: State) -> str:
    if state["number"] < 100:
        return "double"
    else:
        return "finish"

builder = StateGraph(State)
builder.add_node("double", double)
builder.add_node("finish", finish)

# entry point
builder.set_entry_point("double")

builder.add_conditional_edges(
    "double",
    decision,
    {
        "double": "double",
        "finish": "finish"
    }
)

builder.add_edge("finish", END)

if __name__ == "__main__":
    graph = builder.compile()
    result = graph.invoke({"number": 5})
    print (result)


    ssss