"""主图装配：intake → recall → planner → workers → reviewer（驳回则回炉 planner）→ writer → compact?"""

from langgraph.graph import END, START, StateGraph

from agent.nodes.compact import compact_node, should_compact
from agent.nodes.intake import intake_node
from agent.nodes.planner import planner_node
from agent.nodes.recall import recall_node
from agent.nodes.reviewer import reviewer_node, route_after_review
from agent.nodes.writer import writer_node
from agent.nodes.workers import build_worker_agents, make_workers_node
from agent.state import AgentContext, AgentState


def build_graph(checkpointer=None, store=None):
    worker_agents = build_worker_agents(store)

    workflow = StateGraph(AgentState, context_schema=AgentContext)
    workflow.add_node("intake", intake_node)
    workflow.add_node("recall", recall_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("workers", make_workers_node(worker_agents))
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("compact", compact_node)

    workflow.add_edge(START, "intake")
    workflow.add_edge("intake", "recall")
    workflow.add_edge("recall", "planner")
    workflow.add_edge("planner", "workers")
    workflow.add_edge("workers", "reviewer")
    workflow.add_conditional_edges(
        "reviewer", route_after_review, {"planner": "planner", "writer": "writer"}
    )
    workflow.add_conditional_edges(
        "writer", should_compact, {"compact": "compact", "end": END}
    )
    workflow.add_edge("compact", END)

    return workflow.compile(checkpointer=checkpointer, store=store)
