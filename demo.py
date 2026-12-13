"""Replay a synthetic conversation through the compiled graph without API calls."""

import io
from contextlib import redirect_stdout
from unittest.mock import patch

from langchain_core.messages import HumanMessage

import agent
from persona_graph import AutoThought, ClinicalSnapshot, ExtractedMarkers, SynthesisResult

# The model outputs are scripted. The buffer, state transitions and tool run normally.
TURNS = [
    ("My teammate hasn't replied.", "When did you send it?"),
    ("Yesterday. I think my draft was terrible.", "What else went through your mind?"),
    ("Maybe they're upset with me.", "Would you like to hear what I noticed?"),
    ("Not yet. I want to talk more.", "What part is hardest to sit with?"),
    ("The waiting.", "How did you spend the morning?"),
    ("I kept refreshing the page.", "What were you hoping to see?"),
    ("Just a quick acknowledgment.", "A short reply would have meant a lot."),
    ("Why am I so stuck on it?", "Can I share a thought about the silence?"),
    ("Yes, go ahead.", "You read a delay as a verdict on your work."),
    ("What could I do?", "You could send a short check-in about timing."),
    ("That could help.", "Want to practice the message here?"),
    ("Let's try a message.", "What would you write to your teammate?"),
    ("Did you get a chance to read the draft?", "That asks for an update without assuming blame."),
    ("It sounds doable.", "Would you like something to try after this chat?"),
    ("Yes, please.", "Explore a next step or use a thought record?"),
    ("A thought record.", "Try writing down one specific event."),
]


class ScriptedModel:
    def __init__(self):
        self.turn = 0

    def with_structured_output(self, schema, **kwargs):
        class Response:
            def invoke(_, messages):
                return self.output(schema)
        return Response()

    def output(self, schema):
        if schema is ExtractedMarkers:
            thoughts = [
                AutoThought(content="My draft was terrible.", turn_id=1),
                AutoThought(content="They're upset with me.", turn_id=2),
            ] if self.turn == 3 else []
            return schema(snapshot=ClinicalSnapshot(), auto_thoughts=thoughts)
        if schema is SynthesisResult:
            return schema(thought_clusters=[], narrative_profile="Waiting for feedback on a draft.")
        if schema is agent.TransitionOfferDecision:
            return schema(decision="decline" if self.turn == 4 else "accept")
        if schema is agent.HomeworkChoiceDecision:
            return schema(choice="practice")
        reply = TURNS[self.turn - 1][1]
        if schema is agent.EducationResponse:
            return schema(reply=reply, pointed_out_pattern=True, gave_concrete_advice=self.turn == 10)
        if schema is agent.InterventionResponse:
            return schema(reply=reply, user_confirmed_target=True, user_practiced_and_reflected=self.turn == 13)
        if schema is agent.AffectReply:
            return schema(reply=reply, affect="warm")
        raise AssertionError(f"Unexpected model schema: {schema}")


def replay():
    model = ScriptedModel()
    state = {"messages": []}
    trace = []
    with (
        patch.object(agent, "CBT_LLM_PROVIDER", "deepseek"),
        patch.object(agent, "_classify_assessment_problem", return_value=True),
        patch.object(agent, "_get_llm_api_key", return_value="offline"),
        patch("persona_graph.nodes._get_llm_api_key", return_value="offline"),
        patch.object(agent, "ChatOpenAI", return_value=model),
        patch("persona_graph.nodes.ChatOpenAI", return_value=model),
        redirect_stdout(io.StringIO()),
    ):
        for turn, (message, _) in enumerate(TURNS, 1):
            model.turn = turn
            state = agent.graph.invoke({
                **state, "messages": [*state["messages"], HumanMessage(content=message)]
            })
            if state.get("error"):
                raise RuntimeError(state["error"])
            trace.append(state)
    return trace


if __name__ == "__main__":
    print("Offline replay · synthetic inputs and scripted model outputs")
    print("Turn  Stage          Rule hint      Invitation     Decision")
    for i, state in enumerate(replay(), 1):
        print(f"{i:>4}  {state['current_cbt_stage']:<14} {state['rule_stage_hint']:<14} "
              f"{state.get('transition_offer_target') or '-':<14} "
              f"{state.get('homework_gate_reason') or state['stage_decision_reason']}")
    print()
    print(state["messages"][-1].content)
