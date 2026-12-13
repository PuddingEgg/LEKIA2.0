import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage

import agent
from demo import replay
from persona_graph import PersonaTree, decide_stage


class GraphReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.turns = dict(enumerate(replay(), 1))

    def test_analysis_and_offer_are_separate(self):
        turns = self.turns
        self.assertEqual(len(turns[2]["persona_state"]["buffer"]), 2)
        self.assertIsNone(turns[2]["transition_offer_target"])
        self.assertEqual(len(turns[3]["persona_tree"].auto_thoughts), 2)
        self.assertTrue(turns[3]["persona_tree"].case_formulation.narrative_profile)
        self.assertEqual(turns[3]["rule_stage_hint"], "education")
        self.assertEqual(turns[3]["current_cbt_stage"], "assessment")
        self.assertEqual(turns[3]["transition_offer_target"], "education")

    def test_decline_then_three_turn_cooldown(self):
        self.assertIn("user_transition_declined", self.turns[4]["stage_decision_blockers"])
        self.assertEqual(self.turns[4]["persona_state"]["buffer"], [])
        for n in (5, 6, 7):
            self.assertIn("user_transition_offer_cooldown", self.turns[n]["stage_decision_blockers"])
            self.assertIsNone(self.turns[n]["transition_offer_target"])
        self.assertEqual(self.turns[8]["transition_offer_target"], "education")
        self.assertEqual(self.turns[9]["current_cbt_stage"], "education")

    def test_progress_and_tool(self):
        self.assertTrue(self.turns[9]["education_pattern_pointed"])
        self.assertFalse(self.turns[9]["education_advice_given"])
        self.assertTrue(self.turns[10]["education_advice_given"])
        self.assertEqual(self.turns[11]["transition_offer_target"], "intervention")
        self.assertEqual(self.turns[12]["current_cbt_stage"], "intervention")
        self.assertTrue(self.turns[13]["intervention_practiced"])
        self.assertEqual(self.turns[14]["transition_offer_target"], "homework")
        self.assertEqual(self.turns[15]["homework_route_choice"], "offer_choice")
        self.assertFalse(self.turns[15]["use_tool"])
        self.assertEqual(self.turns[16]["homework_route_choice"], "practice")
        self.assertEqual(self.turns[16]["tools_used"], ["thought_record_md"])
        self.assertIn("### Thought Record", self.turns[16]["messages"][-1].content)


class TransitionTests(unittest.TestCase):
    def gate(self, answer, hint="education"):
        state = dict(current_cbt_stage="assessment", transition_offer_target="education",
                     transition_offer_last_turn=4)
        with patch.object(agent, "_judge_transition_offer_response", return_value=answer):
            return agent._apply_user_transition_gate(
                state=state, rule_stage_hint=hint, current_turn=5, reason="test", blockers=[]
            )

    def test_ambiguous_reply_keeps_invitation(self):
        stage, _, _, pending, last = self.gate("unclear")
        self.assertEqual((stage, pending, last), ("assessment", "education", 4))

    def test_acceptance_requires_current_eligibility(self):
        stage, _, blockers, pending, _ = self.gate("accept", "assessment")
        self.assertEqual(stage, "assessment")
        self.assertIn("user_transition_offer_no_longer_eligible", blockers)
        self.assertIsNone(pending)

    def test_education_requires_both_flags(self):
        for pointed, advised in [(True, False), (False, True), (False, False)]:
            decision = decide_stage(PersonaTree(), current_stage="education",
                                    education_pattern_pointed=pointed, education_advice_given=advised)
            self.assertEqual(decision.stage, "education")

    def test_close_precedes_homework_choice(self):
        result = agent.homework_gate_node({
            "messages": [HumanMessage(content="Goodbye")], "homework_choice_offer_pending": True
        })
        self.assertEqual(result["homework_route_choice"], "close")
        self.assertFalse(result["homework_choice_offer_pending"])
