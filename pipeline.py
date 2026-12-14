"""Follow a decision through sparring, planning and later review."""

import dspy

from signatures import (
    InterpretIntent,
    MapAssumptions,
    IdentifyBlindSpots,
    SelectStrategy,
    ChallengeReasoning,
    DesignExperiment,
    ExtractActions,
    ReviewDecision,
)


class ShadowBox(dspy.Module):
    def __init__(self):
        super().__init__()
        self.interpret = dspy.Predict(InterpretIntent)
        self.assumptions = dspy.Predict(MapAssumptions)
        self.blindspots = dspy.Predict(IdentifyBlindSpots)
        self.strategy = dspy.Predict(SelectStrategy)
        self.challenge = dspy.Predict(ChallengeReasoning)
        self.experiment = dspy.Predict(DesignExperiment)
        self.actions = dspy.Predict(ExtractActions)
        self.review = dspy.Predict(ReviewDecision)

    def forward(self, conversation: str, mode: str = "spar") -> dspy.Prediction:
        """Both paths start by identifying the decision and the beliefs behind it."""
        if mode not in ("spar", "plan"):
            raise ValueError(
                "Choose 'spar' or 'plan'. For a retrospective use review_result()."
            )

        decision = self.interpret(conversation=conversation).decision
        bets = self.assumptions(conversation=conversation, decision=decision).bets

        if mode == "plan":
            return self.plan(conversation, decision, bets)
        return self.spar(conversation, decision, bets)

    def spar(self, conversation: str, decision: str, bets: str) -> dspy.Prediction:
        gap = self.blindspots(
            conversation=conversation, decision=decision, bets=bets
        ).gap
        approach = self.strategy(
            conversation=conversation, decision=decision, bets=bets, gap=gap
        ).approach
        question = self.challenge(
            conversation=conversation,
            decision=decision,
            bets=bets,
            gap=gap,
            approach=approach,
        ).question
        return dspy.Prediction(
            conversation=conversation,
            decision=decision,
            bets=bets,
            gap=gap,
            approach=approach,
            question=question,
        )

    def plan(self, conversation: str, decision: str, bets: str) -> dspy.Prediction:
        test = self.experiment(
            conversation=conversation, decision=decision, bets=bets
        ).test
        next_step = self.actions(
            conversation=conversation, decision=decision, test=test
        ).next_step
        return dspy.Prediction(
            conversation=conversation,
            decision=decision,
            bets=bets,
            test=test,
            next_step=next_step,
        )

    def review_result(
        self, conversation: str, decision: str, test: str
    ) -> dspy.Prediction:
        """Keep the original decision and prediction fixed when evaluating an outcome."""
        return self.review(conversation=conversation, decision=decision, test=test)
