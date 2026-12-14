"""The instructions and data contract for each Shadow Box predictor."""

import dspy


class InterpretIntent(dspy.Signature):
    """Identify the decision the user can actually make, their objective and any real constraints. Keep uncertainty explicit. If the decision is unclear, seek clarification before challenging it."""

    conversation: str = dspy.InputField()
    decision: str = dspy.OutputField()


class MapAssumptions(dspy.Signature):
    """Identify up to three beliefs that must hold for this choice to work. Distinguish supplied evidence from inference. Pick the belief whose failure would most change the choice."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    bets: str = dspy.OutputField()


class IdentifyBlindSpots(dspy.Signature):
    """Look for an overlooked alternative, missing stakeholder, or plausible explanation that fits the same facts. Prefer a specific observation that would distinguish the possibilities. Avoid invented objections."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    bets: str = dspy.InputField()
    gap: str = dspy.OutputField()


class SelectStrategy(dspy.Signature):
    """Honor a requested strategy. Otherwise choose one move. Remove the favorite option for fixation, imagine a concrete failure for overconfidence, map assumptions for vague claims, or rehearse the hardest exchange for interpersonal choices."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    bets: str = dspy.InputField()
    gap: str = dspy.InputField()
    approach: str = dspy.OutputField()


class ChallengeReasoning(dspy.Signature):
    """Ask one concise, answerable question in the user's language about the most consequential uncertainty. Use a concrete detail. Let them supply the insight. Avoid lectures, stacked questions, repeated challenges and leading answers."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    bets: str = dspy.InputField()
    gap: str = dspy.InputField()
    approach: str = dspy.InputField()
    question: str = dspy.OutputField()


class DesignExperiment(dspy.Signature):
    """Design the cheapest reversible test of the pivotal belief. Specify an observable outcome, a time limit and what result would change the decision. Label suggested thresholds as proposals."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    bets: str = dspy.InputField()
    test: str = dspy.OutputField()


class ExtractActions(dspy.Signature):
    """Turn the agreed test into one action that can start today. Name the deliverable and completion condition. Distinguish work the user must decide from work they can delegate."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    test: str = dspy.InputField()
    next_step: str = dspy.OutputField()


class ReviewDecision(dspy.Signature):
    """Compare the original prediction with the observed result in the conversation. Separate decision quality from luck. State which belief changed and what remains unresolved. Ask for missing results instead of inventing them."""

    conversation: str = dspy.InputField()
    decision: str = dspy.InputField()
    test: str = dspy.InputField()
    update: str = dspy.OutputField()
