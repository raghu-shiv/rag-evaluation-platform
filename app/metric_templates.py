from deepeval.metrics.answer_relevancy.template import AnswerRelevancyTemplate
from deepeval.metrics.contextual_precision.template import ContextualPrecisionTemplate

ANSWER_RELEVANCY_TEMPLATE_VERSION = "rag-answer-relevancy-v1"
CONTEXTUAL_PRECISION_TEMPLATE_VERSION = "rag-contextual-precision-v1"
METRIC_TEMPLATE_VERSIONS = {
    "answer_relevancy": ANSWER_RELEVANCY_TEMPLATE_VERSION,
    "contextual_precision": CONTEXTUAL_PRECISION_TEMPLATE_VERSION,
}


class RAGAnswerRelevancyTemplate(AnswerRelevancyTemplate):
    """Answer relevance rubric for negative answers, abstentions, and compound questions."""

    @staticmethod
    def generate_verdicts(input: str, statements: str, multimodal: bool = False) -> str:
        multimodal_note = (
            "Treat visible image content as evidence only when it is clear.\n"
            if multimodal
            else ""
        )
        return f"""Decide whether each answer statement is relevant to the user's question.

Relevance means that a statement responds to any part of the question. Judge relevance,
not factual correctness; correctness and faithfulness are evaluated separately.

Rules:
- A direct negative answer to a yes/no question is relevant when it answers that question.
- A prohibition or a statement that something is not offered is relevant when asked whether
  it is allowed or offered. Do not call it irrelevant because its polarity is negative.
- For a question with multiple parts, a statement addressing any requested part is relevant.
- When the source explicitly says a requested detail is not specified, an answer explaining
  that source absence is relevant to the question. A generic refusal is not evidence that the
  source lacks the information.
- Mark a statement irrelevant only when it addresses none of the requested parts and does
  not help answer the question. Irrelevant supplementary content can still be marked no.
- Do not treat a correct answer as irrelevant merely because it contradicts a false premise
  in the question.

{multimodal_note}Return exactly one verdict per statement. Use only "yes", "no", or "idk".
Include a concise reason only for "no" or "idk". Return valid JSON only, in this shape:
{{"verdicts": [{{"verdict": "yes"}}, {{"verdict": "no", "reason": "unrelated"}}]}}

Question:
{input}

Answer statements:
{statements}

JSON:
"""


class RAGContextualPrecisionTemplate(ContextualPrecisionTemplate):
    """Context-node relevance rubric that does not mistake a long node for an irrelevant one."""

    @staticmethod
    def generate_verdicts(
        input: str,
        expected_output: str,
        retrieval_context: list[str],
        multimodal: bool = False,
    ) -> str:
        node_lines = "\n".join(
            f"Node {index}: {context}" for index, context in enumerate(retrieval_context, 1)
        )
        multimodal_note = (
            "Treat clearly visible image content as evidence.\n" if multimodal else ""
        )
        return f"""Judge whether each retrieved context node is useful evidence for the
expected answer.

Rules:
- Judge each node as a whole. A node is relevant when it contains material evidence for any
  requested answer fact, even if it also contains unrelated handbook information.
- A node containing the exact answer-bearing sentence is relevant; do not mark it irrelevant
  because surrounding text is unrelated or because only one node was retrieved.
- Negative facts, prohibitions, and explicit statements that the source does not specify a
  requested detail are relevant when they support the expected answer.
- For compound questions, evidence for any requested part makes the node relevant.
- Mark a node irrelevant only when it contains no material evidence supporting the expected
  answer. Do not infer irrelevance from negative polarity or from the topic alone.
- Do not rank or score statements inside a node. This metric evaluates the ranking of nodes.

{multimodal_note}Return exactly one JSON object per node, in the same order. Use only "yes" or
"no" for verdict. Include a concise reason and quote supporting or missing evidence. Return
valid JSON only, in this shape:
{{"verdicts": [{{"verdict": "yes", "reason": "contains the requested fact"}}]}}

Question:
{input}

Expected answer:
{expected_output}

Ranked retrieval contexts:
{node_lines}

JSON:
"""
