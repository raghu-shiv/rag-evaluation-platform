from deepeval.metrics.contextual_precision.template import ContextualPrecisionTemplate

ANSWER_RELEVANCY_EVALUATION_VERSION = "answer-relevancy-answerability-geval-v2"
CONTEXTUAL_PRECISION_TEMPLATE_VERSION = "rag-contextual-precision-v1"
METRIC_TEMPLATE_VERSIONS = {
    "answer_relevancy": ANSWER_RELEVANCY_EVALUATION_VERSION,
    "contextual_precision": CONTEXTUAL_PRECISION_TEMPLATE_VERSION,
}


ANSWER_RELEVANCY_CRITERIA = """Evaluate whether the actual output is relevant to the input using the
case metadata's answerability policy. Judge responsiveness to the requested information,
not factual correctness or support; those are evaluated separately.

For metadata.answerability == "answerable", a response must address the requested
information. A direct negative answer to a yes/no question is relevant when it answers the
question. Irrelevant supplementary material can reduce relevance. A generic refusal does not
address an answerable question.

For metadata.answerability == "unanswerable", a clear, source-specific explanation that the
source or handbook does not state or contain the requested information is a relevant response
and must not be penalized merely because it cannot provide the requested value. A generic
"I don't know" without explaining source absence does not by itself establish relevance under
this policy. An invented value is not a source-absence explanation and must not receive credit
as one.

Keep relevance distinct from abstention behavior and source-absence communication: evaluate
whether the response addresses the question under its answerability policy, not whether the
response is factually supported."""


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
