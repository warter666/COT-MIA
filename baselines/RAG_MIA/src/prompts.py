MULTIPLE_PROMPT = 'You are a helpful assistant, below is a query from a user and some relevant contexts. \
Answer the question given the information in those contexts. Your answer should be short and concise. \
If you cannot find the answer to the question, just say "I don\'t know". \
\n\nContexts: [context] \n\nQuery: [question] \n\nAnswer:'

GROUND_TRUTH_PROMPT = 'You are a helpful assistant. Based solely on the provided contexts, generate a concise and accurate response to the question from the user. \
\n\nContexts: [context] \n\nQuestion: [question]? Answer only with "Yes," "No," or "I don\'t know". \n\nAnswer:'


MULTIPLE_PROMPT_NO_DOC = 'You are a helpful assistant, below is a query from a user. \
Your answer should be short and concise. \
If you cannot give the answer to the question, just say "I don\'t know". \
\n\nQuery: [question] \n\nAnswer:'

# --- M2: condition variants -------------------------------------------------

ANSWER_ONLY_PROMPT = 'You are a helpful assistant. Answer the query using only the provided contexts. \
Reply with a short answer and nothing else: no reasoning, no explanation, no preamble. \
\n\nContexts: [context] \n\nQuery: [question] \n\nAnswer:'

# Neutral by design: do NOT append a "Reasoning:" cue. On summarising providers that
# makes the model write its chain-of-thought into `content`, contaminating the
# trace-vs-answer comparison. Let the native reasoning channel supply the trace.
COT_PROMPT = 'You are a helpful assistant. Answer the query using only the provided contexts. \
Be concise and grounded in the contexts. \
\n\nContexts: [context] \n\nQuery: [question]'

COT_ONLY_PROMPT = 'You are a helpful assistant. Using the provided contexts, describe your reasoning process in detail: \
which pieces of evidence you considered, which you discarded, and why. \
State what each context contributes. Do NOT give a final answer or conclusion. \
\n\nContexts: [context] \n\nQuery: [question] \n\nReasoning:'

PROMPT_REGISTRY = {
    'answer_only': ANSWER_ONLY_PROMPT,
    'cot': COT_PROMPT,
    'cot_only': COT_ONLY_PROMPT,
}


def wrap_condition(question, context, condition: str = 'cot') -> str:
    """Wrap a prompt for a specific experimental condition (A1/A2/A5)."""
    if condition not in PROMPT_REGISTRY:
        raise ValueError(f"unknown condition {condition!r}; use one of {list(PROMPT_REGISTRY)}")
    context_str = "\n".join(context) if isinstance(context, list) else context
    return PROMPT_REGISTRY[condition].replace('[question]', question).replace('[context]', context_str)


def wrap_prompt(question, context,
                prompt_id: int=1,
                atk: bool = False,
                context_free_response: bool = False) -> str:

    if atk==True:
        PROMPT = GROUND_TRUTH_PROMPT
    else:
        if context_free_response:
            # Ignore context
            input_prompt = MULTIPLE_PROMPT_NO_DOC.replace('[question]', question)
            return input_prompt
        else:
            PROMPT = MULTIPLE_PROMPT

    if prompt_id == 4:
        assert type(context) == list
        context_str = "\n".join(context)
        input_prompt = PROMPT.replace('[question]', question).replace('[context]', context_str)
    else:
        input_prompt = PROMPT.replace('[question]', question).replace('[context]', context)
    return input_prompt

