"""Prompt pieces from the model's chat template (v4 cell 3). The document is compressed BEFORE the question:

    PRE + document  |  MID + question + POST + answer prefix
"""

INSTRUCTION = "Read the document below, then answer the question after it.\n\nDocument:\n<<DOC>>\n\nQuestion: <<Q>>"


def prompt_pieces(tok):
    t = tok.apply_chat_template([{"role": "user", "content": INSTRUCTION}], tokenize=False,
                                add_generation_prompt=True)
    pre, rest = t.split("<<DOC>>")
    mid, post = rest.split("<<Q>>")
    return pre, mid, post
