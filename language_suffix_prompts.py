"""Counterbalanced question pairs with one changed token and an aligned four-token suffix."""

from language_prompts import (
    EXAMPLES, FIT_PAIRS, FRESH_PAIRS, PANELS, TEST_PAIRS, _make_panels, _prompt, _token_map,
)


SUFFIX_TEST_PAIRS = (
    ("Diana", "Marie"), ("Nancy", "Sally"), ("Rachel", "Sarah"),
    ("Susan", "Emily"), ("Molly", "Betty"), ("Paula", "Judy"),
    ("Andrew", "Anthony"), ("Brian", "Bruce"), ("Chris", "Dave"),
    ("Dennis", "Edward"), ("Graham", "Jacob"), ("Simon", "Walter"),
)


def _example_prefix(tokenizer, tokens, adjectives):
    high, low = adjectives
    solved_examples = []
    for first, second, fact_high, ask_high in EXAMPLES:
        prompt = _prompt(first, second, high if fact_high else low, high if ask_high else low)
        answer = first if fact_high == ask_high else second
        solved = prompt + " " + answer
        if tokenizer.encode(solved, add_special_tokens=False) != (
            tokenizer.encode(prompt, add_special_tokens=False) + tokens[answer]
        ):
            raise ValueError("Example answer token boundary changed: " + solved)
        solved_examples.append(solved)
    return "\n\n".join(solved_examples) + "\n\n"


def make_suffix_rows(tokenizer):
    """Return 256 fit and 384 test rows, each with its final four token IDs.

    In 'reword' only the test question frame changes. In 'age' both the subject
    of the demonstrations and the target relation change together.
    """
    demo_pairs = [(first, second) for first, second, _, _ in EXAMPLES]
    tokens = _token_map(tokenizer, (*FIT_PAIRS, *TEST_PAIRS, *FRESH_PAIRS, *demo_pairs, *SUFFIX_TEST_PAIRS))
    height, age = PANELS["height"], PANELS["age"]
    height_prefix = _example_prefix(tokenizer, tokens, height)
    age_prefix = _example_prefix(tokenizer, tokens, age)
    # The helper selects the longer question via its 'paraphrase' frame.
    specs = [
        ("height", "height", height, height_prefix),
        ("reword", "paraphrase", height, height_prefix),
        ("age", "age", age, age_prefix),
        ("bare", "height", height, ""),
    ]
    rows = []
    for pairs, is_fit in [(FIT_PAIRS, True), (SUFFIX_TEST_PAIRS, False)]:
        for condition, frame, adjectives, prefix in specs:
            panel = condition
            if is_fit:
                panel = "fit" if condition == "height" else "fit_" + condition
            block = _make_panels(tokenizer, tokens, [(frame, pairs, adjectives, prefix)])
            for row in block:
                row["panel"] = panel
            rows.extend(block)
    tail = tokenizer.encode("?\nAnswer:", add_special_tokens=False)
    if len(tail) != 3:
        raise ValueError("Expected three tokens after each question adjective")
    # _make_panels orders questions in high/low pairs for each fixed fact.
    for high_row, low_row in zip(rows[::2], rows[1::2], strict=True):
        high_ids, low_ids = [tokenizer.encode(row["prompt"], add_special_tokens=False)
                             for row in (high_row, low_row)]
        if not (high_ids[:-4] == low_ids[:-4] and high_ids[-3:] == low_ids[-3:] == tail):
            raise ValueError("Question tokens do not align around the final adjective")
        adjectives = age if high_row["panel"] in ("age", "fit_age") else height
        for row, ids, word in zip((high_row, low_row), (high_ids, low_ids), adjectives):
            if tokenizer.encode(" " + word, add_special_tokens=False) != ids[-4:-3]:
                raise ValueError("The changed adjective must occupy exactly one token")
            row["suffix_ids"] = ids[-4:]
    return rows
