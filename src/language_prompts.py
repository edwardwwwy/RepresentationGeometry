"""Fixed, counterbalanced prompts for a comparative-question intervention."""

# Each name appears in just one pair. Both orders and both fact polarities
# make either person the correct answer equally often in every test panel.
FIT_PAIRS = (
    ("Alice", "Emma"), ("Carol", "Grace"), ("Kate", "Mary"), ("Anna", "Jane"),
    ("Ben", "David"), ("Frank", "Henry"), ("Jack", "Luke"), ("Paul", "Bill"),
)
TEST_PAIRS = (
    ("Clara", "Helen"), ("Julia", "Laura"), ("Nina", "Rose"), ("Vera", "Amy"),
    ("Jill", "Lily"), ("Lisa", "Lucy"), ("Daniel", "Fred"), ("George", "Ian"),
    ("Kevin", "Mark"), ("Oscar", "Peter"), ("Sam", "Tom"), ("Bob", "Eric"),
)

# The second experiment uses fresh test identities and four fixed exemplars.
FRESH_PAIRS = (
    ("Fiona", "Mara"), ("Nora", "Rita"), ("Sara", "Wendy"), ("Beth", "Ellen"),
    ("Leah", "Penny"), ("Tina", "Zoe"), ("Gary", "Harry"), ("Max", "Nick"),
    ("Owen", "Ray"), ("Ryan", "Scott"), ("Sean", "Tony"), ("Adam", "Alan"),
)
# First name, second name, fact says taller, question asks for taller.
EXAMPLES = (
    ("Eva", "Ivy", True, True),
    ("Carl", "Hugo", False, True),
    ("Anne", "Ruth", True, False),
    ("Joel", "Neil", False, False),
)

# The paraphrase changes only the question frame. Age and speed change only
# the adjective pair. All five panels terminate at the same answer delimiter.
PANELS = {
    "fit": ("taller", "shorter"),
    "height": ("taller", "shorter"),
    "paraphrase": ("taller", "shorter"),
    "age": ("older", "younger"),
    "speed": ("faster", "slower"),
}


def _prompt(first, second, fact_word, question_word, paraphrase=False):
    question = f"Who is {question_word}?"
    if paraphrase:
        question = f"Of these two people, which one is {question_word}?"
    return f"{first} is {fact_word} than {second}.\nQuestion: {question}\nAnswer:"


def _token_map(tokenizer, pairs):
    names = [name for pair in pairs for name in pair]
    if len(set(names)) != len(names):
        raise ValueError("Every name must occur in only one pair.")
    tokens = {name: tokenizer.encode(" " + name, add_special_tokens=False) for name in names}
    if any(len(ids) != 1 for ids in tokens.values()):
        raise ValueError("Each candidate name must be one leading-space token.")
    if len({ids[0] for ids in tokens.values()}) != len(names):
        raise ValueError("Candidate names must have distinct token IDs.")
    return tokens


def _make_panels(tokenizer, tokens, specifications):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    answer_end = encode("Answer:")[-1]
    rows = []
    for panel, pairs, (high, low), prefix in specifications:
        for pair in pairs:
            for order, (first, second) in enumerate((pair, pair[::-1])):
                for fact_high in (True, False):
                    high_name, low_name = (first, second) if fact_high else (second, first)
                    for ask_high in (True, False):
                        prompt = prefix + _prompt(
                            first, second, high if fact_high else low,
                            high if ask_high else low, paraphrase=panel == "paraphrase",
                        )
                        ids = encode(prompt)
                        if ids[-1] != answer_end or any(
                            encode(prompt + " " + name) != ids + tokens[name] for name in pair
                        ):
                            raise ValueError("Answer token boundary changed: " + prompt)
                        rows.append(dict(
                            panel=panel, pair="/".join(pair), order=order,
                            fact_high=fact_high, ask_high=ask_high, prompt=prompt,
                            high_name=high_name, low_name=low_name,
                            high_id=tokens[high_name][0], low_id=tokens[low_name][0],
                        ))
    return rows


def make_rows(tokenizer):
    """Make 64 direction-estimation and four times 96 held-out prompts.

    high_name is the taller, older, or faster person according to this fact,
    regardless of which end of the relation the question asks for.
    """
    tokens = _token_map(tokenizer, (*FIT_PAIRS, *TEST_PAIRS))
    specs = [(panel, FIT_PAIRS if panel == "fit" else TEST_PAIRS, adjectives, "")
             for panel, adjectives in PANELS.items()]
    return _make_panels(tokenizer, tokens, specs)


def solved_example_prefix(tokenizer, tokens, adjectives):
    """Build the same four balanced demonstrations for the requested relation."""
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


def make_demonstration_rows(tokenizer):
    """Fit with solved examples; compare the same fresh target prompts with/without them."""
    example_pairs = [(first, second) for first, second, _, _ in EXAMPLES]
    tokens = _token_map(tokenizer, (*FIT_PAIRS, *TEST_PAIRS, *FRESH_PAIRS, *example_pairs))
    height = PANELS["height"]
    prefix = solved_example_prefix(tokenizer, tokens, height)
    specs = [("fit", FIT_PAIRS, height, prefix),
             ("bare", FRESH_PAIRS, height, ""), ("demo", FRESH_PAIRS, height, prefix)]
    return _make_panels(tokenizer, tokens, specs)
