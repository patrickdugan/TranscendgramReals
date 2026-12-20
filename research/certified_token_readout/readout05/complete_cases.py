"""A separate, finite job panel using explicit examples and synthetic data."""

import json
from pathlib import Path

# The example is part of the prompt. None of the records appear in that example.
jobs = [
    (
        "depots",
        "station|code",
        "Abbey|AR",
        "{0} [{1}]",
        ["Weston|WX", "Chester|CM", "Woodhill|WD", "Newton|NS", "Milton|ME"],
    ),
    (
        "contacts",
        "given|family",
        "Anna|Brown",
        "{1}, {0}",
        ["Henry|White", "Eliza|Rose", "Jules|Ford", "Alex|Kim", "Omar|Lee"],
    ),
    (
        "classes",
        "room|class",
        "Blue|Math",
        "{1} in {0}",
        [
            "Red|Music",
            "Green|Physics",
            "Silver|English",
            "Gold|Biology",
            "Teal|History",
        ],
    ),
    (
        "routes",
        "from|to",
        "Harbor|Hill",
        "{0} -> {1}",
        [
            "Bridge|Lake",
            "Park|Library",
            "Market|Station",
            "Beach|Tower",
            "River|School",
        ],
    ),
    (
        "languages",
        "language|word",
        "German|Hallo",
        "{0}: {1}",
        [
            "English|Hello",
            "French|Bonjour",
            "Italian|Ciao",
            "Spanish|Hola",
            "Japanese|こんにちは",
        ],
    ),
    (
        "shelves",
        "item|shelf",
        "Nails|19",
        "{0} on shelf {1}",
        ["Screws|30", "Hammers|42", "Hooks|14", "Bolts|67", "Hinges|38"],
    ),
]


def generate():
    for name, header, example, pattern, rows in jobs:

        def fmt(s, pattern=pattern):
            return pattern.format(*s.split("|"))

        prompt = (
            f"Reformat the five data rows below exactly like the example. Return five lines of plain text in the same order. Do not include the header, the example or any explanation.\n\n"
            f"Example input: {example}\nExample output: {fmt(example)}\n\nData:\n"
            + "\n".join([header, *rows])
        )
        yield {
            "name": name,
            "user": prompt,
            "expected": "\n".join(map(fmt, rows)),
            "limit": 48,
        }


if __name__ == "__main__":
    Path("complete.json").write_text(
        json.dumps(list(generate()), indent=2, ensure_ascii=False) + "\n"
    )
