"""
search_engine.py
Natural-language query parser and smart database search for Visual Memory Assistant.
Translates conversational queries like "When did I last see my bottle?" or
"Find images containing a mobile phone" into normalized object search terms.
"""

from __future__ import annotations

import re
from typing import Any

from database import search_memories_by_terms

STOP_WORDS = {
    "a", "an", "all", "anyone", "are", "around", "at", "before", "can",
    "carried", "carry", "contain", "containing", "did", "do", "enter",
    "entered", "find", "for", "get", "happen", "happened", "have", "i",
    "image", "images", "in", "interact", "interacted", "is", "it", "keep",
    "kept", "last", "leave", "left", "locate", "located", "look", "looking",
    "me", "memories", "memory", "move", "moved", "my", "of", "on", "photo",
    "photos", "pic", "pick", "picked", "pics", "picture", "pictures", "place",
    "placed", "please", "put", "recent", "recently", "room", "saw", "search",
    "see", "seen", "show", "someone", "that", "the", "there", "time", "today",
    "touch", "touched", "up", "was", "were", "what", "when", "where", "which",
    "who", "with", "yesterday", "you",
}

# Maps common everyday terms to pretrained YOLO (COCO) class labels
SYNONYM_MAP: dict[str, list[str]] = {
    "mobile": ["cell phone", "mobile phone"],
    "mobile phone": ["cell phone", "mobile phone"],
    "phone": ["cell phone", "mobile phone", "telephone"],
    "smartphone": ["cell phone", "mobile phone"],
    "iphone": ["cell phone", "mobile phone"],
    "android": ["cell phone", "mobile phone"],
    "cellphone": ["cell phone", "mobile phone"],
    "water bottle": ["bottle"],
    "flask": ["bottle"],
    "mug": ["cup", "coffee cup", "mug"],
    "coffee": ["cup", "coffee cup", "mug"],
    "tea": ["cup", "coffee cup", "tea"],
    "notebook": ["laptop", "book", "notebook"],
    "notepad": ["book", "notepad"],
    "macbook": ["laptop"],
    "computer": ["laptop", "tv"],
    "pc": ["laptop", "tv"],
    "television": ["tv"],
    "screen": ["tv", "laptop"],
    "monitor": ["tv"],
    "bag": ["backpack", "handbag", "suitcase"],
    "purse": ["handbag"],
    "luggage": ["suitcase"],
    "sofa": ["couch"],
    "bike": ["bicycle"],
    "cycle": ["bicycle"],
    "motorbike": ["motorcycle"],
    "specs": ["glasses", "sunglasses"],
    "spectacles": ["glasses", "sunglasses"],
    "eyeglasses": ["glasses", "sunglasses"],
    "sunglasses": ["glasses", "sunglasses"],
    "key": ["key", "keys"],
    "keys": ["key", "keys"],
    "watch": ["clock", "watch", "alarm clock"],
    "alarm": ["alarm clock", "clock"],
    "pen": ["pen", "pencil"],
    "pencil": ["pen", "pencil"],
    "camera": ["camera"],
}

LAST_SEEN_TRIGGERS = ("when", "last see", "last saw", "last time", "latest", "most recent")


def _singularize(word: str) -> str:
    """Lightweight singularization for common English plurals."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and word[:-2].endswith(("sh", "ch", "x", "z", "s")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def parse_search_query(raw_query: str) -> dict[str, Any]:
    """
    Extract normalized search terms and query intent from a user's text query.

    Returns:
        {
            "raw_query": str,
            "intent": "last_seen" | "search",
            "keywords": list[str],
            "search_terms": list[str],
        }
    """
    cleaned = re.sub(r"[^\w\s-]", " ", raw_query.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    intent = "last_seen" if any(t in cleaned for t in LAST_SEEN_TRIGGERS) else "search"

    tokens = [tok for tok in cleaned.split(" ") if tok and tok not in STOP_WORDS]

    keywords: list[str] = []
    search_terms: list[str] = []

    def add_term(term: str, target_list: list[str]) -> None:
        if term and term not in target_list:
            target_list.append(term)

    # Check multi-word phrases first (e.g., "mobile phone", "water bottle")
    phrase = " ".join(tokens)
    if phrase in SYNONYM_MAP:
        add_term(phrase, keywords)
        for mapped in SYNONYM_MAP[phrase]:
            add_term(mapped, search_terms)

    for tok in tokens:
        add_term(tok, keywords)
        add_term(tok, search_terms)

        singular = _singularize(tok)
        if singular != tok:
            add_term(singular, search_terms)

        for candidate in (tok, singular):
            if candidate in SYNONYM_MAP:
                for mapped in SYNONYM_MAP[candidate]:
                    add_term(mapped, search_terms)

    return {
        "raw_query": raw_query.strip(),
        "intent": intent,
        "keywords": keywords,
        "search_terms": search_terms,
    }


def execute_memory_search(user_id: int, raw_query: str) -> dict[str, Any]:
    """Run smart search over the user's MySQL visual memories and build a summary."""
    parsed = parse_search_query(raw_query)
    if not parsed["search_terms"]:
        return {
            **parsed,
            "results": [],
            "answer": "Please enter an object name or question (e.g., 'Find my laptop' or 'When did I last see my bottle?').",
        }

    results = search_memories_by_terms(user_id, parsed["search_terms"])
    if not results:
        label = ", ".join(parsed["keywords"]) or raw_query
        return {
            **parsed,
            "results": [],
            "answer": f"No visual memories found containing '{label}'. Try uploading an image or searching another object.",
        }

    latest = results[0]
    latest_date = latest["upload_date"].strftime("%b %d, %Y at %I:%M %p")
    matched_names = [
        obj["object_name"]
        for obj in latest.get("objects", [])
        if any(term in obj["object_name"].lower() for term in parsed["search_terms"])
    ]
    matched_label = matched_names[0] if matched_names else ", ".join(parsed["keywords"])

    if parsed["intent"] == "last_seen":
        answer = (
            f"You last saw '{matched_label}' on {latest_date} "
            f"({len(results)} matching {'memory' if len(results) == 1 else 'memories'} found)."
        )
    else:
        answer = (
            f"Found {len(results)} {'memory' if len(results) == 1 else 'memories'} "
            f"matching '{matched_label}'. Most recent: {latest_date}."
        )

    return {
        **parsed,
        "results": results,
        "answer": answer,
    }
