"""
qa_engine.py
Evidence-grounded conversational Question Answering engine for Visual Memory Assistant.
Retrieves real object states, movement events, person interactions, and static
memories from MySQL and builds deterministic, honest answers without guessing.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any

import database as db
from search_engine import parse_search_query


TIME_PATTERN = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", re.IGNORECASE)


def _fmt_dt(dt: Any) -> str:
    if isinstance(dt, datetime):
        return dt.strftime("%I:%M %p on %b %d, %Y").lstrip("0")
    return str(dt)


def _extract_hour(query: str) -> int | None:
    match = TIME_PATTERN.search(query)
    if not match:
        return None
    hour = int(match.group(1))
    meridiem = (match.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    if 0 <= hour <= 23:
        return hour
    return None


def answer_question(user_id: int, raw_question: str) -> dict[str, Any]:
    """
    Interpret user's natural-language question, query MySQL evidence tables,
    and synthesize a grounded response citing timestamps, zones, and actors.
    """
    question = raw_question.strip()
    lower = question.lower()
    if not question:
        return {
            "question": "",
            "intent": "empty",
            "answer": "Ask a question like 'Where are my keys?', 'What objects were moved today?', or 'Who entered the room?'.",
            "evidence": [],
        }

    # 1. "Who entered the room?" / person activity queries
    if any(k in lower for k in ("who entered", "anyone enter", "who came", "who was in", "person entered")):
        per_evts = db.get_person_events(user_id, limit=20)
        entries = [e for e in per_evts if e["event_type"] in ("entered_room", "left_room")]
        if not entries:
            return {
                "question": question,
                "intent": "person_entry",
                "answer": "No room entry or exit events have been recorded yet. Start live monitoring to track anonymous room activity.",
                "evidence": [],
            }
        latest = entries[0]
        unique_actors = sorted({e["anonymous_person_track_id"] for e in entries})
        summary_lines = [
            f"{e['anonymous_person_track_id']} {e['event_type'].replace('_', ' ')} near {e.get('location_zone') or 'the room'} at {_fmt_dt(e['timestamp'])}"
            for e in entries[:5]
        ]
        answer = (
            f"Note: For privacy, people are tracked anonymously without facial recognition. "
            f"Recorded {len(entries)} entry/exit event(s) involving {', '.join(unique_actors)}. "
            f"Most recent: {summary_lines[0]}."
        )
        return {
            "question": question,
            "intent": "person_entry",
            "answer": answer,
            "details": summary_lines,
            "evidence": entries[:6],
        }

    # 2. "What objects were moved today?"
    if "moved today" in lower or ("what" in lower and "moved" in lower and "today" in lower):
        moved = db.query_moved_today(user_id)
        if not moved:
            return {
                "question": question,
                "intent": "moved_today",
                "answer": "No confirmed object movements have been recorded today.",
                "evidence": [],
            }
        lines = [
            f"{m['object_name'].title()} moved from {m.get('previous_location') or 'previous zone'} to {m['current_location']} at {_fmt_dt(m['timestamp'])}"
            for m in moved
        ]
        return {
            "question": question,
            "intent": "moved_today",
            "answer": f"{len(moved)} confirmed object movement(s) recorded today: " + "; ".join(lines[:4]) + ".",
            "details": lines,
            "evidence": moved[:8],
        }

    # 3. "What happened around 10 AM?"
    if any(k in lower for k in ("around", "what happened", "at ")) and _extract_hour(lower) is not None:
        hour = _extract_hour(lower)
        assert hour is not None
        window = db.query_events_by_time_window(user_id, hour, window_minutes=45)
        obj_evts = window["object_events"]
        per_evts = window["person_events"]
        if not obj_evts and not per_evts:
            hour_label = datetime.strptime(f"{hour:02d}:00", "%H:%M").strftime("%I:%M %p").lstrip("0")
            return {
                "question": question,
                "intent": "time_window",
                "answer": f"No recorded object or person activity was found around {hour_label}.",
                "evidence": [],
            }
        parts = []
        for e in obj_evts[:4]:
            if e["event_type"] == "moved":
                parts.append(f"{e['object_name']} moved from {e.get('previous_location') or 'unknown'} to {e['current_location']} at {_fmt_dt(e['timestamp'])}")
            else:
                parts.append(f"{e['object_name']} {e['event_type']} at {e['current_location']} ({_fmt_dt(e['timestamp'])})")
        for p in per_evts[:4]:
            obj_txt = f" with {p['associated_object_name']}" if p.get("associated_object_name") else ""
            parts.append(f"{p['anonymous_person_track_id']} {p['event_type'].replace('_', ' ')}{obj_txt} at {_fmt_dt(p['timestamp'])}")
        return {
            "question": question,
            "intent": "time_window",
            "answer": "Recorded activity near that time: " + "; ".join(parts) + ".",
            "details": parts,
            "evidence": (obj_evts + per_evts)[:8],
        }

    # 4. Object-specific queries ("Where are my keys?", "When was my laptop moved?",
    #    "Where was the bottle before?", "Did anyone interact with my bag?")
    parsed = parse_search_query(question)
    terms = parsed["search_terms"]
    if not terms:
        return {
            "question": question,
            "intent": "unknown",
            "answer": "Could not identify an object or time window in your question. Try asking about a specific item like 'Where are my keys?'.",
            "evidence": [],
        }

    data = db.query_object_qa(user_id, terms)
    states = data["states"]
    events = data["events"]
    interactions = data["interactions"]
    memories = data["memories"]
    label = ", ".join(parsed["keywords"]) or terms[0]

    # 4a. Interaction question ("Did anyone interact with my bag?")
    if any(k in lower for k in ("interact", "touch", "pick", "carry", "who moved", "anyone")):
        if interactions:
            latest_int = interactions[0]
            obj_label = latest_int.get("associated_object_name") or label
            lines = [
                f"{i['anonymous_person_track_id']} was observed {i['event_type'].replace('_', ' ')} {i.get('associated_object_name') or label} at {_fmt_dt(i['timestamp'])} ({i['confidence_score']*100:.0f}% confidence)"
                for i in interactions[:4]
            ]
            return {
                "question": question,
                "intent": "interaction",
                "answer": f"Yes — {lines[0]}.",
                "details": lines,
                "evidence": interactions[:6],
            }
        if events:
            moved_evts = [e for e in events if e["event_type"] == "moved"]
            if moved_evts:
                m = moved_evts[0]
                return {
                    "question": question,
                    "intent": "interaction",
                    "answer": (
                        f"Your {m['object_name']} moved from {m.get('previous_location') or 'unknown'} to {m['current_location']} at {_fmt_dt(m['timestamp'])}, "
                        f"but visual evidence was inconclusive to attribute the movement to a specific anonymous person."
                    ),
                    "evidence": moved_evts[:4],
                }
        return {
            "question": question,
            "intent": "interaction",
            "answer": f"No confirmed human interaction with '{label}' has been recorded.",
            "evidence": [],
        }

    # 4b. "Where was X before?" / "When was X moved?"
    if "before" in lower or ("when" in lower and "moved" in lower) or "history" in lower:
        moved_evts = [e for e in events if e["event_type"] == "moved"]
        if moved_evts:
            m = moved_evts[0]
            answer = (
                f"Your {m['object_name']} was moved from {m.get('previous_location') or 'an unmapped area'} "
                f"to {m['current_location']} at {_fmt_dt(m['timestamp'])} ({m['confidence_score']*100:.0f}% confidence)."
            )
            return {
                "question": question,
                "intent": "movement_history",
                "answer": answer,
                "evidence": moved_evts[:6],
            }
        if states and states[0].get("previous_location"):
            st = states[0]
            return {
                "question": question,
                "intent": "movement_history",
                "answer": f"Before {st['current_location']}, your {st['object_name']} was recorded at {st['previous_location']}.",
                "evidence": states[:4],
            }
        return {
            "question": question,
            "intent": "movement_history",
            "answer": f"I could not determine a previous location or movement event for '{label}' because no zone transition has been recorded yet.",
            "evidence": events[:4] or states[:4],
        }

    # 4c. Default "Where are my keys?" / "Where did I last keep my wallet?"
    if states or events:
        if states:
            st = states[0]
            answer = (
                f"Your {st['object_name']} was last detected on {st['current_location']} "
                f"at {_fmt_dt(st['last_seen_timestamp'])} (status: {st['tracking_status']}, "
                f"{st['confidence_score']*100:.0f}% confidence)."
            )
            moved_evts = [e for e in events if e["event_type"] == "moved"]
            if moved_evts:
                m = moved_evts[0]
                if m.get("previous_location"):
                    answer += f" Before that, it was detected on {m['previous_location']}."
            elif st.get("previous_location"):
                answer += f" Before that, it was detected on {st['previous_location']}."
            return {
                "question": question,
                "intent": "object_location",
                "answer": answer,
                "evidence": (events[:4] or states[:4]),
            }

        latest_ev = events[0]
        return {
            "question": question,
            "intent": "object_location",
            "answer": (
                f"Your {latest_ev['object_name']} was last recorded ({latest_ev['event_type']}) "
                f"at {latest_ev['current_location']} at {_fmt_dt(latest_ev['timestamp'])}."
            ),
            "evidence": events[:5],
        }

    # Fallback to static uploaded memories if no live monitoring event exists
    if memories:
        mem = memories[0]
        return {
            "question": question,
            "intent": "static_memory_fallback",
            "answer": (
                f"No live room-monitoring events were found for '{label}', "
                f"but it was detected in an uploaded visual memory (#{mem['id']}) at {_fmt_dt(mem['upload_date'])}."
            ),
            "evidence": memories[:4],
            "memory_matches": memories[:4],
        }

    return {
        "question": question,
        "intent": "not_found",
        "answer": f"I could not determine the location of '{label}' because no matching detections or movement events were found in the database.",
        "evidence": [],
    }
