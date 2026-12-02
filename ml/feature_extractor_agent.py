"""
Independent Feature Extractor Agent
------------------------------------
Analyzes a per-stop conversation transcript and scores 3 user behavior features.
Label (FF/AS choice) is intentionally NOT passed — blind extraction.

Features
--------
1. sentiment_valence    : positivity/warmth in user's language  (0=neutral, 1=very warm)
2. question_type        : ratio of informational vs. social questions (0=all social, 1=all informational)
3. narrative_engagement : storytelling / personal anecdote tendency  (0=direct answers, 1=storytelling)
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

FEATURE_NAMES = ["sentiment_valence", "engagement", "social_orientation"]

EXTRACTION_PROMPT = """\
You are analyzing a visitor's behavior during a robot-guided campus building tour.
The lines below are the VISITOR's spoken turns ONLY (the robot's turns have been removed).

The visitor speaks in English. Interpret the meaning, tone, and intent, and score accordingly.

Score the visitor's language on exactly 3 features, each in [0,1].

NOTE: At every stop the robot routinely asks the visitor about their major/work. EVERY visitor
answers that (it's prompted), so do NOT treat answering "what's your major / what do you work on"
as a sign of engagement or social orientation. Focus on how the visitor engages with the TOUR
itself — the stops, the building, the robot's offers — not the mandatory background questions.

===

FEATURE 1: sentiment_valence  (warmth of TONE — how things are said)
Basis: Russell (1980) valence; LIWC positive emotion (Pennebaker 2001).

0.0 = flat, neutral, functional ("okay", "got it", "sure", "that makes sense")
0.5 = mildly positive, polite ("sounds good", "oh nice", "cool", "interesting")
1.0 = warm, enthusiastic, expressive ("Oh wow!", "That's amazing!", "I'd love that!", "hilarious!")

Score TONE only, regardless of content. A one-word warm reply ("Oh wow!") scores high.

===

FEATURE 2: engagement  (how much the visitor PURSUES the tour conversation — endurance/curiosity)
Basis: O'Brien & Toms (2008) engagement (focused attention + endurability).

0.0 = minimal — answers briefly then disengages; ends stops fast
      Markers: a single question (or none) then "I'm ready to move on", terse acknowledgments,
               takes the first chance to move on
0.5 = moderate — asks a follow-up or two, mild back-and-forth, but doesn't linger
1.0 = high — keeps the conversation going, asks multiple follow-ups, lingers on the stop,
      digs deeper, reluctant to move on

IMPORTANT: This measures conversational PURSUIT of the tour, NOT answering the mandatory
major/work question. A visitor who answers the background question then immediately says
"let's move on" at every stop is LOW engagement.

===

FEATURE 3: social_orientation  (WHAT the visitor is curious about — the FF/AS content axis)
Basis: the core distinction this study targets — Factual-Functional vs Anecdotal-Social interest.

0.0 = factual/functional curiosity — asks about specs, logistics, numbers, how things work
      Markers: "how many floors/steps?", "how often is it used?", "what tools do they use?",
               "what projects are they running?", "is it reservable?", "how long did it take?"
1.0 = social/experiential curiosity — asks about people, stories, community, feelings, vibe
      Markers: "do students enjoy this?", "any fun traditions here?", "what's the vibe like?",
               "do people bond here?", "any cool stories?", "does it bring people together?"
0.5 = mixed, or no clear questions

This is INDEPENDENT of warmth and engagement: a calm visitor can still ask socially-oriented
questions, and an excited visitor can ask purely factual ones. Judge by the CONTENT of what
they're curious about across the tour.

===

General rules:
- The three features are distinct: sentiment = TONE, engagement = HOW MUCH pursuit, social_orientation = WHAT content.
- Score each independently, based only on the visitor's turns about the tour/stops.
- Discount the mandatory major/work disclosure when scoring engagement and social_orientation.

--- TRANSCRIPT START ---
{transcript}
--- TRANSCRIPT END ---

Respond ONLY with valid JSON. No explanation, no markdown:
{{"sentiment_valence": 0.0, "engagement": 0.0, "social_orientation": 0.0}}
"""


def format_transcript(transcript: list[dict]) -> str:
    lines = []
    for msg in transcript:
        role = msg.get("role", "")
        text = msg.get("text", "")
        if role == "user":
            lines.append(f"USER: {text}")
        elif role in ("robot", "assistant"):
            lines.append(f"ROBOT: {text}")
    return "\n".join(lines)


def extract_features(transcript: list[dict]) -> dict[str, float]:
    """
    Extract 3 features from a stop transcript.
    Label is never passed — blind extraction.

    Parameters
    ----------
    transcript : list of {"role": "user"/"robot", "text": "..."}

    Returns
    -------
    dict {"sentiment_valence": float, "question_type": float, "narrative_engagement": float}
    """
    formatted = format_transcript(transcript)
    prompt = EXTRACTION_PROMPT.format(transcript=formatted)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=80,
    )

    raw = response.choices[0].message.content.strip()
    json_match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not json_match:
        raise ValueError(f"Could not parse feature JSON: {raw}")

    features = json.loads(json_match.group())
    return {
        name: round(float(max(0.0, min(1.0, features.get(name, 0.5)))), 4)
        for name in FEATURE_NAMES
    }
