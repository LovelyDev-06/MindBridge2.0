import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

VALID_FEEDBACK_RATINGS = ("up", "down")
VALID_FEEDBACK_REASONS = (
    "too_long",
    "too_brief",
    "too_many_questions",
    "wrong_tone",
    "not_relevant",
)

_TONE_INSTRUCTIONS: Dict[str, str] = {
    "empathetic": "Use a warm, calm, compassionate tone that validates what the user shared without overdoing emotion.",
    "practical": "Use a clear, grounded, step-by-step tone focused on practical options and concise takeaways.",
    "calm": "Use a steady, gentle, balanced tone mixing brief warmth with clear, structured support.",
    "neutral": "Use a respectful, clear, and supportive tone.",
}

_CRISIS_RE = re.compile(
    r"\b(kill myself|suicide|suicidal|end my life|want to die|hurt myself|self[- ]harm|overdose)\b",
    re.I,
)
_GREETING_RE = re.compile(
    r"^(hi|hello|hey|good morning|good afternoon|good evening|how are you|what's up|sup)[!.?\s]*$",
    re.I,
)
_COPING_RE = re.compile(
    r"\b(how (?:do|can) i (?:calm|cope|handle|deal|relax|sleep|stop|manage)|tips? for|exercises?|techniques?|breathing|grounding|what should i do|help me (?:calm|relax|cope|sleep|focus))\b",
    re.I,
)
_FACTUAL_RE = re.compile(
    r"\b(what is|what are|define|explain|difference between|criteria for|dsm[- ]?5|icd[- ]?1[01]|symptoms of|causes of|how does .+ work)\b",
    re.I,
)
_PAST_CALLBACK_RE = re.compile(
    r"\b(last time|earlier|before|again|remember when|as i mentioned|previously|since we talked|update on)\b",
    re.I,
)
_SUPPORT_RE = re.compile(
    r"\b(i feel|feeling|i'?m (?:so |really |very )?(?:sad|anxious|stressed|overwhelmed|tired|angry|lonely|lost|numb|down|worried|scared|exhausted)|bad day|hard day|struggling|can'?t cope|vent)\b",
    re.I,
)

_EMOTION_CUE_PATTERNS = [
    ("distressed", re.compile(r"\b(overwhelmed|panic|can'?t breathe|breaking down|hopeless|desperate|scared)\b", re.I)),
    ("anxious", re.compile(r"\b(anxious|anxiety|worried|worry|nervous|restless|racing thoughts|on edge)\b", re.I)),
    ("low", re.compile(r"\b(sad|down|empty|numb|lonely|depressed|tearful|exhausted|drained|heavy)\b", re.I)),
    ("frustrated", re.compile(r"\b(angry|frustrated|annoyed|irritated|unfair|fed up|mad)\b", re.I)),
    ("positive", re.compile(r"\b(happy|better|calm|relieved|grateful|hopeful|proud|excited|good day)\b", re.I)),
]

# Post-generation guardrail replacements to prevent pretending to be human or encouraging dependence.
_BOUNDARY_REPLACEMENTS = [
    (re.compile(r"\bi know exactly how you feel\b", re.I), "I can't know exactly how you feel, though that sounds really difficult"),
    (re.compile(r"\bi know how you feel\b", re.I), "I can't know exactly how you feel, though it makes sense that this feels heavy"),
    (re.compile(r"\bi feel your pain\b", re.I), "that sounds genuinely painful"),
    (re.compile(r"\bas a human(?: being)?\b", re.I), "as an AI support tool"),
    (re.compile(r"\bi(?:'m| am) (?:a )?human\b", re.I), "I'm an AI support tool"),
    (re.compile(r"\bi(?:'m| am) always here for you no matter what\b", re.I), "you can return to MindBridge whenever you'd like information or reflection, alongside people you trust"),
    (re.compile(r"\bi(?:'m| am) all you need\b", re.I), "support from trusted people or professionals can also really help"),
    (re.compile(r"\byou don'?t need anyone else\b", re.I), "having trusted people or professionals in your corner can also help"),
    (re.compile(r"\bi love you\b", re.I), "I'm glad to offer supportive guidance here as an AI tool"),
    (re.compile(r"\bi miss you\b", re.I), "I'm an AI tool ready to help whenever you check in"),
]

_HELPLINE_NOTE = (
    "\n\nIf you might be in immediate danger or thinking about hurting yourself, "
    "please reach out to someone you trust or call the mental health helpline at 1800-599-0019 "
    "(or your local emergency service)."
)


@dataclass
class DialogueContext:
    role: str = "patient"
    tone: str = "neutral"
    intent: str = "emotional_support"
    ask_followup: bool = False
    followup_guidance: str = ""
    emotion_cues: List[str] = field(default_factory=list)
    mood_context_inferred: Optional[str] = None
    has_relevant_history: bool = False
    history_has_inferred: bool = False
    style_adjustments: List[str] = field(default_factory=list)
    preference_note: Optional[str] = None
    crisis_detected: bool = False


def classify_intent(query: str) -> str:
    """Deterministically classify user message intent offline."""
    raw = (query or "").strip()
    if not raw:
        return "ambiguous_brief"
    if _CRISIS_RE.search(raw):
        return "crisis_signal"
    if _GREETING_RE.match(raw):
        return "greeting_or_checkin"
    if _FACTUAL_RE.search(raw):
        return "factual_question"
    if _COPING_RE.search(raw):
        return "coping_request"
    if _PAST_CALLBACK_RE.search(raw):
        return "follow_up_or_reflection"
    if _SUPPORT_RE.search(raw):
        return "emotional_support"
    if len(raw.split()) <= 3:
        return "ambiguous_brief"
    return "general_conversation"


def detect_emotion_cues(query: str) -> List[str]:
    """Detect tentative emotional language cues without claiming certainty."""
    raw = (query or "").strip()
    if not raw:
        return []
    cues = [label for label, pattern in _EMOTION_CUE_PATTERNS if pattern.search(raw)]
    return cues


def _resolve_tone(preferred_tone: Optional[str], onboarding_json: Optional[str]) -> str:
    if preferred_tone and preferred_tone.strip().lower() in _TONE_INSTRUCTIONS:
        return preferred_tone.strip().lower()
    if onboarding_json:
        try:
            data = json.loads(onboarding_json)
            style = str((data.get("preferences") or {}).get("style") or "").lower()
            if "empathetic" in style:
                return "empathetic"
            if "structured" in style or "practical" in style:
                return "practical"
            if "mix" in style or "calm" in style:
                return "calm"
        except Exception:
            pass
    return "neutral"


def build_dialogue_context(
    query: str,
    role: str = "patient",
    preferred_tone: Optional[str] = None,
    preferences_text: Optional[str] = None,
    onboarding_json: Optional[str] = None,
    recent_mood_summary: Optional[str] = None,
    recent_feedback: Optional[List[Dict[str, Optional[str]]]] = None,
    memory_results: Optional[list] = None,
) -> DialogueContext:
    """Build safe, privacy-preserving dialogue guidance from user preferences, context, and feedback."""
    tone = _resolve_tone(preferred_tone, onboarding_json)
    intent = classify_intent(query)
    emotion_cues = detect_emotion_cues(query) if role == "patient" else []
    crisis = intent == "crisis_signal"

    feedback_list = recent_feedback or []
    recent_reasons = [str(f.get("reason") or "") for f in feedback_list if f.get("rating") == "down"]
    has_recent_down = any(f.get("rating") == "down" for f in feedback_list[:2])

    style_adjustments: List[str] = []
    if "too_long" in recent_reasons:
        style_adjustments.append("Keep the reply noticeably shorter and more concise.")
    if "too_brief" in recent_reasons:
        style_adjustments.append("Provide slightly more practical detail and clear explanation.")
    if "too_many_questions" in recent_reasons:
        style_adjustments.append("Do not ask follow-up questions right now; give direct, grounded support.")
    if "wrong_tone" in recent_reasons:
        if tone == "empathetic":
            style_adjustments.append("Shift toward a calmer, slightly more practical tone.")
        elif tone == "practical":
            style_adjustments.append("Shift toward a slightly warmer, less abrupt tone.")
        else:
            style_adjustments.append("Keep tone balanced, respectful, and matter-of-fact.")
    if "not_relevant" in recent_reasons:
        style_adjustments.append("Address the user's exact question directly and omit tangential context.")
    if has_recent_down and not style_adjustments:
        style_adjustments.append("The user found a recent reply unhelpful; offer a concise note that they can tell you what style or focus would help more.")

    # Decide whether asking a single follow-up question genuinely helps.
    suppress_followup = (
        crisis
        or role == "clinician"
        or intent in ("factual_question", "coping_request")
        or "too_many_questions" in recent_reasons
    )
    ask_followup = (not suppress_followup) and intent in (
        "ambiguous_brief",
        "emotional_support",
        "greeting_or_checkin",
        "follow_up_or_reflection",
    )

    if crisis:
        followup_guidance = (
            "Do NOT ask casual exploratory follow-up questions. Respond calmly, clearly encourage immediate "
            "real-world support (trusted person, professional, or helpline 1800-599-0019), and stay concise."
        )
    elif ask_followup:
        followup_guidance = (
            "You may ask AT MOST ONE brief, optional follow-up question only if it genuinely helps clarify "
            "what the user needs. Do not stack multiple questions."
        )
    else:
        followup_guidance = "Do NOT ask a follow-up question; answer directly and concisely."

    # Check if retrieved memories warrant a natural callback.
    mem_list = memory_results or []
    has_relevant_history = len(mem_list) > 0
    history_has_inferred = any(
        bool((getattr(m.chunk, "metadata", None) or {}).get("is_inferred"))
        for m in mem_list
    )

    pref_note = None
    if preferences_text and preferences_text.strip():
        pref_note = preferences_text.strip()[:240]

    return DialogueContext(
        role=role,
        tone=tone,
        intent=intent,
        ask_followup=ask_followup,
        followup_guidance=followup_guidance,
        emotion_cues=emotion_cues,
        mood_context_inferred=recent_mood_summary if recent_mood_summary else None,
        has_relevant_history=has_relevant_history,
        history_has_inferred=history_has_inferred,
        style_adjustments=style_adjustments,
        preference_note=pref_note,
        crisis_detected=crisis,
    )


def format_dialogue_guidance(ctx: Optional[DialogueContext]) -> str:
    """Format compact dialogue adaptation and safety guardrails for the LLM prompt."""
    if ctx is None:
        return ""

    if ctx.role == "clinician":
        lines = [
            "[DIALOGUE GUIDANCE]",
            f"- Detected intent: {ctx.intent}",
            f"- Tone: {_TONE_INSTRUCTIONS.get(ctx.tone, _TONE_INSTRUCTIONS['neutral'])} Keep clinical terminology precise and concise.",
            f"- Follow-up: {ctx.followup_guidance}",
        ]
        if ctx.style_adjustments:
            lines.append("- Feedback adjustments: " + " ".join(ctx.style_adjustments))
        lines.append(
            "- Boundaries: You are an AI clinical decision-support tool, not a human clinician or substitute for clinical judgment."
        )
        return "\n".join(lines)

    lines = [
        "[DIALOGUE GUIDANCE]",
        f"- Detected intent: {ctx.intent}",
        f"- Tone: {_TONE_INSTRUCTIONS.get(ctx.tone, _TONE_INSTRUCTIONS['neutral'])}",
    ]
    if ctx.preference_note:
        lines.append(f"- User communication preferences: {ctx.preference_note}")

    lines.append(f"- Follow-up rule: {ctx.followup_guidance}")

    if ctx.has_relevant_history:
        history_line = (
            "- Past conversations: Refer to relevant items in [PERSONAL CONTEXT] lightly and naturally "
            "(for example, 'Earlier you mentioned...'), ONLY when it directly helps answer this message. "
            "Never force a callback."
        )
        if ctx.history_has_inferred:
            history_line += " For any item marked Inferred, frame it tentatively (for example, 'It seemed like...') and never state it as a certainty."
        lines.append(history_line)
    else:
        lines.append("- Past conversations: Do NOT mention or speculate about past conversations.")

    if ctx.emotion_cues or ctx.mood_context_inferred:
        cue_parts = []
        if ctx.emotion_cues:
            cue_parts.append(f"tentative message cues: {', '.join(ctx.emotion_cues)}")
        if ctx.mood_context_inferred:
            cue_parts.append(f"recent check-in context (inferred): {ctx.mood_context_inferred}")
        lines.append(
            "- Emotional attunement: Adjust pacing and warmth thoughtfully ("
            + "; ".join(cue_parts)
            + "). Never claim to know how the user feels (avoid 'I know how you feel' or 'You are feeling...'). "
            "Use tentative language like 'It sounds like...' or 'If this feels heavy...'."
        )
    else:
        lines.append(
            "- Emotional attunement: Never claim to know how the user feels. Use respectful, grounded phrasing."
        )

    if ctx.style_adjustments:
        lines.append("- Feedback adjustments: " + " ".join(ctx.style_adjustments))

    lines.append(
        "- AI boundaries (strict): Never pretend to be human, never claim personal feelings or lived experiences, "
        "never act as a therapist or doctor, and never encourage emotional dependence or exclusivity "
        "(avoid phrases like 'I'm all you need' or 'you don't need anyone else'). "
        "Encourage real-world support from trusted people or professionals when appropriate."
    )
    return "\n".join(lines)


def enforce_non_human_boundaries(
    response: str,
    role: str = "patient",
    crisis_detected: bool = False,
) -> str:
    """Lightweight post-generation check for human-pretending, dependence, or crisis notes."""
    text = response or ""
    if not text:
        return text

    for pattern, replacement in _BOUNDARY_REPLACEMENTS:
        text = pattern.sub(replacement, text)

    if role == "patient" and crisis_detected and "1800-599-0019" not in text:
        text = text.rstrip() + _HELPLINE_NOTE

    return text
