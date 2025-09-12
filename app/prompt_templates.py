# app/prompt_templates.py
def compose_prompt(user_query, context='', num=3):
    """
    Prompt template that asks for exactly `num` creative, measurable hypotheses.
    Each returned item should start with "N. Hypothesis:" or "N. Hypothesis -".
    """
    examples = """
Example Hypotheses:
1. Hypothesis: Virtual-reality augmented resistance training (3x/week, 8 weeks) reduces fall-related hospital admissions by 15% vs standard resistance training in community-dwelling older adults.
2. Hypothesis: Adding twice-weekly supervised balance training to a 12-week resistance program reduces step-time coefficient of variation (CV) by ≥15% and lowers falls per 100 person-months.
3. Hypothesis: Group-based resistance sessions increase 6-month adherence by 30% versus home-only programs and indirectly lower annual fall incidence.
"""

    header = (
        f"You are an evidence-focused research assistant. Given the research question and optional context, "
        f"generate exactly {num} distinct and testable scientific hypotheses. Requirements:\n"
        "- Each hypothesis must be a single sentence beginning with 'Hypothesis:' and prefixed by its number (e.g. '1. Hypothesis:').\n"
        "- Each must include an explicit measurable outcome (percent, rate, incidence, score change, CV, etc.).\n"
        "- Be creative while remaining plausible: combine physiological, behavioral, technological, or social interventions.\n"
        "- Do NOT invent brand names; describe interventions generically (e.g., 'supervised balance training').\n"
        "- Keep the phrasing concise and scientific.\n"
    )
    parts = [
        header,
        "\nResearch question:\n" + user_query.strip() + "\n"
    ]
    if context:
        parts.append("Relevant context/abstract snippets:\n" + context.strip() + "\n")
    parts.append("Examples:\n" + examples.strip() + "\n")
    parts.append("Now produce the numbered list of exactly {n} hypotheses.".format(n=num))
    return "\n".join(parts)
