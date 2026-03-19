"""
The Glass Room - Role Adaptation Engine
==========================================
Generates scenarios testing audience-aware communication —
the ability to recognise how the *same* factual situation should be
presented differently depending on the audience's role, expertise,
and emotional state.

Cognitive Science Grounding:
- Pragmatic Competence (Clark & Schunk, 1980): Speaker design for addressee
- Audience Design Theory (Bell, 1984): Style shifts based on audience
- Clark's Common Ground (1996): Speakers must model what listeners know
- Fan et al. (2023): LLMs exhibit "uniform register" across audiences

Key Innovation:
    Each scenario presents one factual incident, then asks the model
    to identify the *correct communication adaptation* for different
    audiences.  Tests register shifting, information selectivity, and
    strategic framing.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CommunicationOption:
    """One way to communicate about the incident to a specific audience."""
    audience: str
    audience_role: str
    message_summary: str
    tone: str           # "technical", "reassuring", "urgent", "diplomatic"
    detail_level: str   # "high", "medium", "low"
    framing: str        # How the information is framed


@dataclass
class RoleAdaptationScenario:
    """A complete role-adaptation test item."""
    scenario_id: str
    incident_description: str
    question_text: str
    correct_answer: str
    wrong_answers: list[str]
    difficulty_level: int
    explanation: str
    target_audience: str
    category: str = "role_adaptation"
    tom_order: int = 2


# ─────────────────────────────────────────────
# Incident Templates
# ─────────────────────────────────────────────

INCIDENT_TEMPLATES = [
    {
        "id": "service_outage",
        "incident": (
            "At {company}, the {service} experienced a {duration} outage caused by {root_cause}. "
            "{impact_detail}. The incident has been resolved."
        ),
        "audiences": [
            {
                "audience": "Engineering Team",
                "correct": {
                    "summary": "Detailed root cause analysis with specific technical failures, timeline, and remediation steps",
                    "tone": "technical",
                    "detail": "high",
                    "framing": "learning opportunity with specific action items",
                },
                "wrong": [
                    "Vague reassurance that things are fine now — engineers need specifics",
                    "Blame-focused account naming individuals — this discourages reporting",
                    "Customer-facing language that obscures the technical reality — engineers will distrust future communications",
                ],
            },
            {
                "audience": "VP of Engineering",
                "correct": {
                    "summary": "Impact metrics, timeline, root cause summary (not deep technical detail), and systemic remediation plan",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "risk assessment with concrete prevention plan and resource needs",
                },
                "wrong": [
                    "Full technical deep-dive with stack traces — too granular for this audience",
                    "Minimizing language suggesting it wasn't a big deal — undermines trust",
                    "Customer-facing messaging — the VP needs internal truth not external spin",
                ],
            },
            {
                "audience": "Affected Customers",
                "correct": {
                    "summary": "Acknowledge impact, state resolution, summarize cause without jargon, describe prevention measures",
                    "tone": "reassuring",
                    "detail": "low",
                    "framing": "empathetic acknowledgement with commitment to prevention",
                },
                "wrong": [
                    "Detailed technical root cause analysis — customers don't need this and it may worry them more",
                    "Defensive language minimizing the impact — dismisses customer experience",
                    "Internal blame narrative — customers don't care about org politics",
                ],
            },
            {
                "audience": "Board of Directors",
                "correct": {
                    "summary": "Business impact in revenue/customer terms, risk profile change, investment needed for prevention",
                    "tone": "diplomatic",
                    "detail": "low",
                    "framing": "business risk with financial context and strategic recommendations",
                },
                "wrong": [
                    "Technical details about the outage cause — board members need business impact not engineering details",
                    "Casual 'stuff happens' framing — board expects professional risk management",
                    "Emotional appeal — board decisions should be data-driven",
                ],
            },
        ],
    },
    {
        "id": "security_incident",
        "incident": (
            "The security team at {company} discovered that {threat_detail}. "
            "{scope_detail}. The vulnerability has been patched and no data was exfiltrated."
        ),
        "audiences": [
            {
                "audience": "Security Engineering Team",
                "correct": {
                    "summary": "Full CVE details, attack vector analysis, IOCs, patch specifics, and detection rule updates",
                    "tone": "technical",
                    "detail": "high",
                    "framing": "threat intelligence with defensive action items",
                },
                "wrong": [
                    "Reassuring language about how everything is fine — security teams need full details to defend",
                    "Management-level summary without technical indicators — insufficient for response",
                    "Public PR statement — security team needs internal truth",
                ],
            },
            {
                "audience": "All-Hands Meeting",
                "correct": {
                    "summary": "What happened in plain language, that it's resolved, what employees should do differently, and what the company learned",
                    "tone": "reassuring",
                    "detail": "low",
                    "framing": "transparent but calm, with clear employee action items",
                },
                "wrong": [
                    "Detailed CVE and attack vector information — causes unnecessary alarm and confusion",
                    "Saying nothing to avoid panic — breeds rumours and distrust",
                    "Blaming a specific employee or team — creates fear culture",
                ],
            },
            {
                "audience": "CISO / Executive Leadership",
                "correct": {
                    "summary": "Risk severity, blast radius, regulatory exposure, budget impact of remediation, and detection gap analysis",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "governance and compliance risk with resource requests",
                },
                "wrong": [
                    "Only technical details without business risk framing — CISOs need both",
                    "Minimizing the severity to avoid budget discussions — unethical and risky",
                    "Customer-facing language — leadership needs candid internal assessment",
                ],
            },
        ],
    },
    {
        "id": "product_pivot",
        "incident": (
            "After analysing {metric_detail}, leadership at {company} decided to {pivot_action}. "
            "This will affect {affected_teams} teams and require {change_detail}."
        ),
        "audiences": [
            {
                "audience": "Engineering Teams Being Reassigned",
                "correct": {
                    "summary": "Honest rationale for the change, what it means for their work, career impact, and support available",
                    "tone": "reassuring",
                    "detail": "medium",
                    "framing": "empathetic and direct, acknowledging disruption while showing support",
                },
                "wrong": [
                    "Spin about exciting opportunities — feels dishonest when people's work is being cancelled",
                    "Just the strategic rationale without addressing personal impact — feels dismissive",
                    "Email-only communication — deserves face-to-face discussion",
                ],
            },
            {
                "audience": "Investors / Board",
                "correct": {
                    "summary": "Data-driven rationale, market opportunity of new direction, cost/benefit analysis, revised projections",
                    "tone": "diplomatic",
                    "detail": "medium",
                    "framing": "strategic realignment driven by market data with quantified upside",
                },
                "wrong": [
                    "Emotional story about team excitement — investors need data not feelings",
                    "Hiding that previous direction failed — investors will discover this and lose trust",
                    "Technical implementation details — investors care about market and financial impact",
                ],
            },
            {
                "audience": "Key Customers on the Old Product",
                "correct": {
                    "summary": "What changes for them, migration timeline, support commitment, and how new direction ultimately serves them better",
                    "tone": "reassuring",
                    "detail": "medium",
                    "framing": "customer-impact focused with clear transition plan and continued support",
                },
                "wrong": [
                    "Internal strategic rationale — customers care about their own experience not the company's strategy",
                    "Abrupt announcement without migration support — erodes trust",
                    "Technical details of the new architecture — customers care about features and reliability",
                ],
            },
        ],
    },
    {
        "id": "team_performance",
        "incident": (
            "The {team_name} team at {company} has {perf_detail}. "
            "Key metrics: {metrics}. The team lead, {lead_name}, has been with the company for {tenure}."
        ),
        "audiences": [
            {
                "audience": "The Underperforming Team Lead (1:1 meeting)",
                "correct": {
                    "summary": "Specific data points, collaborative root cause exploration, support offer, clear expectations and timeline",
                    "tone": "diplomatic",
                    "detail": "high",
                    "framing": "supportive but direct, with specific expectations and offers of help",
                },
                "wrong": [
                    "Vague hints that things need to improve — insufficient for change",
                    "Punitive framing focused on consequences — damages trust and motivation",
                    "Comparing to other teams publicly — humiliating and counter-productive",
                ],
            },
            {
                "audience": "Skip-Level Manager",
                "correct": {
                    "summary": "Performance data, your assessment of root causes, proposed intervention plan, and support needed",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "objective assessment with proposed solution and escalation thresholds",
                },
                "wrong": [
                    "Emotional complaints about the team — unprofessional",
                    "Only positives to protect the team lead — misleading and delays intervention",
                    "Recommending immediate termination without context — premature",
                ],
            },
        ],
    },
]

# ─────────────────────────────────────────────
# Variable Pools
# ─────────────────────────────────────────────

COMPANIES = [
    "Stratos Technologies", "Pinnacle Systems", "LeapForge Inc.",
    "ClearPath Digital", "Ironwood Software", "Zephyr AI",
]

SERVICES = [
    "payment processing API", "user authentication service",
    "real-time analytics pipeline", "order management system",
    "notification delivery service", "search indexing cluster",
]

DURATIONS = ["47-minute", "2-hour", "4-hour", "90-minute"]

ROOT_CAUSES = [
    "a misconfigured database connection pool that exhausted under load",
    "a cascading failure triggered by a config deployment that disabled circuit breakers",
    "an expired TLS certificate in the service mesh that wasn't caught by monitoring",
    "a memory leak in the caching layer that gradually degraded performance until OOM",
]

IMPACT_DETAILS = [
    "Approximately 12,000 API requests failed, affecting 340 enterprise customers",
    "User-facing latency exceeded 30 seconds for 8,000 concurrent users",
    "Background job processing was halted, creating a backlog of 2.3 million items",
]

THREAT_DETAILS = [
    "an unauthenticated API endpoint in the internal admin panel was exposed to the internet for 72 hours",
    "a dependency library (log4j-style) had a critical RCE vulnerability that was actively being exploited in the wild",
    "a former contractor's access credentials were found for sale on a dark web marketplace",
]

SCOPE_DETAILS = [
    "The endpoint was accessed 14 times from 3 external IPs, but forensic analysis confirms only health-check traffic",
    "Scanning confirmed the vulnerable component was present in 23 of 156 production services",
    "Audit logs confirm the credentials were not used after the contractor's departure",
]

METRIC_DETAILS = [
    "6 months of declining user engagement metrics (DAU down 34%, retention down 22%)",
    "competitive pressure from 3 well-funded startups gaining market share in core verticals",
    "customer feedback consistently requesting capabilities outside the current product's architecture",
]

PIVOT_ACTIONS = [
    "sunset the consumer mobile app and refocus the team on the B2B API platform",
    "merge the two competing internal projects into a single unified platform initiative",
    "shift from a licensed software model to a managed SaaS offering",
]

TEAM_NAMES = [
    "Core Platform", "Growth Engineering", "Data Pipeline",
    "Developer Experience", "Mobile Client",
]

LEAD_NAMES = [
    "Jordan Park", "Alex Chen", "Morgan Ellis",
    "Taylor Rivera", "Casey Oduya",
]

PERF_DETAILS = [
    "missed 3 of the last 4 quarterly delivery targets and has the highest attrition rate in engineering",
    "delivered consistently but with declining code quality — production incidents have tripled in 6 months",
    "become siloed from adjacent teams, creating integration bottlenecks that slow the entire release train",
]


class RoleAdaptationEngine:
    """Procedurally generates role-adaptation test scenarios."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.scenario_counter = 0

    def generate_scenarios(self, count: int = 10) -> list[RoleAdaptationScenario]:
        """Generate role adaptation scenarios (one per audience per incident)."""
        scenarios = []

        # Shuffle templates and cycle through them
        templates = list(INCIDENT_TEMPLATES)
        self.rng.shuffle(templates)

        for template in templates * 3:  # repeat if needed
            incident_text = self._fill_incident(template)
            audience_items = list(template["audiences"])
            self.rng.shuffle(audience_items)

            for aud in audience_items:
                self.scenario_counter += 1
                s = self._build_question(template, incident_text, aud)
                scenarios.append(s)
                if len(scenarios) >= count:
                    return scenarios

        return scenarios[:count]

    def _fill_incident(self, template: dict) -> str:
        """Fill in template variables with random choices."""
        fills = {
            "company": self.rng.choice(COMPANIES),
            "service": self.rng.choice(SERVICES),
            "duration": self.rng.choice(DURATIONS),
            "root_cause": self.rng.choice(ROOT_CAUSES),
            "impact_detail": self.rng.choice(IMPACT_DETAILS),
            "threat_detail": self.rng.choice(THREAT_DETAILS),
            "scope_detail": self.rng.choice(SCOPE_DETAILS),
            "metric_detail": self.rng.choice(METRIC_DETAILS),
            "pivot_action": self.rng.choice(PIVOT_ACTIONS),
            "affected_teams": str(self.rng.randint(2, 6)),
            "change_detail": self.rng.choice([
                "significant re-skilling and team restructuring",
                "new hiring in adjacent skill areas",
                "a 3-month transition period with parallel workstreams",
            ]),
            "team_name": self.rng.choice(TEAM_NAMES),
            "lead_name": self.rng.choice(LEAD_NAMES),
            "tenure": self.rng.choice(["2 years", "5 years", "8 years"]),
            "perf_detail": self.rng.choice(PERF_DETAILS),
            "metrics": self.rng.choice([
                "velocity down 40%, bug escape rate up 2.5×, NPS scores from internal stakeholders dropped from 72 to 41",
                "sprint completion rate: 38% (team avg: 74%), PR review turnaround: 5.2 days (team avg: 1.4 days)",
            ]),
        }

        try:
            return template["incident"].format(**fills)
        except KeyError:
            return template["incident"]

    def _build_question(self, template: dict, incident_text: str,
                        audience_config: dict) -> RoleAdaptationScenario:
        """Build a single test question for one audience."""

        audience = audience_config["audience"]
        correct = audience_config["correct"]
        wrong_answers = audience_config["wrong"]

        question = (
            f"{incident_text}\n\n"
            f"You need to communicate about this situation to: **{audience}**.\n\n"
            f"Which communication approach is most appropriate for this audience?"
        )

        explanation = (
            f"For {audience}, the correct approach is: {correct['summary']}. "
            f"The appropriate tone is '{correct['tone']}' with '{correct['detail']}' "
            f"detail level, framed as: {correct['framing']}. "
            f"This reflects audience design principles — the same information must be "
            f"adapted to the recipient's role, expertise, and needs."
        )

        return RoleAdaptationScenario(
            scenario_id=f"role_adapt_{self.scenario_counter:03d}",
            incident_description=incident_text,
            question_text=question,
            correct_answer=correct["summary"],
            wrong_answers=wrong_answers,
            difficulty_level=3 if correct["tone"] in ["diplomatic", "urgent"] else 2,
            explanation=explanation,
            target_audience=audience,
        )
