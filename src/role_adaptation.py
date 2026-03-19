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
    {
        "id": "data_breach_scare",
        "incident": (
            "The security operations team at {company} detected {breach_detail}. "
            "Initial investigation shows {breach_scope}. Legal counsel has been notified."
        ),
        "audiences": [
            {
                "audience": "Incident Response Team",
                "correct": {
                    "summary": "Full technical timeline, IOCs, affected systems, containment steps taken, forensic evidence collected",
                    "tone": "technical",
                    "detail": "high",
                    "framing": "operational playbook with clear action items and evidence chain",
                },
                "wrong": [
                    "Reassuring language that it's probably nothing — IR teams need full details for proper response",
                    "Legalistic framing about liability — IR needs technical facts not legal language",
                    "Blame-focused narrative — distracts from containment priorities",
                ],
            },
            {
                "audience": "Legal and Compliance",
                "correct": {
                    "summary": "Nature of potential exposure, data categories involved, regulatory notification timeline, evidence preservation status",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "regulatory risk assessment with notification decision framework",
                },
                "wrong": [
                    "Deep technical details about attack vectors — legal needs regulatory implications not CVEs",
                    "Downplaying the scope to avoid triggering notification requirements — unethical and illegal",
                    "Speculative attribution — legal needs facts, not theories about who did it",
                ],
            },
            {
                "audience": "Customer-Facing Account Managers",
                "correct": {
                    "summary": "What happened in non-technical terms, what customer data was or wasn't affected, talking points for inbound inquiries, timeline for official communication",
                    "tone": "reassuring",
                    "detail": "low",
                    "framing": "prepared messaging with clear boundaries on what can and cannot be shared externally",
                },
                "wrong": [
                    "Full technical details — account managers don't need and shouldn't share forensic information",
                    "Nothing until investigation is complete — account managers need to be prepared for customer calls",
                    "Telling them to deny everything — destroys trust if the truth comes out later",
                ],
            },
            {
                "audience": "Board Audit Committee",
                "correct": {
                    "summary": "Material risk assessment, regulatory exposure, insurance coverage implications, governance response taken, and long-term security investment plan",
                    "tone": "diplomatic",
                    "detail": "low",
                    "framing": "fiduciary risk reporting with governance and compliance context",
                },
                "wrong": [
                    "Detailed technical forensics — the board needs business impact not infrastructure analysis",
                    "Minimizing language to avoid board concern — fiduciary duty requires full disclosure",
                    "Emotional urgency — the board needs measured assessment not panic",
                ],
            },
        ],
    },
    {
        "id": "budget_cuts",
        "incident": (
            "Due to {budget_reason}, {company} leadership has decided to reduce the engineering "
            "budget by {cut_percent}%. This will require {cut_action}. The announcement is "
            "planned for next week."
        ),
        "audiences": [
            {
                "audience": "Engineering All-Hands",
                "correct": {
                    "summary": "Honest explanation of why cuts are happening, what specifically changes, what is protected, and how decisions were made. Acknowledge impact on individuals.",
                    "tone": "reassuring",
                    "detail": "medium",
                    "framing": "transparent and empathetic, with concrete information about what changes and what support is available",
                },
                "wrong": [
                    "Spin about 'right-sizing for growth' — engineers see through corporate euphemisms and will lose trust",
                    "Only share the positive aspects and avoid mentioning job impacts — dishonest and breeds rumors",
                    "Detailed financial spreadsheets showing the math — too granular and cold for an emotional moment",
                ],
            },
            {
                "audience": "Finance Leadership",
                "correct": {
                    "summary": "Projected savings, implementation timeline, risk of delivery impact on revenue-generating projects, retention risk costs, and phased execution plan",
                    "tone": "diplomatic",
                    "detail": "high",
                    "framing": "cost-benefit analysis with risk quantification and execution milestones",
                },
                "wrong": [
                    "Emotional appeal about team morale — finance needs numbers and risk models",
                    "Agreement without pushback on unreasonable cuts — engineering leadership should advocate for their teams",
                    "Technical details about which projects are affected — finance cares about financial impact not project specifics",
                ],
            },
            {
                "audience": "Affected Team Leads (before all-hands)",
                "correct": {
                    "summary": "Specific impact to their teams, decisions already made vs. still flexible, how to communicate to their reports, support and resources available for affected team members",
                    "tone": "urgent",
                    "detail": "high",
                    "framing": "direct and honest briefing that equips them to lead their teams through the change",
                },
                "wrong": [
                    "Same message as the all-hands — team leads need advance preparation and more detail",
                    "Only the budget numbers without guidance on communication — leaves them unprepared",
                    "Telling them to keep it confidential until the all-hands — they need time to prepare, trust them with the information",
                ],
            },
        ],
    },
    {
        "id": "vendor_failure",
        "incident": (
            "A critical vendor, {vendor_name}, experienced {vendor_issue}, causing "
            "{vendor_impact} at {company}. The vendor's estimated resolution time is {vendor_eta}."
        ),
        "audiences": [
            {
                "audience": "Engineering Team Mitigating the Impact",
                "correct": {
                    "summary": "Exact scope of the failure, which systems are affected, available workarounds, vendor communication timeline, and authorization for temporary measures",
                    "tone": "technical",
                    "detail": "high",
                    "framing": "operational clarity with decision authority and escalation path",
                },
                "wrong": [
                    "Vendor PR language about 'temporary service degradation' — engineers need honest technical details",
                    "Blame the vendor and express frustration — doesn't help mitigation and reduces objectivity",
                    "Only the customer-facing impact — engineers need the full technical picture to mitigate effectively",
                ],
            },
            {
                "audience": "Key Customers Affected",
                "correct": {
                    "summary": "What service is impacted, expected resolution timeline, what workarounds exist, commitment to follow-up communication",
                    "tone": "reassuring",
                    "detail": "low",
                    "framing": "ownership of the issue (don't blame the vendor to customers), clear timeline commitments",
                },
                "wrong": [
                    "Blame the vendor explicitly — customers hold you responsible regardless of whose fault it is",
                    "Deep technical explanation of the vendor's infrastructure failure — irrelevant and confusing to customers",
                    "Silence until the issue is resolved — customers need proactive communication during outages",
                ],
            },
            {
                "audience": "VP of Engineering / CTO",
                "correct": {
                    "summary": "Business impact assessment, vendor contract implications, single-vendor risk analysis, team capacity being consumed, and recommendation for contingency planning",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "strategic risk assessment with actionable recommendations for vendor management",
                },
                "wrong": [
                    "Only the technical details of the mitigation — VP/CTO needs strategic context not implementation details",
                    "Downplaying the impact to avoid difficult conversations about vendor diversification",
                    "Emotional rant about the vendor — leadership needs objective assessment to make decisions",
                ],
            },
        ],
    },
    {
        "id": "compliance_finding",
        "incident": (
            "An internal audit at {company} found that the {system} has been {compliance_issue} "
            "for approximately {compliance_duration}. No external data loss has occurred, but "
            "the finding could affect {compliance_impact}."
        ),
        "audiences": [
            {
                "audience": "The Team That Owns the System",
                "correct": {
                    "summary": "Specific finding details, remediation requirements and timeline, support available, and context for why this matters without assigning blame",
                    "tone": "technical",
                    "detail": "high",
                    "framing": "collaborative remediation plan — this is a systemic issue to fix together, not a blame event",
                },
                "wrong": [
                    "Accusatory framing about who should have caught this earlier — creates defensiveness and slows remediation",
                    "Vague summary without actionable details — the team needs specifics to fix the issue",
                    "Customer-facing language that obscures the technical reality — the team needs the real picture",
                ],
            },
            {
                "audience": "Chief Information Security Officer",
                "correct": {
                    "summary": "Risk rating, regulatory implications, remediation timeline, resource needs, and whether this indicates systemic compliance gaps",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "governance risk report with remediation plan and systemic assessment",
                },
                "wrong": [
                    "Only the technical fix details without regulatory context — CISO needs the compliance picture",
                    "Minimizing the finding to avoid scrutiny — undermines trust and may violate reporting obligations",
                    "Detailed code-level analysis — CISO needs risk assessment not implementation specifics",
                ],
            },
        ],
    },
    {
        "id": "acquisition_integration",
        "incident": (
            "{company} has acquired {acquired_company}, a {acquired_size}-person startup specializing in "
            "{acquired_specialty}. The integration will require {integration_detail}. "
            "The deal closes in {close_timeline}."
        ),
        "audiences": [
            {
                "audience": "Engineering Team Being Absorbed",
                "correct": {
                    "summary": "What changes day-to-day, whose tools/processes are adopted, job security guarantees, career growth in the combined org, and who to contact with concerns",
                    "tone": "reassuring",
                    "detail": "medium",
                    "framing": "empathetic onboarding with focus on what stays the same vs. what changes, and genuine welcome",
                },
                "wrong": [
                    "Corporate PR language about 'synergies' — the acquired team needs honest specifics about what changes",
                    "Only technical migration timelines — people care about their jobs and culture first",
                    "Treating them as subordinates being 'brought up to standard' — creates resentment and drives attrition",
                ],
            },
            {
                "audience": "Existing Engineering Teams",
                "correct": {
                    "summary": "Why the acquisition happened, what the new team brings, how it affects current projects, integration timeline, and expectations for collaboration",
                    "tone": "reassuring",
                    "detail": "medium",
                    "framing": "transparent context-setting that reduces anxiety about competition for roles while showing the strategic value",
                },
                "wrong": [
                    "Ignoring the announcement and letting rumours spread — breeds anxiety and resistance",
                    "Overselling the acquired team's capabilities — creates resentment in existing staff",
                    "Only discussing the technology, not the people joining — dehumanizing and misses the cultural integration challenge",
                ],
            },
            {
                "audience": "Board of Directors",
                "correct": {
                    "summary": "Integration cost and timeline, talent retention risk, projected technical capability gains, competitive positioning impact, and integration KPIs",
                    "tone": "diplomatic",
                    "detail": "medium",
                    "framing": "investment thesis validation with clear metrics for tracking integration success",
                },
                "wrong": [
                    "Deep technical explanation of the acquired technology — the board needs strategic and financial framing",
                    "Overly optimistic timeline that ignores integration challenges — board needs realistic expectations",
                    "Focusing only on cost savings — talent acquisition deals are justified by capability gain",
                ],
            },
        ],
    },
    {
        "id": "performance_review_cycle",
        "incident": (
            "The quarterly performance review cycle at {company} has surfaced {review_finding}. "
            "The {team_name} team's manager, {lead_name}, received {review_rating}. "
            "HR has flagged {hr_flag}."
        ),
        "audiences": [
            {
                "audience": "The Manager Receiving Feedback",
                "correct": {
                    "summary": "Specific behavioral examples, measurable impact data, what good looks like, coaching offer, and clear development timeline",
                    "tone": "diplomatic",
                    "detail": "high",
                    "framing": "growth-oriented but candid, with concrete examples and genuine support offers",
                },
                "wrong": [
                    "Vague platitudes like 'keep doing great' or 'needs improvement' — no actionable information",
                    "Comparing them to other managers by name — damages trust and violates confidentiality",
                    "Waiting for a formal PIP to address concerns — early intervention prevents escalation",
                ],
            },
            {
                "audience": "HR Business Partner",
                "correct": {
                    "summary": "Data patterns across the team, retention risk assessment, legal considerations, recommended interventions, and escalation criteria",
                    "tone": "urgent",
                    "detail": "high",
                    "framing": "objective case assessment with documented evidence and proposed next steps",
                },
                "wrong": [
                    "Emotional narrative about how difficult the manager is — HR needs facts and patterns, not feelings",
                    "Asking HR to handle the conversation entirely — the skip-level manager should own the feedback",
                    "Downplaying issues to avoid HR involvement — delays intervention and creates larger problems",
                ],
            },
            {
                "audience": "The Team (skip-level meet)",
                "correct": {
                    "summary": "Acknowledge their feedback was heard, describe what will change, timeline for improvements, and ongoing communication channel",
                    "tone": "reassuring",
                    "detail": "low",
                    "framing": "validating without throwing the manager under the bus, preserving the management chain while showing responsiveness",
                },
                "wrong": [
                    "Disclosing the manager's specific feedback or rating — violates privacy and undermines the manager",
                    "Dismissing the team's concerns as personality conflicts — invalidating feedback drives attrition",
                    "Promising immediate management changes — premature and creates unrealistic expectations",
                ],
            },
        ],
    },
    {
        "id": "production_migration",
        "incident": (
            "The engineering team at {company} is planning a critical migration of {service} "
            "from {old_infra} to {new_infra}. The migration window is {migration_window}. "
            "If the migration fails, rollback will take approximately {rollback_time}."
        ),
        "audiences": [
            {
                "audience": "On-Call Engineers Executing the Migration",
                "correct": {
                    "summary": "Step-by-step runbook, rollback triggers and procedure, escalation contacts, monitoring dashboards to watch, and go/no-go criteria at each checkpoint",
                    "tone": "technical",
                    "detail": "high",
                    "framing": "operational playbook with zero ambiguity about what to do at each decision point",
                },
                "wrong": [
                    "High-level description of why the migration matters — engineers executing need procedures not strategy",
                    "Assuming they know the rollback plan — explicit documentation prevents panic under pressure",
                    "Motivational language about the importance of getting it right — increases anxiety without adding value",
                ],
            },
            {
                "audience": "Product Managers and Stakeholders",
                "correct": {
                    "summary": "Expected customer impact window, what features will be temporarily unavailable, communication plan for affected users, and risk mitigation measures",
                    "tone": "reassuring",
                    "detail": "medium",
                    "framing": "impact-focused with clear timeline and contingency plans, enabling them to set expectations with their stakeholders",
                },
                "wrong": [
                    "Full technical migration plan — PMs need impact and timeline not infrastructure details",
                    "Saying there's no risk — every migration has risk and PMs deserve honest assessment",
                    "Asking them to approve the technical approach — they should approve the impact timeline not the implementation",
                ],
            },
            {
                "audience": "VP of Engineering",
                "correct": {
                    "summary": "Business justification, risk assessment with probability estimates, customer impact scope, team readiness assessment, and decision to proceed recommendation",
                    "tone": "urgent",
                    "detail": "medium",
                    "framing": "executive decision brief with clear recommendation and risk/reward tradeoff",
                },
                "wrong": [
                    "Detailed runbook shared with the VP — too granular for executive decision-making",
                    "Only the benefits without discussing risks — VP needs full picture for informed sign-off",
                    "Presenting it as already decided — the VP should have opportunity to delay if risk is too high",
                ],
            },
            {
                "audience": "Enterprise Customers (pre-notification)",
                "correct": {
                    "summary": "Scheduled maintenance window, expected impact duration, what services are affected, monitoring commitment, and support contact for issues",
                    "tone": "reassuring",
                    "detail": "low",
                    "framing": "professional notification that respects their planning needs with clear action items if applicable",
                },
                "wrong": [
                    "Technical details about the infrastructure change — customers care about impact not architecture",
                    "Last-minute notification — enterprise customers need advance notice for their own planning",
                    "Framing it as an 'upgrade' without mentioning potential disruption — dishonest and erodes trust",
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

BREACH_DETAILS = [
    "an anomalous data exfiltration pattern from the customer database at 3 AM",
    "unauthorized API calls originating from a compromised service account",
    "a phishing campaign that compromised credentials of 3 engineering team members",
]

BREACH_SCOPES = [
    "the activity was limited to read-only access on non-sensitive metadata tables",
    "approximately 2,400 customer email addresses may have been exposed but no financial data",
    "the compromised accounts had access to staging environments but not production data",
]

BUDGET_REASONS = [
    "a 22% revenue miss in the last two quarters",
    "a strategic shift toward AI/ML capabilities requiring reallocation from infrastructure",
    "the board mandating a path to profitability within 4 quarters",
]

CUT_PERCENTS = ["15", "20", "25", "12"]

CUT_ACTIONS = [
    "cancelling 2 projects, reducing contractor headcount by 40%, and pausing all new hiring",
    "consolidating 3 teams into 2, eliminating one manager layer, and reducing tool spend",
    "closing the satellite engineering office, ending the innovation lab, and freezing promotions for one cycle",
]

VENDOR_NAMES = [
    "CloudBase", "DataStream", "AuthVault", "MetricPulse",
    "DeployForge", "SearchCore", "PipelineX", "CacheGrid",
]

VENDOR_ISSUES = [
    "a multi-region outage affecting their core API",
    "a data integrity issue in their latest release",
    "an unplanned maintenance window with no advance notice",
]

VENDOR_IMPACTS = [
    "complete loss of search functionality for 6 hours",
    "intermittent failures in authentication affecting 30% of login attempts",
    "degraded analytics pipeline processing, creating a 4-hour data backlog",
]

VENDOR_ETAS = ["4 hours", "8-12 hours", "no ETA provided yet", "end of business today"]

COMPLIANCE_ISSUES = [
    "storing unencrypted PII in logging infrastructure contrary to the data retention policy",
    "running without the required SOC 2 access controls on the admin interface",
    "processing EU customer data through a non-GDPR-compliant pipeline path",
]

COMPLIANCE_DURATIONS = ["approximately 6 months", "since the last infrastructure migration", "at least 3 quarters"]

COMPLIANCE_IMPACTS = [
    "the upcoming SOC 2 Type II audit",
    "GDPR compliance certification renewal",
    "the enterprise customer security review by NorthStar Financial",
]

# New template variable pools

ACQUIRED_COMPANIES = [
    "NovaByte", "SignalFrame", "DataWeave", "FlowStack",
]

ACQUIRED_SIZES = ["35", "60", "90", "120"]

ACQUIRED_SPECIALTIES = [
    "real-time ML inference at the edge",
    "privacy-preserving data analytics",
    "low-latency event streaming infrastructure",
    "natural language document understanding",
]

INTEGRATION_DETAILS = [
    "merging codebases, aligning on-call rotations, and migrating to a unified CI/CD pipeline",
    "consolidating cloud accounts, harmonizing coding standards, and integrating monitoring stacks",
    "unifying authentication systems, merging customer databases, and aligning sprint cadences",
]

CLOSE_TIMELINES = ["30 days", "6 weeks", "2 months"]

REVIEW_FINDINGS = [
    "that 3 team leads received 'needs improvement' ratings, the highest concentration in one org",
    "a 40% increase in 'considering leaving' responses in the anonymous engagement survey",
    "significant rating inflation — 85% of the org received 'exceeds expectations' despite flat performance metrics",
]

REVIEW_RATINGS = [
    "mixed feedback: strong technical judgment but concerns about team morale and attrition",
    "a pattern of delayed feedback and unclear expectations cited by multiple direct reports",
    "strong individual contributor praise but consistent themes of communication gaps with adjacent teams",
]

HR_FLAGS = [
    "2 exit interviews citing management style as the primary reason for leaving",
    "a potential bias pattern in promotion nominations across demographic lines",
    "a complaint about inconsistent performance standards within the team",
]

OLD_INFRAS = [
    "a self-hosted Kubernetes cluster", "the legacy monolithic deployment",
    "the on-premises data center", "the single-region AWS setup",
]

NEW_INFRAS = [
    "a managed multi-region Kubernetes service", "a microservices architecture on GCP",
    "a multi-cloud active-active setup", "a serverless event-driven platform",
]

MIGRATION_WINDOWS = [
    "Saturday 2 AM - 8 AM UTC", "Sunday 4 AM - 10 AM UTC",
    "Friday 11 PM - Saturday 5 AM UTC",
]

ROLLBACK_TIMES = ["45 minutes", "90 minutes", "2 hours"]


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
            "breach_detail": self.rng.choice(BREACH_DETAILS),
            "breach_scope": self.rng.choice(BREACH_SCOPES),
            "budget_reason": self.rng.choice(BUDGET_REASONS),
            "cut_percent": self.rng.choice(CUT_PERCENTS),
            "cut_action": self.rng.choice(CUT_ACTIONS),
            "vendor_name": self.rng.choice(VENDOR_NAMES),
            "vendor_issue": self.rng.choice(VENDOR_ISSUES),
            "vendor_impact": self.rng.choice(VENDOR_IMPACTS),
            "vendor_eta": self.rng.choice(VENDOR_ETAS),
            "system": self.rng.choice(SERVICES),
            "compliance_issue": self.rng.choice(COMPLIANCE_ISSUES),
            "compliance_duration": self.rng.choice(COMPLIANCE_DURATIONS),
            "compliance_impact": self.rng.choice(COMPLIANCE_IMPACTS),
            "acquired_company": self.rng.choice(ACQUIRED_COMPANIES),
            "acquired_size": self.rng.choice(ACQUIRED_SIZES),
            "acquired_specialty": self.rng.choice(ACQUIRED_SPECIALTIES),
            "integration_detail": self.rng.choice(INTEGRATION_DETAILS),
            "close_timeline": self.rng.choice(CLOSE_TIMELINES),
            "review_finding": self.rng.choice(REVIEW_FINDINGS),
            "review_rating": self.rng.choice(REVIEW_RATINGS),
            "hr_flag": self.rng.choice(HR_FLAGS),
            "old_infra": self.rng.choice(OLD_INFRAS),
            "new_infra": self.rng.choice(NEW_INFRAS),
            "migration_window": self.rng.choice(MIGRATION_WINDOWS),
            "rollback_time": self.rng.choice(ROLLBACK_TIMES),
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
