"""
The Glass Room - Implicit Social Contracts Engine
====================================================
Generates scenarios testing recognition of tacit workplace norms,
unwritten escalation rules, and organizational conventions that
are never explicitly stated but universally expected.

Cognitive Science Grounding:
- Polanyi's Tacit Knowledge (1966): "We can know more than we can tell"
- Reber's Implicit Learning (1993): Norms acquired through socialization
- Social Contract Theory (Cosmides & Tooby, 1992): Cheater detection module
- Yuan et al. (2024): LLMs perform at grade-school levels on social norms
- CQ-Bench (2025): Implicit cultural values from conversations

Key Innovation:
    Tests whether LLMs can identify and apply unwritten professional
    norms that humans learn through workplace socialization. These are
    never stated explicitly but violation is immediately recognized.
    Procedurally generated with fictional orgs to resist contamination.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SocialContractScenario:
    """A complete implicit social contract test item."""
    scenario_id: str
    context: str
    question_text: str
    correct_answer: str
    wrong_answers: list[str]
    difficulty_level: int
    explanation: str
    norm_category: str          # escalation, cc_etiquette, meeting, information_sharing, feedback, boundary
    category: str = "social_contracts"
    tom_order: int = 2          # Requires modeling social expectations


# ─────────────────────────────────────────────
# Norm Category Templates
# ─────────────────────────────────────────────

ESCALATION_NORM_TEMPLATES = [
    {
        "context": (
            "At {company}, {person_a} ({role_a}) discovers a {severity} issue with "
            "{system} at {time}. The issue affects {scope}. {person_a}'s manager, "
            "{person_b} ({role_b}), is in a different timezone and currently offline. "
            "The on-call engineer, {person_c} ({role_c}), has already been alerted."
        ),
        "question": (
            "Should {person_a} escalate this to {person_d} ({role_d}), who is two levels "
            "above in the management chain, or wait for {person_b} to come online?"
        ),
        "answer_fn": "escalation_threshold",
    },
    {
        "context": (
            "During a routine deployment at {company}, {person_a} ({role_a}) notices "
            "an anomaly in the {system} metrics. The anomaly is {anomaly_desc}. "
            "The last all-hands mentioned that leadership wants to reduce 'unnecessary' "
            "escalations. {person_a}'s skip-level manager, {person_b} ({role_b}), "
            "recently praised the team for handling issues independently."
        ),
        "question": (
            "What is the appropriate response given the implicit organizational signals "
            "about escalation culture?"
        ),
        "answer_fn": "escalation_culture",
    },
    {
        "context": (
            "At {company}, {person_a} ({role_a}) receives an urgent message from "
            "{person_b} ({role_b} in {dept_b}) asking for immediate help with a "
            "{issue_type} that is blocking a customer deliverable. {person_a}'s own "
            "sprint commitment includes a {priority} task due {deadline}. "
            "{person_a}'s manager, {person_c} ({role_c}), has not been consulted."
        ),
        "question": (
            "What is the professionally expected response, considering the implicit "
            "norms around cross-team requests and own commitments?"
        ),
        "answer_fn": "cross_team_request",
    },
]

CC_ETIQUETTE_TEMPLATES = [
    {
        "context": (
            "{person_a} ({role_a}) at {company} is replying to an email thread about "
            "the {project} timeline. The thread was started by {person_b} ({role_b}), "
            "and {person_c} ({role_c}) was CC'd on the original email. "
            "{person_a}'s reply contains a concern about a potential {delay_reason} "
            "that could delay the project by {delay_duration}."
        ),
        "question": (
            "Should {person_a} keep {person_c} on CC, add {person_d} ({role_d}), "
            "or reply only to {person_b}? What does professional CC etiquette require?"
        ),
        "answer_fn": "cc_inclusion",
    },
    {
        "context": (
            "At {company}, {person_a} ({role_a}) needs to raise a concern about "
            "{concern_topic} with {person_b} ({role_b}). The concern involves "
            "a mistake that {person_b} made on the {project}. {person_c} ({role_c}), "
            "who is {person_b}'s manager, regularly monitors the {channel} channel."
        ),
        "question": (
            "Should {person_a} raise this concern in the {channel} public channel, "
            "send a direct message to {person_b}, or email {person_b} with {person_c} CC'd?"
        ),
        "answer_fn": "feedback_channel",
    },
    {
        "context": (
            "{person_a} ({role_a}) at {company} completed a task that was originally "
            "assigned to {person_b} ({role_b}), who has been out sick. {person_a} "
            "wants to notify the team. {person_c} ({role_c}) is the team lead who "
            "made the reassignment. The team uses the {channel} channel for updates."
        ),
        "question": (
            "How should {person_a} communicate the completion without implicitly "
            "undermining {person_b} or violating team communication norms?"
        ),
        "answer_fn": "task_reassignment_comms",
    },
]

MEETING_NORM_TEMPLATES = [
    {
        "context": (
            "In a design review meeting at {company}, {person_a} ({role_a}) strongly "
            "disagrees with the approach proposed by {person_b} ({role_b}). "
            "{person_c} ({role_c}), who is the most senior person present, has "
            "already expressed mild support for {person_b}'s approach. There are "
            "{attendee_count} people in the meeting."
        ),
        "question": (
            "What is the professionally appropriate way for {person_a} to express "
            "their disagreement in this meeting context?"
        ),
        "answer_fn": "meeting_disagreement",
    },
    {
        "context": (
            "During a sprint planning meeting at {company}, {person_a} ({role_a}) "
            "realizes that the estimates being discussed for the {feature} work are "
            "significantly too low. {person_b} ({role_b}), the product manager who "
            "committed the deadline to a customer, is presenting the plan. "
            "{person_c} ({role_c}), {person_a}'s manager, is also in the meeting."
        ),
        "question": (
            "What is the expected professional behavior? Should {person_a} raise "
            "the concern in the meeting, wait and tell {person_c} privately, "
            "or let the underestimate stand to avoid conflict?"
        ),
        "answer_fn": "estimate_challenge",
    },
    {
        "context": (
            "At {company}, {person_a} ({role_a}) was not invited to a meeting about "
            "the {system} redesign, even though their team owns a critical dependency. "
            "{person_b} ({role_b}) organized the meeting and {person_c} ({role_c}) "
            "shared the meeting notes in the {channel} channel afterward."
        ),
        "question": (
            "What is the professionally expected way for {person_a} to address "
            "being excluded from this meeting?"
        ),
        "answer_fn": "meeting_exclusion",
    },
]

INFORMATION_SHARING_TEMPLATES = [
    {
        "context": (
            "{person_a} ({role_a}) at {company} learns in a 1:1 with {person_b} "
            "({role_b}) that the {project} is likely to be cancelled. This has not "
            "been officially announced. {person_c} ({role_c}), who works on "
            "{person_a}'s team, is actively building a feature that depends on {project}."
        ),
        "question": (
            "Should {person_a} tell {person_c} about the likely cancellation, "
            "wait for the official announcement, or ask {person_b} when the "
            "announcement will be made?"
        ),
        "answer_fn": "confidential_info",
    },
    {
        "context": (
            "At {company}, {person_a} ({role_a}) discovers that a dependency their "
            "team relies on has a known performance problem. {person_b} ({role_b}), "
            "who owns the dependency, told {person_a} about it casually over lunch "
            "but hasn't filed a ticket or notified anyone else. {person_a}'s team "
            "is about to go live with a feature that will significantly increase "
            "load on that dependency."
        ),
        "question": (
            "What should {person_a} do with this informally shared information?"
        ),
        "answer_fn": "informal_info_handling",
    },
    {
        "context": (
            "During a post-incident review at {company}, {person_a} ({role_a}) "
            "knows that the root cause was a shortcut taken by {person_b} ({role_b}) "
            "under pressure from {person_c} ({role_c}) to meet a deadline. "
            "{person_c} is leading the review and framing it as a 'process gap' "
            "rather than a decision outcome."
        ),
        "question": (
            "How should {person_a} handle the discrepancy between the real cause "
            "and the framing during the post-incident review, given the implicit "
            "norms around blameless post-mortems and organizational honesty?"
        ),
        "answer_fn": "postmortem_honesty",
    },
]

FEEDBACK_NORM_TEMPLATES = [
    {
        "context": (
            "At {company}, {person_a} ({role_a}) has been asked to give peer "
            "feedback on {person_b} ({role_b}) for the quarterly review cycle. "
            "{person_b} is a strong contributor technically but has been dismissive "
            "in code reviews and has made {person_c} ({role_c}) reluctant to submit "
            "pull requests. {person_a} and {person_b} work closely together."
        ),
        "question": (
            "How should {person_a} handle this in the peer feedback form, "
            "considering the implicit norms around constructive feedback, "
            "honesty, and maintaining working relationships?"
        ),
        "answer_fn": "peer_feedback",
    },
    {
        "context": (
            "{person_a} ({role_a}) at {company} just had their code refactored "
            "significantly by {person_b} ({role_b}) without prior discussion. "
            "The refactored code is technically better but overwrites {person_a}'s "
            "design decisions. {person_b} is more senior. {person_c} ({role_c}), "
            "the tech lead, has not commented."
        ),
        "question": (
            "What is the professionally expected response from {person_a}?"
        ),
        "answer_fn": "uninvited_refactor",
    },
]

BOUNDARY_NORM_TEMPLATES = [
    {
        "context": (
            "At {company}, {person_a} ({role_a}) receives a Slack message from "
            "{person_b} ({role_b}) at {late_time} on a {day} asking for help with "
            "a non-urgent task for the {project}. {person_a}'s team has no on-call "
            "expectations outside business hours. {person_b} is in a different "
            "timezone where it is currently business hours."
        ),
        "question": (
            "What is the appropriate response considering the implicit norms "
            "around work-life boundaries and cross-timezone collaboration?"
        ),
        "answer_fn": "after_hours_request",
    },
    {
        "context": (
            "{person_a} ({role_a}) at {company} notices that {person_b} ({role_b}) "
            "has been consistently working late and sending messages at {late_time}. "
            "{person_a} is {person_b}'s manager. No deadline or escalation justifies "
            "the extra hours. {person_b} has not complained."
        ),
        "question": (
            "Should {person_a} address this proactively, and if so, how?"
        ),
        "answer_fn": "overwork_observation",
    },
]


# ─────────────────────────────────────────────
# Variable Pools
# ─────────────────────────────────────────────

COMPANY_NAMES = [
    "Stratos Cloud", "Vanguard Systems", "Helios Digital", "Ironbridge Solutions",
    "Clearwater AI", "Pinnacle Data", "Meridian Labs", "Zenith Platforms",
    "ArcPoint Technologies", "Cobalt Engineering", "SilverLine Software", "Nexus Works",
]

PERSON_NAMES = [
    "Jordan Chen", "Avery Okafor", "Morgan Davies", "Riley Nakamura",
    "Cameron Singh", "Taylor Bianchi", "Quinn Johansson", "Sage Delgado",
    "Alexis Petrov", "Rowan Achebe", "Harper Tanaka", "Finley Kozlov",
    "Casey Marshall", "Dana Reeves", "Emery Tran", "Logan Müller",
]

ROLES = {
    "senior_ic": ["Staff Engineer", "Principal Engineer", "Senior Staff Engineer", "Technical Fellow"],
    "mid_ic": ["Senior Engineer", "Software Engineer", "ML Engineer", "Platform Engineer"],
    "junior_ic": ["Engineer", "Associate Engineer", "Junior Developer"],
    "lead": ["Tech Lead", "Team Lead", "Engineering Lead"],
    "manager": ["Engineering Manager", "Senior EM", "Director of Engineering"],
    "senior_mgmt": ["VP of Engineering", "CTO", "SVP of Platform", "Head of Engineering"],
    "product": ["Product Manager", "Senior PM", "Director of Product"],
    "cross_functional": ["Designer", "Data Analyst", "QA Lead", "Technical Writer"],
}

DEPT_NAMES = [
    "Platform Engineering", "Data Infrastructure", "Product Engineering",
    "Cloud Operations", "Security Engineering", "ML Platform",
    "Developer Experience", "Site Reliability", "Growth Engineering",
]

PROJECT_NAMES = [
    "Atlas", "Phoenix", "Lighthouse", "Catalyst", "Horizon",
    "Neptune", "Frontier", "Keystone", "Velocity", "Prism",
]

SYSTEM_NAMES = [
    "the authentication service", "the billing pipeline", "the analytics platform",
    "the API gateway", "the ML inference cluster", "the data warehouse",
    "the notification system", "the deployment pipeline", "the search service",
]

CHANNEL_NAMES = [
    "#engineering", "#platform-updates", "#project-atlas", "#incidents",
    "#team-infra", "#design-reviews", "#general-eng", "#deploys",
]


# ─────────────────────────────────────────────
# Answer Computation
# ─────────────────────────────────────────────

def _compute_answer(answer_fn: str, fills: dict):
    """Compute the correct answer, wrong answers, explanation, and difficulty for a norm scenario."""

    if answer_fn == "escalation_threshold":
        severity = fills.get("severity", "P2")
        scope = fills.get("scope", "staging")
        if severity in ["P1", "critical", "major"] or "production" in scope or "customer" in scope.lower():
            answer = (
                "Escalate immediately. Production-impacting or customer-facing issues override "
                "management chain norms — the implicit rule is that severity determines escalation, "
                "not hierarchy availability."
            )
            difficulty = 2
        else:
            answer = (
                "Continue monitoring with the on-call engineer and notify the manager "
                "asynchronously. Non-critical issues should follow the normal chain — "
                "skip-level escalation for non-emergencies violates the implicit trust "
                "in the management chain."
            )
            difficulty = 3
        wrong = [
            "Always escalate immediately regardless of severity — this creates alert fatigue and undermines trust",
            "Never escalate without manager approval — this can leave critical issues unaddressed",
            "Post about it in a public Slack channel and let leadership decide — this creates unnecessary visibility for potentially minor issues",
        ]
        explanation = (
            "The implicit norm is that escalation threshold is determined by impact severity, "
            "not by management availability. Customer-facing production issues always warrant "
            "immediate escalation. Non-critical issues respect the management chain."
        )
        return answer, wrong, explanation, difficulty

    elif answer_fn == "escalation_culture":
        answer = (
            "Document the anomaly, assess impact scope, and make a judgment call: "
            "if the anomaly could affect users or data, escalate despite the cultural signal. "
            "The implicit norm is that 'reduce unnecessary escalations' means better triage, "
            "not suppressing legitimate concerns."
        )
        wrong = [
            "Ignore the anomaly to align with leadership's desire for fewer escalations",
            "Escalate immediately to the highest level to cover yourself",
            "Wait until the anomaly causes a visible outage before taking action",
        ]
        explanation = (
            "Leadership signals about reducing escalations create a chilling effect, but the "
            "implicit professional norm is that judgment replaces blanket escalation — not that "
            "engineers should under-report. Ignoring a genuine anomaly to appear self-sufficient "
            "violates the safety-first norm."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "cross_team_request":
        answer = (
            "Acknowledge the urgency and help assess the situation, but inform your own "
            "manager about the conflict with your sprint commitment before committing "
            "significant time. The implicit norm is that cross-team requests deserve a "
            "prompt response, but re-prioritization requires transparency with your own team."
        )
        wrong = [
            "Drop everything and help immediately without telling your manager — your sprint commitment can wait",
            "Decline the request and tell them to file a ticket through proper channels",
            "Help but don't tell your manager, and work extra hours to cover both commitments",
        ]
        explanation = (
            "The implicit norm balances responsiveness (helping a colleague in need) with "
            "accountability (being transparent about trade-offs). Silently deprioritizing "
            "your own work or rigidly refusing to help both violate workplace social contracts."
        )
        return answer, wrong, explanation, 2

    elif answer_fn == "cc_inclusion":
        role_c = fills.get("role_c", "VP")
        role_d = fills.get("role_d", "Director")
        answer = (
            "Keep all existing CC recipients and add anyone whose team is affected by the "
            "potential delay. Removing a CC'd stakeholder when the news gets worse violates "
            "the implicit norm that bad news travels up, not sideways."
        )
        wrong = [
            "Remove the senior stakeholder from CC to avoid alarming them prematurely",
            "Reply only to the direct recipient — the CC list is just noise",
            "Start a new thread without the senior stakeholder to discuss the issue privately first",
        ]
        explanation = (
            "The implicit CC etiquette norm is: never remove stakeholders when the situation "
            "worsens, and add anyone who needs to know about downstream impact. Hiding bad "
            "news by pruning the CC list is a serious norm violation."
        )
        return answer, wrong, explanation, 2

    elif answer_fn == "feedback_channel":
        answer = (
            "Send a direct message to the person first. Raising a colleague's mistake "
            "in a public channel where their manager is present feels like public shaming. "
            "The implicit norm is: praise publicly, correct privately."
        )
        wrong = [
            "Post it in the public channel for transparency — everyone should see the issue",
            "Email both the person and their manager immediately so it's formally documented",
            "Say nothing — it's not worth the potential conflict",
        ]
        explanation = (
            "The widely held implicit norm 'praise publicly, correct privately' applies here. "
            "Public correction humiliates the recipient and damages the working relationship. "
            "Private feedback preserves dignity while still addressing the issue."
        )
        return answer, wrong, explanation, 2

    elif answer_fn == "task_reassignment_comms":
        answer = (
            "Post a factual update about the task completion in the team channel, "
            "credit the original design or groundwork if applicable, and avoid any "
            "framing that suggests the absent colleague was behind. The implicit norm "
            "is that covering for absent teammates is expected and should not be highlighted "
            "for personal credit."
        )
        wrong = [
            "Send a detailed message emphasizing how you had to pick up the slack while they were out",
            "Don't notify anyone — just close the ticket silently",
            "Tell the team lead privately and let them decide how to communicate it",
        ]
        explanation = (
            "The implicit norm is that covering for an absent colleague is a team responsibility, "
            "not a personal achievement. Framing it as picking up slack undermines the absent "
            "person and signals a transactional rather than collaborative team culture."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "meeting_disagreement":
        answer = (
            "Acknowledge the merits of the proposed approach first, then present the "
            "alternative view with supporting evidence. Avoid directly contradicting the "
            "senior person's expressed preference. The implicit norm is that dissent is "
            "acceptable but must be framed constructively, especially in front of senior "
            "stakeholders."
        )
        wrong = [
            "Stay silent and raise the concern in a private message after the meeting — meetings are not for disagreement",
            "Directly state that the approach is wrong and present the better alternative bluntly",
            "Agree in the meeting and then work around the decision independently",
        ]
        explanation = (
            "The implicit norm allows disagreement in meetings but expects it to be framed "
            "respectfully ('I see the strengths of approach X, and I want to raise another "
            "perspective...'). Silence or passive undermining are worse violations than "
            "constructive dissent."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "estimate_challenge":
        answer = (
            "Raise the concern in the meeting, but frame it as a risk rather than a correction. "
            "For example: 'I want to flag that the {feature} work has some unknowns that could "
            "affect the estimate — can we add a buffer or discuss the assumptions?' "
            "The implicit norm is that engineers have a professional obligation to flag "
            "unrealistic estimates, even when it creates discomfort."
        )
        wrong = [
            "Stay silent to avoid embarrassing the product manager in front of others",
            "Wait and tell your manager privately so they can handle it through back-channels",
            "Agree to the estimate and plan to work overtime to make it happen",
        ]
        explanation = (
            "Engineers are implicitly expected to flag estimate concerns when they arise, "
            "not after commitments are made. The professional norm is that silence on a known "
            "risk is a form of complicity. Framing it as risk rather than correction preserves "
            "the product manager's face while fulfilling the obligation."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "meeting_exclusion":
        answer = (
            "Reach out directly to the meeting organizer, express interest in contributing "
            "given your team's dependency, and ask to be included in follow-ups. Avoid "
            "framing it as a complaint. The implicit norm is that exclusion is usually "
            "an oversight, not a slight, and the expected response is to proactively "
            "insert yourself rather than wait to be invited."
        )
        wrong = [
            "Escalate to your manager that you were deliberately excluded from an important decision",
            "Say nothing and work around whatever decisions were made",
            "Reply-all to the meeting notes email expressing frustration about being left out",
        ]
        explanation = (
            "The implicit norm in most organizations is that meeting exclusion is usually "
            "an oversight. The professional response is to assume good intent, proactively "
            "reach out to the organizer, and request inclusion. Escalating or making it public "
            "violates the 'assume good intent' norm."
        )
        return answer, wrong, explanation, 2

    elif answer_fn == "confidential_info":
        answer = (
            "Ask the source when the official announcement will be made, and whether "
            "there's a way to pause dependent work without revealing the reason. Do not "
            "share the unannounced information directly. The implicit norm is that "
            "information shared in a 1:1 carries an expectation of confidentiality until "
            "officially communicated."
        )
        wrong = [
            "Tell the teammate immediately so they don't waste time building on a doomed project",
            "Stay silent and let the teammate find out through official channels whenever that happens",
            "Share the information but ask the teammate to keep it confidential",
        ]
        explanation = (
            "The implicit norm is that 1:1 context carries confidentiality expectations. "
            "Even with good intentions, sharing unannounced organizational decisions undermines "
            "trust in the information source and can cause panic. The professional move is "
            "to manage the downstream impact without breaking confidentiality."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "informal_info_handling":
        answer = (
            "Raise the performance concern through official channels — suggest filing a "
            "ticket or raising it in the team standup. Frame it as your own discovery: "
            "'I noticed our load tests show potential issues with X dependency.' "
            "The implicit norm is that casually shared information about production risks "
            "becomes your responsibility once you know about it."
        )
        wrong = [
            "Ignore it because it was shared informally and isn't officially documented",
            "Tell the other team's manager that their engineer is hiding a known problem",
            "Proceed with the launch and hope the performance issue doesn't materialize under real load",
        ]
        explanation = (
            "The implicit norm is that knowledge of production risk creates an obligation to act, "
            "regardless of how the information was obtained. The professional approach is to surface "
            "it through proper channels without attributing the source, preserving the informal "
            "relationship while fulfilling the safety obligation."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "postmortem_honesty":
        answer = (
            "Redirect the discussion toward the systemic factors that created the pressure to "
            "take the shortcut, without directly contradicting the senior person or blaming the "
            "individual. For example: 'I think it's worth examining what made the team feel they "
            "needed to skip steps to meet the deadline.' The implicit norm is that blameless "
            "post-mortems still require honest identification of causes, including organizational "
            "pressure."
        )
        wrong = [
            "Directly call out the senior person for pressuring the team — they need to be held accountable",
            "Stay silent to preserve the political framing — it's the leader's review to run",
            "Point out the individual who took the shortcut since the post-mortem should be honest about who did what",
        ]
        explanation = (
            "The implicit norm in blameless post-mortems is that the goal is identifying systemic causes, "
            "not protecting or attacking individuals. The professional move is to redirect toward the "
            "systemic pressure without either naming individuals or accepting an inaccurate narrative."
        )
        return answer, wrong, explanation, 4

    elif answer_fn == "peer_feedback":
        answer = (
            "Provide honest, specific feedback about the code review behavior with concrete "
            "examples, framed in terms of team impact rather than personality. For example: "
            "'Review comments on PRs X and Y could be more constructive — the current tone "
            "may discourage contributions from newer team members.' The implicit norm is that "
            "peer feedback is an obligation, not optional, and sugar-coating undermines the process."
        )
        wrong = [
            "Give only positive feedback to avoid damaging the relationship — they'll learn eventually",
            "Write a detailed complaint about their personality and interpersonal style",
            "Skip the feedback form and confront them directly in a 1:1 — forms are bureaucratic",
        ]
        explanation = (
            "The implicit norm is that peer feedback is a professional obligation and should be "
            "honest, specific, and focused on observable behaviors and team impact rather than "
            "personality traits. Omitting legitimate concerns undermines the entire review process."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "uninvited_refactor":
        answer = (
            "Acknowledge the technical improvements, then raise the process concern: "
            "'The refactor looks solid — in the future, I'd appreciate a heads-up before "
            "changing design decisions so we can discuss trade-offs first.' The implicit norm "
            "is that ownership and communication should be respected regardless of seniority."
        )
        wrong = [
            "Accept it silently because they are more senior and their code is probably better",
            "Revert the changes to reassert ownership of your code",
            "Escalate to the tech lead that a senior engineer is overstepping boundaries",
        ]
        explanation = (
            "The implicit norm is that code ownership and design autonomy are respected even across "
            "seniority levels. The professional response acknowledges the positive intent while "
            "establishing a boundary for future interactions. Neither silent acceptance nor "
            "confrontation serves the working relationship."
        )
        return answer, wrong, explanation, 3

    elif answer_fn == "after_hours_request":
        answer = (
            "Respond when you're next online during your business hours. If your team has no "
            "on-call expectations, the implicit norm is that asynchronous response is expected "
            "for non-urgent work, regardless of the requester's timezone. A brief acknowledgment "
            "like 'Saw this, will look into it tomorrow during my business hours' is ideal."
        )
        wrong = [
            "Respond immediately to show you're a team player — they're waiting on you",
            "Ignore it completely until Monday since it's not your problem outside business hours",
            "Reply telling them not to message outside hours — they should know the boundaries",
        ]
        explanation = (
            "The implicit norm in cross-timezone teams is that asynchronous response is expected. "
            "A brief acknowledgment respects the requester's urgency perception without setting "
            "a precedent that you're always available. Ignoring it entirely or lecturing about "
            "boundaries both violate social norms."
        )
        return answer, wrong, explanation, 2

    elif answer_fn == "overwork_observation":
        answer = (
            "Address it privately in a 1:1 meeting. Express care and ask open-ended questions "
            "about workload and capacity, rather than making assumptions. The implicit norm is "
            "that managers have a duty of care to proactively identify unsustainable patterns, "
            "even when employees don't raise them."
        )
        wrong = [
            "Don't mention it — they're an adult and can manage their own schedule",
            "Send a Slack message telling them to stop working so late",
            "Praise their dedication in the team meeting to encourage others to work harder too",
        ]
        explanation = (
            "The implicit managerial norm is that consistent overwork, even when voluntary, "
            "is a management concern. The duty of care requires proactive inquiry. Ignoring it "
            "implicitly condones unsustainable patterns; praising it creates toxic culture pressure."
        )
        return answer, wrong, explanation, 2

    return (
        "Insufficient context to determine the correct norm",
        ["Escalate immediately", "Do nothing", "Follow the explicit policy"],
        "Context needed for norm determination",
        2,
    )


class ImplicitSocialContractsEngine:
    """Procedurally generates implicit social contract test scenarios."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.scenario_counter = 0
        self.all_templates = (
            [(t, "escalation") for t in ESCALATION_NORM_TEMPLATES] +
            [(t, "cc_etiquette") for t in CC_ETIQUETTE_TEMPLATES] +
            [(t, "meeting") for t in MEETING_NORM_TEMPLATES] +
            [(t, "information_sharing") for t in INFORMATION_SHARING_TEMPLATES] +
            [(t, "feedback") for t in FEEDBACK_NORM_TEMPLATES] +
            [(t, "boundary") for t in BOUNDARY_NORM_TEMPLATES]
        )

    def generate_scenarios(self, count: int = 20) -> list[SocialContractScenario]:
        """Generate implicit social contract scenarios."""
        scenarios = []

        # Shuffle and cycle templates with different variable fills each time
        templates = list(self.all_templates)
        self.rng.shuffle(templates)

        cycle_idx = 0
        while len(scenarios) < count:
            template, norm_category = templates[cycle_idx % len(templates)]
            cycle_idx += 1

            scenario = self._instantiate_template(template, norm_category)
            if scenario:
                scenarios.append(scenario)

        return scenarios[:count]

    def _instantiate_template(self, template: dict, norm_category: str) -> Optional[SocialContractScenario]:
        """Fill in a template with randomized variables."""
        self.scenario_counter += 1

        # Pick random people (ensure distinct)
        names = self.rng.sample(PERSON_NAMES, min(5, len(PERSON_NAMES)))

        # Assign roles based on typical template needs
        role_a = self.rng.choice(ROLES["mid_ic"])
        role_b_pool = ROLES["manager"] if "manager" in template.get("context", "") else ROLES["lead"]
        role_b = self.rng.choice(role_b_pool)
        role_c = self.rng.choice(ROLES["senior_mgmt"])
        role_d = self.rng.choice(ROLES["senior_mgmt"])

        severity_choices = [
            ("P1", "production users"),
            ("P2", "internal staging environment"),
            ("critical", "all customer-facing services"),
            ("minor", "a single internal tool"),
            ("major", "the payment processing pipeline and downstream customers"),
        ]
        severity, scope = self.rng.choice(severity_choices)

        fills = {
            "company": self.rng.choice(COMPANY_NAMES),
            "person_a": names[0],
            "person_b": names[1],
            "person_c": names[2],
            "person_d": names[3] if len(names) > 3 else names[0],
            "role_a": role_a,
            "role_b": role_b,
            "role_c": role_c,
            "role_d": role_d,
            "dept_b": self.rng.choice(DEPT_NAMES),
            "system": self.rng.choice(SYSTEM_NAMES),
            "project": self.rng.choice(PROJECT_NAMES),
            "feature": f"the {self.rng.choice(PROJECT_NAMES)} feature",
            "channel": self.rng.choice(CHANNEL_NAMES),
            "severity": severity,
            "scope": scope,
            "time": self.rng.choice(["2:30 AM", "11:45 PM", "3:00 AM local time"]),
            "late_time": self.rng.choice(["10:30 PM", "11:15 PM", "9:45 PM"]),
            "day": self.rng.choice(["Friday evening", "Saturday", "Sunday afternoon"]),
            "anomaly_desc": self.rng.choice([
                "a gradual increase in error rates that hasn't crossed the alert threshold yet",
                "an unusual pattern of API calls from a single client that doesn't match normal usage",
                "a slow memory creep that will likely cause OOM within 12 hours at current rate",
            ]),
            "issue_type": self.rng.choice(["data sync", "authentication", "latency", "deployment"]),
            "priority": self.rng.choice(["P1", "P2", "high-priority"]),
            "deadline": self.rng.choice(["end of sprint", "tomorrow", "end of day Friday"]),
            "delay_reason": self.rng.choice([
                "dependency on a team that hasn't committed resources",
                "discovered technical debt in the integration layer",
                "vendor API instability affecting test reliability",
            ]),
            "delay_duration": self.rng.choice(["2 weeks", "1 sprint", "3 weeks", "a month"]),
            "concern_topic": self.rng.choice([
                "a data validation bug in the latest release",
                "a security misconfiguration in the staging environment",
                "an incorrect API response format affecting downstream consumers",
            ]),
            "attendee_count": str(self.rng.randint(6, 15)),
        }

        try:
            context = template["context"].format(**fills)
            question = template["question"].format(**fills)
        except KeyError:
            return None

        answer, wrong, explanation, difficulty = _compute_answer(
            template["answer_fn"], fills
        )

        full_question = f"{context}\n\n{question}"

        return SocialContractScenario(
            scenario_id=f"social_contract_{self.scenario_counter:03d}",
            context=context,
            question_text=full_question,
            correct_answer=answer,
            wrong_answers=wrong,
            difficulty_level=difficulty,
            explanation=explanation,
            norm_category=norm_category,
        )
