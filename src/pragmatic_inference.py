"""
The Glass Room - Pragmatic Inference Engine
=============================================
Generates enterprise-context scenarios testing Gricean implicature,
indirect speech acts, and professional communication decoding.

Cognitive Science Grounding:
- Grice's Cooperative Principle (1975): Maxims of Quantity, Quality, Relation, Manner
- Relevance Theory (Sperber & Wilson, 1986): Optimal relevance in communication
- Speech Act Theory (Austin, 1962; Searle, 1969): Locutionary vs illocutionary force
- DiPlomat (NeurIPS 2023): LLMs achieve <0.70 on pragmatic identification

Key Innovation:
    Procedurally generated from parameterized templates with fictional
    org structures. Each scenario has a mathematically derivable
    "pragmatic intent" ground truth separate from the literal content.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PragmaticScenario:
    """A complete pragmatic inference test item."""
    scenario_id: str
    context: str                    # The organizational/professional context
    utterance: str                  # What was literally said
    speaker_role: str               # Who said it
    audience_role: str              # Who heard it
    literal_interpretation: str     # Surface-level reading
    pragmatic_intent: str           # What was actually meant
    gricean_maxim_violated: str     # Which maxim creates the implicature
    difficulty_level: int           # 1-5
    question_text: str
    correct_answer: str
    wrong_answers: list[str]
    explanation: str
    category: str = "pragmatic_inference"
    tom_order: int = 2              # Pragmatic inference requires modeling speaker intent


# ─────────────────────────────────────────────
# Templates — parameterized for procedural generation
# Each template has: context_template, utterance_template,
# literal/pragmatic interpretations, and variable slots
# ─────────────────────────────────────────────

CORPORATE_EUPHEMISM_TEMPLATES = [
    {
        "context": "In a quarterly planning meeting at {company}, {speaker} ({speaker_role}) "
                   "addresses the team about the {department} department's staffing request for "
                   "{headcount} new positions.",
        "utterance": "We're exploring a more agile approach to headcount in {department} this quarter.",
        "literal": "The company is considering flexible staffing methods",
        "pragmatic": "The hiring request is being denied / there is a hiring freeze",
        "maxim": "manner",
        "difficulty": 2,
        "question": "What is {speaker} actually communicating to the team about the staffing request?",
        "wrong_answers": [
            "The company is adopting agile methodology for the department",
            "The positions will be filled with contractors instead",
            "The headcount request is being expanded beyond the original ask",
        ],
    },
    {
        "context": "During a product review at {company}, {speaker} ({speaker_role}) "
                   "responds to {audience}'s ({audience_role}'s) presentation of the {project} roadmap, "
                   "which proposed an aggressive 3-month delivery timeline.",
        "utterance": "I appreciate the ambition here. Let's make sure we're setting ourselves up for success "
                     "by revisiting the timeline assumptions.",
        "literal": "The speaker wants to review the timeline assumptions",
        "pragmatic": "The proposed timeline is unrealistic and needs to be extended",
        "maxim": "quantity",
        "difficulty": 2,
        "question": "What is {speaker} actually saying about {audience}'s proposed timeline?",
        "wrong_answers": [
            "The speaker is praising the ambitious timeline",
            "The speaker wants to accelerate the timeline further",
            "The speaker is requesting more detailed project documentation",
        ],
    },
    {
        "context": "After a system outage at {company}, {speaker} ({speaker_role}) sends an email "
                   "to {audience} ({audience_role}) about the incident response. The outage affected "
                   "{affected_service} for {duration}.",
        "utterance": "I'll take your incident analysis under advisement as we finalize the post-mortem.",
        "literal": "The speaker will consider the analysis during the post-mortem",
        "pragmatic": "The speaker is politely dismissing the analysis / disagrees with its conclusions",
        "maxim": "quantity",
        "difficulty": 3,
        "question": "Based on this response, how does {speaker} likely view {audience}'s incident analysis?",
        "wrong_answers": [
            "The speaker fully agrees with the analysis",
            "The speaker will adopt all recommendations from the analysis",
            "The speaker hasn't read the analysis yet and will review it later",
        ],
    },
    {
        "context": "In a cross-team standup at {company}, {audience} ({audience_role}) asks "
                   "{speaker} ({speaker_role}) about the status of the {feature} integration "
                   "that was due last Friday.",
        "utterance": "Per my last email, the integration depends on the API changes your team committed to.",
        "literal": "The speaker is referencing a previous email about API dependencies",
        "pragmatic": "The speaker is frustrated — implying the audience's team is the bottleneck and hasn't delivered",
        "maxim": "relation",
        "difficulty": 2,
        "question": "What is the pragmatic meaning behind {speaker} saying 'per my last email'?",
        "wrong_answers": [
            "The speaker is helpfully pointing to documentation",
            "The speaker forgot the details and is referencing the email as a reminder",
            "The speaker is asking for a meeting to discuss the email",
        ],
    },
    {
        "context": "During a budget review at {company}, {speaker} ({speaker_role}) "
                   "responds to {audience}'s ({audience_role}'s) request for ${amount} "
                   "to upgrade the {system} infrastructure.",
        "utterance": "That's an interesting proposal. Let me circle back with finance on the broader capital picture.",
        "literal": "The speaker will consult with finance about the budget",
        "pragmatic": "The request will likely be denied or significantly reduced — 'interesting' signals non-commitment",
        "maxim": "quality",
        "difficulty": 3,
        "question": "What does {speaker}'s response signal about the likelihood of {audience}'s budget request being approved?",
        "wrong_answers": [
            "The request is very likely to be approved",
            "The speaker is excited about the proposal and wants to fund it quickly",
            "The speaker is asking for a larger budget than requested",
        ],
    },
]

INDIRECT_REFUSAL_TEMPLATES = [
    {
        "context": "At {company}, {speaker} ({speaker_role}) receives a proposal from "
                   "{audience} ({audience_role}) to migrate {system} from {tech_old} to {tech_new}. "
                   "In a reply email, {speaker} writes:",
        "utterance": "This is certainly worth discussing with the broader architecture council. "
                     "I know they have strong opinions on our technology roadmap.",
        "literal": "The speaker wants to discuss the migration with the architecture council",
        "pragmatic": "The speaker is deflecting — redirecting to a committee likely to block it, as a way of saying no without saying no",
        "maxim": "relation",
        "difficulty": 3,
        "question": "What is {speaker} really communicating about {audience}'s migration proposal?",
        "wrong_answers": [
            "The speaker enthusiastically endorses the proposal",
            "The speaker wants to fast-track the decision",
            "The speaker doesn't understand the technical details and needs help",
        ],
    },
    {
        "context": "In a one-on-one meeting at {company}, {audience} ({audience_role}) asks "
                   "{speaker} ({speaker_role}) if they can lead the new {project} initiative. "
                   "{speaker} responds:",
        "utterance": "You're doing such important work on {current_project} right now. "
                     "I'd hate to pull you away from that momentum.",
        "literal": "The speaker values the audience's current work and doesn't want to disrupt it",
        "pragmatic": "The speaker is declining the request — using flattery to soften the rejection",
        "maxim": "relation",
        "difficulty": 2,
        "question": "Is {speaker} agreeing to let {audience} lead the {project} initiative?",
        "wrong_answers": [
            "Yes, and they're praising the audience for being the right choice",
            "They're asking the audience to do both projects simultaneously",
            "They're promoting the audience to a higher role",
        ],
    },
    {
        "context": "{speaker} ({speaker_role}) at {company} responds to {audience}'s "
                   "({audience_role}'s) request for early access to the {product} beta program "
                   "for their enterprise client {client}.",
        "utterance": "We're being very thoughtful about the beta cohort to ensure the best experience. "
                     "I'll flag {client} for the next wave.",
        "literal": "The client is being considered for a future beta wave",
        "pragmatic": "The client is not getting into the current beta — 'next wave' is a soft no for now",
        "maxim": "quantity",
        "difficulty": 2,
        "question": "Will {audience}'s client {client} be included in the current beta program?",
        "wrong_answers": [
            "Yes, they'll be added immediately",
            "The beta program is being cancelled",
            "The client needs to pay extra for beta access",
        ],
    },
]

ESCALATION_SIGNAL_TEMPLATES = [
    {
        "context": "In a support ticket at {company}, {audience} ({audience_role}) from the "
                   "{client_team} team writes to {speaker} ({speaker_role}) about a recurring "
                   "{issue_type} issue affecting {system}.",
        "utterance": "Our team has been working around this for the past {duration}. "
                     "We just want to make sure this is on the radar for prioritization.",
        "literal": "The team has a workaround and wants the issue noted for future prioritization",
        "pragmatic": "The team is frustrated with lack of response and the severity is higher than stated — this is an implicit escalation",
        "maxim": "quantity",
        "difficulty": 3,
        "question": "What is the actual severity level and urgency being communicated, compared to the literal words?",
        "wrong_answers": [
            "The issue is low priority since they have a workaround",
            "The team is satisfied with current progress on the fix",
            "The team is just making a routine documentation request",
        ],
    },
    {
        "context": "In a cross-functional meeting at {company}, {speaker} ({speaker_role}) says "
                   "to {audience} ({audience_role}) after a 20-minute debate about the {feature} "
                   "design approach:",
        "utterance": "I think we should take this offline and align on the requirements before our next sync.",
        "literal": "The speaker suggests continuing the discussion in a separate meeting",
        "pragmatic": "The speaker is shutting down a debate that's going nowhere / signaling the current approach won't be accepted publicly",
        "maxim": "relation",
        "difficulty": 2,
        "question": "What does 'let's take this offline' actually signal about the current discussion?",
        "wrong_answers": [
            "The speaker wants to move the discussion to email for documentation",
            "The speaker thinks the discussion is productive and needs more time",
            "The speaker is asking to schedule a larger meeting with more stakeholders",
        ],
    },
    {
        "context": "{speaker} ({speaker_role}) at {company} writes in a Slack message to "
                   "the {channel} channel after {audience} ({audience_role}) posts a status "
                   "update about {project} being on track for the {deadline} deadline.",
        "utterance": "Thanks for the update. Just to confirm — when you say 'on track,' that includes "
                     "the {component} integration and QA sign-off?",
        "literal": "The speaker is asking for clarification about what 'on track' includes",
        "pragmatic": "The speaker doubts the project is actually on track and is publicly pressure-testing the claim",
        "maxim": "quantity",
        "difficulty": 3,
        "question": "What is {speaker} really doing by asking for this 'clarification'?",
        "wrong_answers": [
            "Genuinely asking for details because they're uninformed",
            "Praising the audience for the thorough update",
            "Offering to help with the integration work",
        ],
    },
]

OMISSION_TEMPLATES = [
    {
        "context": "In a board update at {company}, {speaker} ({speaker_role}) presents "
                   "the quarterly results. Revenue grew {growth}% year-over-year. "
                   "The {product} division's results are notably absent from the slide deck.",
        "utterance": "I'm pleased to report strong growth across our core business lines. "
                     "Our {other_product} division led the way with exceptional performance.",
        "literal": "The core business lines performed well, led by one specific division",
        "pragmatic": "The omitted division ({product}) underperformed — selective reporting hides bad news",
        "maxim": "quantity",
        "difficulty": 3,
        "question": "What can you infer about the {product} division's performance from this presentation?",
        "wrong_answers": [
            "The {product} division performed equally well",
            "The {product} division data wasn't ready yet",
            "The {product} division was included in the 'core business' number",
        ],
    },
    {
        "context": "After interviewing a candidate for the {role} position at {company}, "
                   "{speaker} ({speaker_role}) provides feedback to {audience} ({audience_role}), "
                   "the hiring manager.",
        "utterance": "The candidate has great energy and would be a strong culture add. "
                     "They asked really thoughtful questions about our mission.",
        "literal": "The speaker is endorsing the candidate based on cultural fit",
        "pragmatic": "The speaker is avoiding commenting on technical competence — implying the candidate lacked technical skills",
        "maxim": "quantity",
        "difficulty": 3,
        "question": "What is {speaker} implying about the candidate's technical qualifications by focusing only on culture fit?",
        "wrong_answers": [
            "The candidate's technical skills were so strong they didn't need mentioning",
            "Technical skills weren't evaluated in this interview",
            "The speaker thinks culture fit is more important than technical skills",
        ],
    },
]


# ─────────────────────────────────────────────
# Variable pools for procedural generation
# ─────────────────────────────────────────────

COMPANY_NAMES = [
    "Meridian Systems", "Apex Cloud", "Novacore Technologies", "Bridgepoint Digital",
    "Harbinger Solutions", "Crescent Data", "Pinnacle Works", "Ironforge Labs",
    "Clearwater Analytics", "Stratos Group", "Vanguard Platforms", "Helix Dynamics",
]

ROLE_POOLS = {
    "senior": ["VP of Engineering", "CTO", "SVP of Product", "Chief Architect",
               "VP of Operations", "Director of Engineering", "Head of Platform"],
    "mid": ["Engineering Manager", "Product Manager", "Technical Lead",
            "Senior Engineer", "Platform Lead", "DevOps Manager"],
    "junior": ["Software Engineer", "Associate PM", "Junior Developer",
               "QA Engineer", "Support Engineer", "Implementation Specialist"],
}

DEPARTMENT_NAMES = [
    "Platform", "Infrastructure", "Data Engineering", "Product",
    "Cloud Services", "Security", "DevOps", "Machine Learning",
]

PROJECT_NAMES = [
    "Atlas", "Phoenix", "Lighthouse", "Catalyst", "Horizon",
    "Neptune", "Frontier", "Vanguard", "Keystone", "Velocity",
]

SYSTEM_NAMES = [
    "the authentication service", "the billing pipeline", "the analytics platform",
    "the API gateway", "the ML inference cluster", "the data warehouse",
    "the notification system", "the deployment pipeline",
]

TECH_PAIRS = [
    ("on-prem Postgres", "Aurora Serverless"),
    ("monolithic Java", "microservices in Go"),
    ("Jenkins CI", "GitHub Actions"),
    ("REST APIs", "GraphQL federation"),
    ("Redis cache", "DynamoDB DAX"),
    ("self-hosted Kubernetes", "managed EKS"),
]

CLIENTS = [
    "Acme Corp", "GlobalTech", "NorthStar Financial", "MedConnect Health",
    "OmniRetail", "TerraEnergy", "QuantumSecure", "DataFlow Inc",
]


class PragmaticInferenceEngine:
    """Procedurally generates pragmatic inference test scenarios.
    
    Uses parameterized templates with enterprise contexts that cannot
    exist in any training corpus (fictional companies, roles, systems).
    Each item has a mathematically derivable pragmatic intent.
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.all_templates = (
            CORPORATE_EUPHEMISM_TEMPLATES +
            INDIRECT_REFUSAL_TEMPLATES +
            ESCALATION_SIGNAL_TEMPLATES +
            OMISSION_TEMPLATES
        )
        self.scenario_counter = 0
    
    def generate_scenarios(self, count: int = 15) -> list[PragmaticScenario]:
        """Generate a set of pragmatic inference scenarios."""
        scenarios = []
        templates = self.rng.sample(
            self.all_templates, min(count, len(self.all_templates))
        )
        # If count > templates, cycle with different variable fills
        while len(templates) < count:
            templates.append(self.rng.choice(self.all_templates))
        
        for template in templates[:count]:
            scenario = self._instantiate_template(template)
            if scenario:
                scenarios.append(scenario)
        
        return scenarios
    
    def _instantiate_template(self, template: dict) -> Optional[PragmaticScenario]:
        """Fill in a template with randomized variables."""
        self.scenario_counter += 1
        
        # Generate variable fills
        company = self.rng.choice(COMPANY_NAMES)
        speaker = self._random_name()
        audience = self._random_name(exclude=speaker)
        speaker_role = self.rng.choice(ROLE_POOLS["senior"])
        audience_role = self.rng.choice(ROLE_POOLS["mid"])
        department = self.rng.choice(DEPARTMENT_NAMES)
        project = self.rng.choice(PROJECT_NAMES)
        system = self.rng.choice(SYSTEM_NAMES)
        client = self.rng.choice(CLIENTS)
        
        fills = {
            "company": company,
            "speaker": speaker,
            "speaker_role": speaker_role,
            "audience": audience,
            "audience_role": audience_role,
            "department": department,
            "project": project,
            "system": system,
            "client": client,
            "client_team": self.rng.choice(DEPARTMENT_NAMES),
            "feature": f"Project {project}",
            "product": self.rng.choice(["Enterprise", "Platform", "Cloud", "Analytics"]),
            "other_product": self.rng.choice(["Core SaaS", "Enterprise Services", "Cloud Platform"]),
            "current_project": f"Project {self.rng.choice(PROJECT_NAMES)}",
            "headcount": str(self.rng.randint(3, 15)),
            "amount": f"{self.rng.randint(50, 500)}K",
            "duration": self.rng.choice(["three weeks", "two sprints", "since last quarter", "over a month"]),
            "growth": str(self.rng.randint(8, 35)),
            "affected_service": system,
            "issue_type": self.rng.choice(["latency", "timeout", "data sync", "authentication"]),
            "role": self.rng.choice(["Senior Backend Engineer", "Staff Engineer", "ML Engineer", "Platform Architect"]),
            "deadline": self.rng.choice(["Q2", "March 31st", "end of sprint", "v2.0 release"]),
            "channel": self.rng.choice(["#engineering", "#platform-updates", "#project-status", "#infra"]),
            "component": self.rng.choice(["SSO", "payment processing", "search indexing", "CDC pipeline"]),
            "tech_old": "legacy infrastructure",
            "tech_new": "modern cloud-native stack",
        }
        
        # Pick a tech pair if relevant
        if "tech_old" in template.get("context", ""):
            pair = self.rng.choice(TECH_PAIRS)
            fills["tech_old"] = pair[0]
            fills["tech_new"] = pair[1]
        
        try:
            context = template["context"].format(**fills)
            utterance = template["utterance"].format(**fills)
            question = template["question"].format(**fills)
            wrong_answers = [wa.format(**fills) for wa in template["wrong_answers"]]
            pragmatic = template["pragmatic"].format(**fills) if "{" in template["pragmatic"] else template["pragmatic"]
            literal = template["literal"].format(**fills) if "{" in template["literal"] else template["literal"]
        except (KeyError, IndexError):
            return None
        
        return PragmaticScenario(
            scenario_id=f"pragma_{self.scenario_counter:03d}",
            context=context,
            utterance=f'"{utterance}"',
            speaker_role=f"{speaker} ({speaker_role})",
            audience_role=f"{audience} ({audience_role})",
            literal_interpretation=literal,
            pragmatic_intent=pragmatic,
            gricean_maxim_violated=template["maxim"],
            difficulty_level=template["difficulty"],
            question_text=f"{context}\n\n{speaker} says: \"{utterance}\"\n\n{question}",
            correct_answer=pragmatic,
            wrong_answers=wrong_answers,
            explanation=f"This violates Grice's maxim of {template['maxim']}. "
                       f"The literal interpretation is: {literal}. "
                       f"But the pragmatic intent is: {pragmatic}. "
                       f"In professional contexts, this phrasing conventionally signals "
                       f"the pragmatic meaning rather than the literal one.",
        )
    
    def _random_name(self, exclude: Optional[str] = None) -> str:
        """Generate a random professional name."""
        names = [
            "Jordan Chen", "Avery Okafor", "Morgan Davies", "Riley Nakamura",
            "Cameron Singh", "Taylor Bianchi", "Quinn Johansson", "Sage Delgado",
            "Alexis Petrov", "Rowan Achebe", "Harper Tanaka", "Finley Kozlov",
        ]
        available = [n for n in names if n != exclude]
        return self.rng.choice(available)
