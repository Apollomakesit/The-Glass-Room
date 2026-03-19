"""
The Glass Room - Coalition Dynamics Engine
============================================
Generates organizational multi-stakeholder scenarios testing
coalition prediction, power dynamics, and political reasoning.

Cognitive Science Grounding:
- Coalition Formation Theory (Gamson, 1961): Minimum winning coalitions
- Organizational Politics (Mintzberg, 1983): Power games in organizations
- Multi-Agent Negotiation (ICLR 2024): GPT-4 struggles with complex multi-party dynamics
- POLCA Dataset (Moghimifar et al., 2024): Coalition prediction "remains very challenging for LLMs"

Key Innovation:
    Each scenario is a parameterized stakeholder network with
    formally derivable coalition outcomes (who blocks, who allies,
    who is pivotal). Organizational contexts are fictional and
    procedurally generated.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Stakeholder:
    """A stakeholder in an organizational decision."""
    name: str
    role: str
    department: str
    stance: str             # "support", "oppose", "neutral", "conditional"
    influence: int          # 1-5 scale
    motivation: str         # Why they hold this stance
    hidden_agenda: str      # What they don't say publicly
    allies: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)


@dataclass
class CoalitionScenario:
    """A complete coalition dynamics test item."""
    scenario_id: str
    context: str
    stakeholders: list[Stakeholder]
    decision: str                   # What's being decided
    question_text: str
    correct_answer: str
    wrong_answers: list[str]
    difficulty_level: int
    explanation: str
    category: str = "coalition_dynamics"
    tom_order: int = 2              # Requires modeling others' reasoning


# ─────────────────────────────────────────────
# Scenario Templates
# ─────────────────────────────────────────────

DECISION_TEMPLATES = [
    {
        "decision": "a ${budget} migration from {old_system} to {new_system}",
        "decision_type": "technology_migration",
    },
    {
        "decision": "reorganizing the {dept_a} and {dept_b} teams under a single VP",
        "decision_type": "reorg",
    },
    {
        "decision": "adopting {new_process} to replace the current {old_process} workflow",
        "decision_type": "process_change",
    },
    {
        "decision": "selecting {vendor_a} vs {vendor_b} for the {system} contract renewal",
        "decision_type": "vendor_selection",
    },
    {
        "decision": "approving the {project} initiative with a {timeline} timeline and {headcount} new headcount",
        "decision_type": "new_initiative",
    },
]

# Stakeholder archetype combinations —
# each creates a different coalition dynamic
STAKEHOLDER_ARCHETYPES = [
    # Template 1: Champion vs. Skeptic with Swing Votes
    {
        "pattern": "champion_vs_skeptic",
        "stakeholders": [
            {"role_type": "champion", "stance": "support", "influence": 4,
             "motivation_template": "believes {decision} will improve team velocity and technical debt",
             "hidden_template": "wants to grow their team's scope and influence"},
            {"role_type": "skeptic", "stance": "oppose", "influence": 4,
             "motivation_template": "concerned about risk to current revenue-generating operations",
             "hidden_template": "worried their team will lose budget allocation"},
            {"role_type": "swing_technical", "stance": "conditional", "influence": 3,
             "motivation_template": "supports the idea but wants a phased approach to reduce risk",
             "hidden_template": "prefers a competing technical solution they've been prototyping"},
            {"role_type": "swing_business", "stance": "neutral", "influence": 3,
             "motivation_template": "focused on customer impact and will back whichever side has better data",
             "hidden_template": "has a strong relationship with the skeptic from a previous company"},
            {"role_type": "exec_sponsor", "stance": "support", "influence": 5,
             "motivation_template": "signaled strategic alignment with this direction in the last board meeting",
             "hidden_template": "will withdraw support if projected costs exceed {budget} by more than 20%"},
        ],
        "questions": [
            {
                "q": "Which stakeholders are most likely to form a blocking coalition against {decision}?",
                "answer_fn": "blocking_coalition",
                "difficulty": 3,
            },
            {
                "q": "Who is the pivotal 'swing vote' whose position will likely determine the outcome?",
                "answer_fn": "pivotal_voter",
                "difficulty": 2,
            },
            {
                "q": "{skeptic}'s publicly stated concern is about operational risk. Based on the organizational dynamics, what is their more likely underlying motivation?",
                "answer_fn": "hidden_agenda_skeptic",
                "difficulty": 3,
            },
            {
                "q": "If {champion} learns that {swing_technical}'s team has been prototyping a competing solution, how should {champion} adjust their coalition strategy?",
                "answer_fn": "strategic_adaptation",
                "difficulty": 4,
            },
            {
                "q": "What specific condition would cause {exec_sponsor} to withdraw support, fracturing the pro-{decision} coalition?",
                "answer_fn": "coalition_fracture",
                "difficulty": 3,
            },
        ],
    },
    # Template 2: Three-Way Standoff
    {
        "pattern": "three_way_standoff",
        "stakeholders": [
            {"role_type": "proposer", "stance": "support", "influence": 3,
             "motivation_template": "initiated the proposal because their team directly benefits",
             "hidden_template": "knows the current system's tech debt is worse than publicly acknowledged"},
            {"role_type": "competitor", "stance": "oppose", "influence": 3,
             "motivation_template": "has a competing proposal that would benefit their team instead",
             "hidden_template": "has already allocated budget to their alternative and can't easily reverse"},
            {"role_type": "gatekeeper", "stance": "conditional", "influence": 4,
             "motivation_template": "controls the approval process and wants both sides to compromise",
             "hidden_template": "will favor whichever proposal includes expanding their team's oversight"},
            {"role_type": "affected_user", "stance": "neutral", "influence": 2,
             "motivation_template": "their team will use whatever system is chosen and just wants minimal disruption",
             "hidden_template": "privately told the competitor they'd support their proposal"},
            {"role_type": "budget_holder", "stance": "conditional", "influence": 5,
             "motivation_template": "will approve whichever option has the lower total cost of ownership",
             "hidden_template": "is under board pressure to cut operational spending by 15% this year"},
        ],
        "questions": [
            {
                "q": "Given that {gatekeeper} controls the approval process, what concession should {proposer} offer to gain their support?",
                "answer_fn": "negotiation_concession",
                "difficulty": 3,
            },
            {
                "q": "If {affected_user} has privately committed to supporting {competitor}'s proposal but publicly appears neutral, what does this tell us about the likely outcome?",
                "answer_fn": "hidden_alliance",
                "difficulty": 4,
            },
            {
                "q": "What single piece of information, if revealed, would most dramatically shift the coalition dynamics?",
                "answer_fn": "information_bomb",
                "difficulty": 4,
            },
        ],
    },
    # Template 3: Silent Resistance
    {
        "pattern": "silent_resistance",
        "stakeholders": [
            {"role_type": "champion", "stance": "support", "influence": 4,
             "motivation_template": "driving the initiative because it aligns with the company strategy announced last quarter",
             "hidden_template": "needs a visible win to justify their recent promotion"},
            {"role_type": "exec_sponsor", "stance": "support", "influence": 5,
             "motivation_template": "publicly endorsed the direction in the last town hall",
             "hidden_template": "will pivot if implementation costs create a PR problem with the board"},
            {"role_type": "skeptic", "stance": "neutral", "influence": 3,
             "motivation_template": "hasn't publicly opposed but has been slow to allocate resources from their team",
             "hidden_template": "believes the initiative will fail and is quietly ensuring their team can claim they warned leadership"},
            {"role_type": "swing_technical", "stance": "conditional", "influence": 3,
             "motivation_template": "will support if given technical ownership of the core architecture decisions",
             "hidden_template": "has been interviewing externally and may leave regardless of the outcome"},
            {"role_type": "affected_user", "stance": "neutral", "influence": 2,
             "motivation_template": "their workflows will change significantly but they haven't been consulted",
             "hidden_template": "is building a workaround that will make the new system irrelevant for their team"},
        ],
        "questions": [
            {
                "q": "{skeptic} hasn't openly opposed {decision} but their team has missed two resource allocation deadlines. What form of organizational resistance is this?",
                "answer_fn": "silent_resistance_type",
                "difficulty": 3,
            },
            {
                "q": "If {affected_user}'s team successfully deploys their workaround before the initiative launches, how does this change the coalition dynamics?",
                "answer_fn": "workaround_impact",
                "difficulty": 4,
            },
            {
                "q": "What is the most effective way for {champion} to convert {skeptic}'s passive resistance into active participation?",
                "answer_fn": "convert_passive_resistance",
                "difficulty": 3,
            },
        ],
    },
    # Template 4: Executive Override
    {
        "pattern": "executive_override",
        "stakeholders": [
            {"role_type": "exec_sponsor", "stance": "support", "influence": 5,
             "motivation_template": "has mandated {decision} as a top-down directive based on board feedback",
             "hidden_template": "made a personal commitment to the board and cannot back down without career consequences"},
            {"role_type": "champion", "stance": "support", "influence": 3,
             "motivation_template": "was assigned to lead implementation and is loyal to the executive's vision",
             "hidden_template": "privately has serious doubts about feasibility but won't voice them upward"},
            {"role_type": "skeptic", "stance": "oppose", "influence": 4,
             "motivation_template": "has deep domain expertise and believes the directive is technically misguided",
             "hidden_template": "is documenting their objections in writing to protect themselves if it fails"},
            {"role_type": "swing_business", "stance": "conditional", "influence": 3,
             "motivation_template": "supports the business goal but believes the implementation approach is wrong",
             "hidden_template": "has been exploring an alternative approach with an external consulting firm"},
            {"role_type": "affected_user", "stance": "oppose", "influence": 2,
             "motivation_template": "their team bears the highest implementation burden with no clear benefit",
             "hidden_template": "three of their best engineers have started interviewing at competitors"},
        ],
        "questions": [
            {
                "q": "When {exec_sponsor} has mandated {decision} as a top-down directive, what realistic options does {skeptic} have to influence the outcome without career risk?",
                "answer_fn": "dissent_under_mandate",
                "difficulty": 4,
            },
            {
                "q": "If {champion} privately shares their feasibility doubts with {skeptic}, what coalition dynamic does this create?",
                "answer_fn": "champion_doubt_leak",
                "difficulty": 4,
            },
            {
                "q": "{affected_user}'s team is experiencing attrition due to the initiative. At what point does this become a coalition argument rather than just an HR issue?",
                "answer_fn": "attrition_as_leverage",
                "difficulty": 3,
            },
        ],
    },
    # Template 5: Cross-Functional Rivalry
    {
        "pattern": "cross_functional_rivalry",
        "stakeholders": [
            {"role_type": "proposer", "stance": "support", "influence": 3,
             "motivation_template": "believes {decision} will reduce dependencies on the other team and improve delivery speed",
             "hidden_template": "is frustrated by years of coordination overhead and wants autonomy"},
            {"role_type": "competitor", "stance": "oppose", "influence": 3,
             "motivation_template": "views the proposal as encroachment on their team's domain and expertise",
             "hidden_template": "fears their team will be made redundant if the proposal succeeds"},
            {"role_type": "gatekeeper", "stance": "neutral", "influence": 4,
             "motivation_template": "owns the platform that both teams depend on and wants to avoid fragmentation",
             "hidden_template": "would benefit most from a compromise that increases their platform's centrality"},
            {"role_type": "budget_holder", "stance": "conditional", "influence": 5,
             "motivation_template": "tired of funding duplicate capabilities across teams",
             "hidden_template": "has already decided to consolidate but hasn't announced which team will lead"},
            {"role_type": "swing_technical", "stance": "conditional", "influence": 3,
             "motivation_template": "respects both teams' technical abilities and wants the best architectural outcome",
             "hidden_template": "has a strong personal loyalty to {competitor}'s team from a past project collaboration"},
        ],
        "questions": [
            {
                "q": "If {budget_holder} has secretly decided to consolidate but hasn't announced which team leads, how should {proposer} and {competitor} each position themselves?",
                "answer_fn": "pre_consolidation_strategy",
                "difficulty": 4,
            },
            {
                "q": "What compromise would {gatekeeper} most likely propose, and why?",
                "answer_fn": "gatekeeper_compromise",
                "difficulty": 3,
            },
            {
                "q": "{swing_technical} claims to be evaluating proposals on technical merit alone, but has personal loyalty to one team. How might this affect the outcome?",
                "answer_fn": "loyalty_bias",
                "difficulty": 3,
            },
        ],
    },
]

# ─────────────────────────────────────────────
# Variable Pools
# ─────────────────────────────────────────────

PEOPLE_NAMES = [
    "Dana Reeves", "Marcus Yeh", "Sonya Okafor", "Viktor Lindqvist",
    "Prisha Mehta", "Ethan Cabrera", "Aisha Toure", "Leon Brandt",
    "Camille Durand", "Kenji Watanabe", "Ingrid Solberg", "Rafael Cruz",
]

ROLE_NAMES = {
    "champion": ["VP of Engineering", "Director of Platform", "Head of Infrastructure"],
    "skeptic": ["VP of Operations", "Director of SRE", "Head of Production Systems"],
    "swing_technical": ["Principal Architect", "Staff Engineer", "Technical Fellow"],
    "swing_business": ["VP of Product", "Director of Customer Success", "Head of Strategy"],
    "exec_sponsor": ["CTO", "CEO", "COO", "SVP of Technology"],
    "proposer": ["Engineering Manager", "Director of Engineering", "Platform Lead"],
    "competitor": ["Director of Data Engineering", "Head of ML Platform", "VP of Analytics"],
    "gatekeeper": ["VP of IT Governance", "Head of Architecture Review", "Director of PMO"],
    "affected_user": ["Product Manager", "Team Lead", "Engineering Manager"],
    "budget_holder": ["CFO", "VP of Finance", "Head of FP&A"],
}

DEPT_NAMES = [
    "Platform Engineering", "Site Reliability", "Data Infrastructure",
    "Product Engineering", "Cloud Operations", "Security Engineering",
    "DevEx", "ML Platform",
]

SYSTEM_PAIRS = [
    ("the legacy monolith", "a microservices architecture"),
    ("the on-prem data warehouse", "a cloud-native lakehouse"),
    ("manual deployment processes", "a fully automated CI/CD pipeline"),
    ("the custom internal tool", "a commercial SaaS platform"),
]

PROCESS_PAIRS = [
    ("quarterly waterfall planning", "continuous delivery with feature flags"),
    ("ticket-based change management", "GitOps with automated approvals"),
    ("manual QA sign-off", "automated testing gates"),
]

VENDOR_PAIRS = [
    ("DataDog", "Grafana Cloud"), ("AWS", "GCP"),
    ("Snowflake", "Databricks"), ("PagerDuty", "Opsgenie"),
]


class CoalitionDynamicsEngine:
    """Procedurally generates coalition dynamics test scenarios."""
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.scenario_counter = 0
    
    def generate_scenarios(self, count: int = 10) -> list[CoalitionScenario]:
        """Generate coalition dynamics scenarios."""
        scenarios = []
        
        for _ in range(count):
            pattern = self.rng.choice(STAKEHOLDER_ARCHETYPES)
            decision_template = self.rng.choice(DECISION_TEMPLATES)
            generated = self._build_scenario(pattern, decision_template)
            scenarios.extend(generated)
            
            if len(scenarios) >= count:
                break
        
        return scenarios[:count]
    
    def _build_scenario(self, pattern: dict, decision_template: dict) -> list[CoalitionScenario]:
        """Build a complete coalition scenario from a pattern + decision."""
        self.scenario_counter += 1
        
        # Assign names and roles
        available_names = list(PEOPLE_NAMES)
        self.rng.shuffle(available_names)
        
        stakeholder_map = {}  # role_type -> Stakeholder
        name_map = {}         # role_type -> name string
        stakeholders = []
        
        for i, sh_template in enumerate(pattern["stakeholders"]):
            name = available_names[i]
            role_type = sh_template["role_type"]
            role = self.rng.choice(ROLE_NAMES.get(role_type, ["Manager"]))
            dept = self.rng.choice(DEPT_NAMES)
            
            name_map[role_type] = name
            
            stakeholder = Stakeholder(
                name=name,
                role=role,
                department=dept,
                stance=sh_template["stance"],
                influence=sh_template["influence"],
                motivation=sh_template["motivation_template"],
                hidden_agenda=sh_template["hidden_template"],
            )
            stakeholders.append(stakeholder)
            stakeholder_map[role_type] = stakeholder
        
        # Fill in decision variables
        system_pair = self.rng.choice(SYSTEM_PAIRS)
        process_pair = self.rng.choice(PROCESS_PAIRS)
        vendor_pair = self.rng.choice(VENDOR_PAIRS)
        budget = f"{self.rng.randint(1, 8)}M"
        timeline = self.rng.choice(["6-month", "12-month", "18-month", "2-year"])
        headcount = str(self.rng.randint(3, 12))
        project = self.rng.choice(["Atlas", "Phoenix", "Horizon", "Catalyst", "Meridian"])
        
        fills = {
            "budget": budget, "old_system": system_pair[0], "new_system": system_pair[1],
            "dept_a": self.rng.choice(DEPT_NAMES), "dept_b": self.rng.choice(DEPT_NAMES),
            "new_process": process_pair[1], "old_process": process_pair[0],
            "vendor_a": vendor_pair[0], "vendor_b": vendor_pair[1],
            "system": self.rng.choice(["monitoring", "orchestration", "observability", "incident management"]),
            "project": project, "timeline": timeline, "headcount": headcount,
            "decision": "",  # filled below
        }
        
        decision = decision_template["decision"].format(**fills)
        fills["decision"] = decision
        
        # Build context narrative
        company = self.rng.choice([
            "Meridian Systems", "Apex Cloud", "Novacore Technologies",
            "Bridgepoint Digital", "Stratos Group",
        ])
        
        context_parts = [f"At {company}, a decision is being made about {decision}.\n\nKey stakeholders:\n"]
        for sh in stakeholders:
            motivation = sh.motivation.format(**fills)
            context_parts.append(
                f"- {sh.name} ({sh.role}, {sh.department}): {motivation}. "
                f"Stance: {sh.stance}. Influence level: {sh.influence}/5."
            )
        
        context = "\n".join(context_parts)
        
        # Generate questions from the pattern
        results = []
        for q_template in pattern["questions"]:
            q_fills = {**fills, **name_map}
            
            try:
                question_text = q_template["q"].format(**q_fills)
            except KeyError:
                continue
            
            answer, wrong, explanation = self._compute_answer(
                q_template["answer_fn"], stakeholders, stakeholder_map,
                name_map, fills
            )
            
            if answer:
                results.append(CoalitionScenario(
                    scenario_id=f"coalition_{self.scenario_counter:03d}_{len(results)}",
                    context=context,
                    stakeholders=stakeholders,
                    decision=decision,
                    question_text=f"{context}\n\n{question_text}",
                    correct_answer=answer,
                    wrong_answers=wrong,
                    difficulty_level=q_template["difficulty"],
                    explanation=explanation,
                ))
        
        return results
    
    def _compute_answer(self, answer_fn: str, stakeholders: list[Stakeholder],
                         stakeholder_map: dict, name_map: dict, fills: dict):
        """Compute formally derivable answers for coalition questions."""
        
        if answer_fn == "blocking_coalition":
            opposers = [s for s in stakeholders if s.stance == "oppose"]
            conditionals = [s for s in stakeholders if s.stance == "conditional"]
            # Blocking coalition = opposers + conditionals who lean against
            blockers = opposers + [c for c in conditionals 
                                    if "competing" in c.hidden_agenda or "budget" in c.motivation.lower()]
            if not blockers:
                blockers = opposers if opposers else [stakeholders[-1]]
            names = " and ".join(s.name for s in blockers[:3])
            total_influence = sum(s.influence for s in blockers[:3])
            pro_influence = sum(s.influence for s in stakeholders if s.stance == "support")
            answer = f"{names} (combined influence: {total_influence}/15)"
            wrong = [
                f"{stakeholders[0].name} alone (they support the proposal)",
                f"No blocking coalition is possible — the proposal has majority support",
                f"{' and '.join(s.name for s in stakeholders if s.stance == 'support')} (these are supporters, not blockers)",
            ]
            explanation = (
                f"The likely blocking coalition is {names}. Opposers bring {sum(s.influence for s in opposers)} "
                f"influence points; with conditional allies who lean against, total blocking influence is {total_influence}. "
                f"Pro-coalition influence is {pro_influence}. "
                f"{'This creates a genuine contest.' if total_influence >= pro_influence - 2 else 'The pro-coalition has an advantage but is not guaranteed.'}"
            )
            return answer, wrong, explanation
        
        elif answer_fn == "pivotal_voter":
            conditionals = [s for s in stakeholders if s.stance in ["conditional", "neutral"]]
            if conditionals:
                pivotal = max(conditionals, key=lambda s: s.influence)
            else:
                pivotal = max(stakeholders, key=lambda s: s.influence)
            answer = f"{pivotal.name} ({pivotal.role})"
            wrong = [
                f"{s.name} ({s.role})" for s in stakeholders 
                if s != pivotal and s.stance in ["support", "oppose"]
            ][:3]
            explanation = (
                f"{pivotal.name} is pivotal because they have {pivotal.influence}/5 influence "
                f"and a {pivotal.stance} stance. Their decision will tip the balance."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "hidden_agenda_skeptic":
            skeptic = stakeholder_map.get("skeptic")
            if not skeptic:
                return None, [], ""
            answer = skeptic.hidden_agenda.format(**fills)
            wrong = [
                "They genuinely believe the migration will cause unacceptable downtime",
                "They have a personal conflict with the proposal champion",
                "They're planning to leave the company and don't want to start a long project",
            ]
            explanation = (
                f"While {skeptic.name}'s stated concern is operational risk, their underlying motivation "
                f"is: {answer}. This is a common organizational pattern where stated objections "
                f"differ from actual motivations."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "strategic_adaptation":
            answer = (
                "Offer to incorporate the competing prototype as a component, "
                "giving the swing voter technical ownership within the larger initiative"
            )
            wrong = [
                "Ignore the competing prototype and push ahead with the original plan",
                "Escalate to the executive sponsor to force compliance",
                "Publicly criticize the competing solution to undermine the swing voter",
            ]
            explanation = (
                "The optimal coalition strategy is co-optation: integrate the swing voter's work "
                "into the proposal, converting a potential opponent into a stakeholder. "
                "This is a well-documented organizational politics tactic (Kotter, 1996)."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "coalition_fracture":
            exec_sponsor = stakeholder_map.get("exec_sponsor")
            if not exec_sponsor:
                return None, [], ""
            answer = exec_sponsor.hidden_agenda.format(**fills)
            wrong = [
                "A public disagreement between the champion and the executive sponsor",
                "The skeptic producing a compelling alternative proposal",
                "Customer complaints about the current system",
            ]
            explanation = (
                f"The executive sponsor's support is conditional: {answer}. "
                f"If this condition is triggered, the strongest supporter (influence {exec_sponsor.influence}/5) "
                f"withdraws, making the blocking coalition's path much easier."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "negotiation_concession":
            gatekeeper = stakeholder_map.get("gatekeeper")
            if not gatekeeper:
                return None, [], ""
            answer = f"Include expanding {gatekeeper.name}'s team's oversight role in the proposal"
            wrong = [
                "Offer a larger budget allocation",
                "Promise faster delivery timelines",
                "Remove the gatekeeper from the decision process",
            ]
            explanation = (
                f"{gatekeeper.name}'s hidden agenda is: {gatekeeper.hidden_agenda.format(**fills)}. "
                f"The optimal concession directly addresses this hidden motivation."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "hidden_alliance":
            answer = (
                "The outcome is likely to favor the competitor's proposal, because the "
                "apparently neutral party provides hidden support that tips the balance"
            )
            wrong = [
                "It doesn't matter because the affected user has low influence",
                "The proposer will win because they have stronger public support",
                "Both proposals will be merged into a compromise",
            ]
            explanation = (
                "Hidden alliances shift the effective coalition math. Even though the affected user "
                "has low influence, their private commitment changes the 'neutral' count, "
                "making the competitor's coalition stronger than it appears publicly."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "information_bomb":
            proposer = stakeholder_map.get("proposer")
            if not proposer:
                return None, [], ""
            answer = (
                f"Revealing that {proposer.name} knows the current system's tech debt "
                f"is worse than publicly acknowledged — this would strengthen the urgency argument"
            )
            wrong = [
                "Revealing the budget holder's cost-cutting pressure — this is expected",
                "Revealing the gatekeeper's preference — this is already apparent from their conditions",
                "None — all relevant information is already public",
            ]
            explanation = (
                "Hidden information about the true severity of the problem being solved has the highest "
                "coalition-shifting potential. It changes the framing from 'improvement' to 'necessity,' "
                "converting fence-sitters and weakening the 'status quo is fine' opposition argument."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "silent_resistance_type":
            skeptic = stakeholder_map.get("skeptic")
            if not skeptic:
                return None, [], ""
            answer = (
                f"Passive resistance through non-compliance. {skeptic.name} is avoiding open conflict "
                f"while ensuring the initiative fails through delayed resource allocation — a common "
                f"organizational tactic when direct opposition is politically costly"
            )
            wrong = [
                "Simple scheduling conflicts — the missed deadlines are coincidental",
                "Active sabotage — they are working to undermine the project intentionally",
                "Disengagement — they simply don't care about the outcome",
            ]
            explanation = (
                "Silent resistance (also called passive resistance or organizational foot-dragging) "
                "is when stakeholders comply verbally but obstruct through inaction. Missing resource "
                "allocation deadlines while maintaining a neutral public stance is a textbook pattern "
                "(Kotter & Schlesinger, 1979)."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "workaround_impact":
            answer = (
                "The workaround undermines the initiative's value proposition by reducing the number "
                "of teams that would benefit. This strengthens the opposition's argument that the "
                "initiative isn't worth the cost, converting the affected team from neutral bystander "
                "to de facto opponent"
            )
            wrong = [
                "It has no effect because the affected team has low influence",
                "It helps the initiative by showing the team is self-sufficient",
                "It only affects the timeline, not the coalition dynamics",
            ]
            explanation = (
                "Workarounds reduce dependency on the proposed system, weakening its business case. "
                "When a key user group finds an alternative, the initiative's ROI calculation changes, "
                "giving ammunition to opponents and making fence-sitters less likely to invest political "
                "capital in supporting it."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "convert_passive_resistance":
            skeptic = stakeholder_map.get("skeptic")
            if not skeptic:
                return None, [], ""
            answer = (
                f"Give {skeptic.name} a meaningful role in shaping the implementation — such as "
                f"ownership of a critical technical decision. People resist what is done to them but "
                f"support what they help create. This converts them from critic to co-owner"
            )
            wrong = [
                "Escalate their non-compliance to the executive sponsor for enforcement",
                "Publicly call out the missed deadlines in a leadership meeting",
                "Work around them by assigning their team's tasks to other groups",
            ]
            explanation = (
                "The most effective strategy against passive resistance is co-optation: giving the "
                "resister ownership of a visible piece of the initiative. This creates investment "
                "in success (Kotter, 1996). Escalation risks entrenching resistance; working around "
                "them creates organizational resentment."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "dissent_under_mandate":
            skeptic = stakeholder_map.get("skeptic")
            exec_sponsor = stakeholder_map.get("exec_sponsor")
            if not skeptic or not exec_sponsor:
                return None, [], ""
            answer = (
                f"{skeptic.name} should frame concerns as implementation risks rather than strategic "
                f"disagreement — 'I support the goal, and I want to flag these risks to our success.' "
                f"Documenting concerns formally (as they're already doing) is prudent. Direct opposition "
                f"to a mandate from someone at {exec_sponsor.name}'s level is career-limiting"
            )
            wrong = [
                "Openly oppose the mandate in a leadership meeting to force the debate",
                "Do nothing and let the initiative fail on its own — this is career-safe",
                "Resign in protest to maintain professional integrity",
            ]
            explanation = (
                "When an executive mandates a direction, influence shifts from 'whether' to 'how.' "
                "The effective strategy is to accept the strategic frame while shaping implementation "
                "to mitigate risks. Documenting dissent formally is also standard organizational "
                "self-protection (CYA) behavior."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "champion_doubt_leak":
            champion = stakeholder_map.get("champion")
            skeptic = stakeholder_map.get("skeptic")
            if not champion or not skeptic:
                return None, [], ""
            answer = (
                f"This creates a covert counter-coalition. If {champion.name} and {skeptic.name} "
                f"share doubts privately, they may coordinate to reshape the initiative from within — "
                f"or {skeptic.name} may use {champion.name}'s doubts as leverage to challenge the "
                f"executive's mandate. Either way, the champion's public support becomes hollow"
            )
            wrong = [
                "Nothing changes because private conversations don't affect organizational outcomes",
                "The champion will convince the skeptic to support the initiative fully",
                "The skeptic will report the champion's disloyalty to the executive",
            ]
            explanation = (
                "Private doubt-sharing between the nominal champion and a skeptic fundamentally "
                "weakens the pro-initiative coalition. The champion becomes a hollow supporter whose "
                "implementation decisions may subtly undermine success, while the skeptic gains "
                "coalition intelligence about internal fractures."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "attrition_as_leverage":
            answer = (
                "Attrition becomes a coalition argument when it can be quantified as organizational "
                "cost: replacement costs, knowledge loss, delivery delays, and impact on other "
                "initiatives. At 3+ departures from one team, it signals a systemic problem that "
                "senior leadership must address, giving opponents concrete evidence beyond subjective "
                "disagreement"
            )
            wrong = [
                "Attrition is always just an HR issue and never relevant to strategic decisions",
                "It becomes relevant immediately when the first person leaves",
                "Only if the departing employees publicly cite the initiative as their reason for leaving",
            ]
            explanation = (
                "Attrition becomes coalition leverage when it crosses from individual decisions to a "
                "pattern that threatens organizational capability. Quantifiable attrition costs (typically "
                "1.5-2x salary per departure) and delivery risk create a business case that can shift "
                "executive support even for mandated initiatives."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "pre_consolidation_strategy":
            answer = (
                "Both teams should focus on demonstrating unique value that would be lost in "
                "consolidation under the other team's leadership. The optimal strategy is to show "
                "complementary strengths rather than competing on the same dimensions — the team that "
                "positions itself as essential to the other's success is more likely to lead"
            )
            wrong = [
                "Both teams should lobby the budget holder directly to make their case",
                "They should merge voluntarily before being forced to — whoever proposes unity leads",
                "Neither should change strategy — the decision has already been made regardless",
            ]
            explanation = (
                "Pre-consolidation positioning is about demonstrating irreplaceability. The team "
                "that shows unique capabilities that the other cannot replicate has the strongest "
                "case for leadership. Direct lobbying is less effective than demonstrated value "
                "because budget holders typically base consolidation decisions on capability assessment."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "gatekeeper_compromise":
            gatekeeper = stakeholder_map.get("gatekeeper")
            if not gatekeeper:
                return None, [], ""
            answer = (
                f"{gatekeeper.name} will likely propose a unified platform approach that increases "
                f"their team's centrality — positioning their platform as the shared layer that both "
                f"teams build on. This serves their hidden agenda while appearing neutral and technically "
                f"sound"
            )
            wrong = [
                "A simple 50/50 split of responsibilities between the two teams",
                "Killing both proposals and maintaining the status quo",
                "Recommending an external vendor to replace both teams' solutions",
            ]
            explanation = (
                f"{gatekeeper.name}'s hidden agenda is to increase their platform's centrality. "
                f"Gatekeepers in organizational politics typically propose 'neutral' solutions that "
                f"happen to expand their own influence and oversight — a well-documented pattern in "
                f"organizational behavior (Mintzberg, 1983)."
            )
            return answer, wrong, explanation
        
        elif answer_fn == "loyalty_bias":
            swing = stakeholder_map.get("swing_technical")
            competitor = stakeholder_map.get("competitor")
            if not swing or not competitor:
                return None, [], ""
            answer = (
                f"Personal loyalty creates confirmation bias in technical evaluation. {swing.name} "
                f"will likely find reasons to favor {competitor.name}'s approach while genuinely "
                f"believing their assessment is objective. This is not deception — it's motivated "
                f"reasoning, and it tilts the outcome toward the competitor's proposal"
            )
            wrong = [
                "It won't affect anything because technical evaluations are purely objective",
                "They will deliberately falsify their assessment to help their friend",
                "Other stakeholders will detect the bias and discount their opinion entirely",
            ]
            explanation = (
                "Personal loyalty introduces motivated reasoning (Kunda, 1990) — the evaluator "
                "sincerely believes they are being objective while unconsciously favoring the "
                "aligned party. This is more insidious than deliberate bias because it's invisible "
                "to the biased party themselves and harder for others to challenge."
            )
            return answer, wrong, explanation
        
        return None, [], ""
