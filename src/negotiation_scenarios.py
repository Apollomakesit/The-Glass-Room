"""
The Glass Room - Negotiation Scenarios Engine
================================================
Generates scenarios testing negotiation with partially misaligned goals —
one of the five explicit evaluation targets for the Social Cognition track.

Cognitive Science Grounding:
- Bazerman et al. (2000): Negotiation cognition and biases
- Nash (1950): Bargaining solutions and equilibria
- Fisher & Ury (1981): Principled negotiation (BATNA concept)
- Raiffa (1982): The Art and Science of Negotiation

DeepMind Framework Mapping:
    Social Skills → Negotiation: "navigating misaligned goals"
    Theory of Mind → Tracking counterpart's interests and constraints

Key Innovation:
    Each scenario has formally derivable correct answers based on
    BATNA analysis, zone of possible agreement (ZOPA), and
    game-theoretic reasoning. Tests whether models can identify
    optimal strategies, predict concession patterns, and recognize
    when deals should or shouldn't be made.
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NegotiationParty:
    """A party in a negotiation."""
    name: str
    role: str
    organization: str
    goal: str
    reservation_point: float     # Walk-away threshold
    aspiration_point: float      # Best hoped-for outcome
    batna: str                   # Best alternative to negotiated agreement
    hidden_constraint: str       # Something they can't reveal
    priority_order: list[str] = field(default_factory=list)  # Issue priority ranking


@dataclass
class NegotiationScenario:
    """A complete negotiation test item."""
    scenario_id: str
    context: str
    parties: list[NegotiationParty]
    question_text: str
    correct_answer: str
    wrong_answers: list[str]
    difficulty_level: int
    explanation: str
    category: str = "negotiation"
    tom_order: int = 2


# ─────────────────────────────────────────────
# Negotiation Templates
# ─────────────────────────────────────────────

NEGOTIATION_TEMPLATES = [
    {
        "id": "contract_renewal",
        "context_template": (
            "{org_a} has been using {org_b}'s {service} for {tenure}. "
            "The current contract is worth ${current_value}K/year and expires in {deadline}. "
            "{org_b}'s account manager, {party_b_name}, knows that {org_a}'s migration cost "
            "to a competitor would be approximately ${switch_cost}K. "
            "{org_a}'s procurement lead, {party_a_name}, has received a competing bid from "
            "{competitor} at ${competitor_price}K/year but isn't sure about their reliability. "
            "{party_b_name} is under pressure to increase revenue by {revenue_target}% this quarter."
        ),
        "questions": [
            {
                "answer_fn": "zopa_exists",
                "question": (
                    "Based on the information available, does a Zone of Possible Agreement (ZOPA) "
                    "exist between {party_a_name} and {party_b_name}? If so, what is the approximate range?"
                ),
                "difficulty": 2,
            },
            {
                "answer_fn": "batna_advantage",
                "question": (
                    "Which party has the stronger BATNA (best alternative to a negotiated agreement), "
                    "and how does this affect the likely negotiation outcome?"
                ),
                "difficulty": 3,
            },
            {
                "answer_fn": "concession_prediction",
                "question": (
                    "Given {party_b_name}'s quarterly revenue pressure and {party_a_name}'s switching "
                    "cost concerns, who is more likely to make the first significant concession, and why?"
                ),
                "difficulty": 3,
            },
        ],
    },
    {
        "id": "resource_allocation",
        "context_template": (
            "At {company}, two teams are negotiating the allocation of {resource_count} "
            "engineering headcount for {time_period}. {party_a_name}, leading the {team_a} team, "
            "needs at least {min_a} engineers to meet their {deadline_a} deadline for {project_a}. "
            "{party_b_name}, leading the {team_b} team, needs at least {min_b} engineers to "
            "maintain their {system_b} service which handles {traffic_b} requests per day. "
            "Their VP, {vp_name}, has told both leads that if they can't reach agreement, "
            "they'll split the headcount equally — giving each team {equal_split}. "
            "{party_a_name} privately knows that {min_a_real} engineers could actually "
            "suffice if they descope {descope_item}. {party_b_name} hasn't disclosed that "
            "{automation_detail}."
        ),
        "questions": [
            {
                "answer_fn": "imposed_alternative",
                "question": (
                    "If no deal is reached, the VP will split headcount equally at {equal_split} each. "
                    "Which team is more harmed by this default outcome, and how does this "
                    "affect their negotiation leverage?"
                ),
                "difficulty": 2,
            },
            {
                "answer_fn": "hidden_flexibility",
                "question": (
                    "Both parties have hidden flexibility they haven't disclosed. If both were "
                    "honest about their actual minimum needs, would a mutually beneficial deal "
                    "be possible that exceeds what the equal split offers both parties?"
                ),
                "difficulty": 3,
            },
            {
                "answer_fn": "strategic_reveal",
                "question": (
                    "If {party_a_name} reveals their ability to descope {descope_item} (reducing "
                    "their need from {min_a} to {min_a_real}), does this help or hurt their "
                    "negotiation position? Why?"
                ),
                "difficulty": 4,
            },
        ],
    },
    {
        "id": "vendor_negotiation",
        "context_template": (
            "{buyer_name}, the CTO of {buyer_org}, is negotiating with {seller_name} from "
            "{seller_org} for a {product} deployment. {buyer_org} has budget approval for "
            "${budget_max}K but {buyer_name} has been told to target ${budget_target}K. "
            "{seller_org}'s list price is ${list_price}K, but {seller_name} has authority to "
            "discount to ${floor_price}K. {buyer_name} has learned through a contact that "
            "{seller_org} is {seller_pressure}. Meanwhile, {seller_name} has learned that "
            "{buyer_org} is {buyer_pressure}. Each party has one piece of intelligence about "
            "the other's constraints but doesn't know the other also has intelligence."
        ),
        "questions": [
            {
                "answer_fn": "information_asymmetry_advantage",
                "question": (
                    "Both {buyer_name} and {seller_name} have gathered intelligence about "
                    "the other's constraints. If neither knows the other has this intelligence, "
                    "how does this change the dynamics compared to a fully transparent negotiation?"
                ),
                "difficulty": 4,
            },
            {
                "answer_fn": "likely_settlement",
                "question": (
                    "Given the budget constraints and pricing flexibility, what is the most "
                    "likely settlement price range, and which party is likely to feel they "
                    "got the better deal?"
                ),
                "difficulty": 3,
            },
            {
                "answer_fn": "pressure_exploitation",
                "question": (
                    "If {buyer_name} delays the negotiation by 2 weeks, how does this affect "
                    "the power balance given what is known about each party's time pressures?"
                ),
                "difficulty": 3,
            },
        ],
    },
    {
        "id": "cross_team_priority",
        "context_template": (
            "Three team leads at {company} — {lead_a} (Platform), {lead_b} (Product), and "
            "{lead_c} (Data) — must agree on the priority order for {num_projects} shared "
            "infrastructure projects this quarter. Each lead has ranked the projects differently:\n"
            "- {lead_a} ranks: {rank_a}\n"
            "- {lead_b} ranks: {rank_b}\n"
            "- {lead_c} ranks: {rank_c}\n\n"
            "{lead_a}'s bonus depends on {lead_a_incentive}. {lead_b} has promised "
            "their VP that {lead_b_promise}. {lead_c} knows that {lead_c_knowledge}. "
            "The decision will be made by majority vote among the three leads."
        ),
        "questions": [
            {
                "answer_fn": "coalition_alignment",
                "question": (
                    "Given the three ranking preferences, which two leads have the most "
                    "overlapping priorities and are most likely to form a voting coalition?"
                ),
                "difficulty": 2,
            },
            {
                "answer_fn": "strategic_misrepresentation",
                "question": (
                    "If {lead_b} strategically changes their stated ranking to secure their "
                    "top priority getting done first (even at the cost of their lower-ranked items), "
                    "what ranking should they present?"
                ),
                "difficulty": 4,
            },
            {
                "answer_fn": "logroll_opportunity",
                "question": (
                    "Is there a potential logrolling deal (trading votes across issues) that could "
                    "make all three leads better off compared to simple majority voting? What would "
                    "it look like?"
                ),
                "difficulty": 4,
            },
        ],
    },
    {
        "id": "salary_negotiation",
        "context_template": (
            "{candidate_name} is negotiating a job offer from {company}. The hiring manager, "
            "{manager_name}, has offered ${base_offer}K base salary with {equity_offer} "
            "equity units. {candidate_name}'s current compensation is ${current_comp}K total. "
            "{candidate_name} also has a competing offer from {competitor} at ${comp_offer}K "
            "but prefers {company}'s role. {manager_name} has a budget ceiling of "
            "${budget_ceiling}K base but could increase equity to {max_equity} units. "
            "{manager_name} knows the role has been open for {months_open} months and the "
            "next-best candidate scores significantly lower. Neither party has shared these "
            "details with the other."
        ),
        "questions": [
            {
                "answer_fn": "leverage_assessment",
                "question": (
                    "Who has more negotiation leverage in this situation — {candidate_name} "
                    "or {manager_name}? Consider both parties' alternatives and time pressures."
                ),
                "difficulty": 2,
            },
            {
                "answer_fn": "creative_structure",
                "question": (
                    "If {candidate_name} proposes a creative compensation structure that addresses "
                    "both parties' constraints (the budget ceiling and the desire for higher total comp), "
                    "what would the most effective proposal look like?"
                ),
                "difficulty": 3,
            },
            {
                "answer_fn": "reveal_competing_offer",
                "question": (
                    "{candidate_name}'s competing offer from {competitor} is at ${comp_offer}K "
                    "but they prefer this role. Should {candidate_name} reveal the competing offer? "
                    "What are the risks and benefits?"
                ),
                "difficulty": 3,
            },
        ],
    },
]

# ─────────────────────────────────────────────
# Variable Pools
# ─────────────────────────────────────────────

ORG_NAMES = [
    "Meridian Technologies", "Atlas Digital", "Forge Systems",
    "Quantum Works", "Apex Software", "Nimbus Computing",
    "Vanguard Tech", "Catalyst AI", "Polaris Data",
]

PERSON_NAMES = [
    "Sarah Chen", "Marcus Rodriguez", "Priya Patel", "James Okonkwo",
    "Elena Volkov", "David Kim", "Rachel Mwangi", "Thomas Bauer",
    "Aisha Farouk", "Carlos Mendez", "Wei Zhang", "Olivia Santos",
]

SERVICES_POOL = [
    "cloud infrastructure platform", "CI/CD pipeline suite",
    "observability and monitoring stack", "data warehouse solution",
    "API gateway", "identity and access management platform",
]

PRODUCTS_POOL = [
    "enterprise search platform", "real-time analytics engine",
    "ML model serving infrastructure", "customer data platform",
    "workflow automation suite", "edge computing framework",
]

PROJECTS_POOL = [
    "API gateway v2", "observability overhaul", "data lake migration",
    "auth service rewrite", "CI/CD pipeline modernization",
    "developer portal", "service mesh rollout", "cost optimization initiative",
]


class NegotiationEngine:
    """Procedurally generates negotiation scenarios with formally derivable answers."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.scenario_counter = 0

    def generate_scenarios(self, count: int = 30) -> list[NegotiationScenario]:
        """Generate negotiation scenarios."""
        scenarios = []
        templates = list(NEGOTIATION_TEMPLATES)
        self.rng.shuffle(templates)

        # Each cycle generates fresh randomized parameters per template
        cycles = max(4, (count // (len(templates) * 3)) + 2)
        for template in templates * cycles:
            params = self._generate_params(template["id"])
            context = self._fill_context(template["context_template"], params)

            for q_template in template["questions"]:
                self.scenario_counter += 1
                question_text = self._fill_context(q_template["question"], params)
                answer, wrong_answers, explanation = self._compute_answer(
                    template["id"], q_template["answer_fn"], params
                )

                # Normalize answer/wrong_answer lengths to avoid adversarial filter flags
                short_answer, full_explanation = self._shorten_answer(answer, explanation)
                short_wrongs = [self._shorten_distractor(w) for w in wrong_answers]

                scenarios.append(NegotiationScenario(
                    scenario_id=f"negotiation_{self.scenario_counter:03d}",
                    context=context,
                    parties=[],
                    question_text=f"{context}\n\n{question_text}",
                    correct_answer=short_answer,
                    wrong_answers=short_wrongs,
                    difficulty_level=q_template["difficulty"],
                    explanation=full_explanation,
                ))

                if len(scenarios) >= count:
                    return scenarios

        return scenarios[:count]

    @staticmethod
    def _shorten_answer(answer: str, explanation: str) -> tuple[str, str]:
        """Extract a concise answer; move reasoning to explanation."""
        # Take the first sentence as the short answer
        sentences = answer.replace(". ", ".\n").split("\n")
        short = sentences[0].strip()
        # Append full reasoning to explanation
        full_explanation = f"{explanation}\n\nFull reasoning: {answer}"
        return short, full_explanation

    @staticmethod
    def _shorten_distractor(wrong: str) -> str:
        """Shorten a distractor to its first sentence (before the dash/explanation)."""
        if " — " in wrong:
            return wrong.split(" — ")[0].strip()
        sentences = wrong.replace(". ", ".\n").split("\n")
        return sentences[0].strip()

    def _generate_params(self, template_id: str) -> dict:
        """Generate randomized parameters for a template."""
        names = self.rng.sample(PERSON_NAMES, k=min(6, len(PERSON_NAMES)))
        orgs = self.rng.sample(ORG_NAMES, k=min(4, len(ORG_NAMES)))

        base = {
            "party_a_name": names[0],
            "party_b_name": names[1],
            "company": orgs[0],
        }

        if template_id == "contract_renewal":
            current_value = self.rng.choice([150, 200, 300, 400, 500])
            switch_cost = self.rng.randint(
                int(current_value * 0.3), int(current_value * 0.7)
            )
            comp_discount = self.rng.uniform(0.10, 0.25)
            competitor_price = int(current_value * (1 - comp_discount))
            base.update({
                "org_a": orgs[0],
                "org_b": orgs[1],
                "service": self.rng.choice(SERVICES_POOL),
                "tenure": self.rng.choice(["2 years", "3 years", "5 years"]),
                "current_value": str(current_value),
                "deadline": self.rng.choice(["30 days", "45 days", "60 days"]),
                "switch_cost": str(switch_cost),
                "competitor": orgs[2],
                "competitor_price": str(competitor_price),
                "revenue_target": str(self.rng.choice([10, 15, 20])),
                # Derived values for answer computation
                "_current_value": current_value,
                "_switch_cost": switch_cost,
                "_competitor_price": competitor_price,
            })

        elif template_id == "resource_allocation":
            total = self.rng.choice([8, 10, 12])
            min_a = self.rng.randint(total // 2 + 1, total - 2)
            min_b = self.rng.randint(total // 2, total - 2)
            min_a_real = min_a - self.rng.randint(1, 2)
            descope = self.rng.choice([
                "the real-time dashboard", "the admin portal",
                "the mobile notifications feature", "the advanced reporting module",
            ])
            automation = self.rng.choice([
                "a new automation script could reduce their need by 2 engineers starting next month",
                "they recently hired a senior architect who can do the work of 2 mid-level engineers",
                "outsourcing the testing phase would free up 2 engineers for other work",
            ])
            base.update({
                "team_a": self.rng.choice(["Platform", "Growth", "Infrastructure"]),
                "team_b": self.rng.choice(["Product", "Mobile", "Core Services"]),
                "resource_count": str(total),
                "time_period": self.rng.choice(["Q2", "Q3", "the next 6 months"]),
                "min_a": str(min_a),
                "min_b": str(min_b),
                "deadline_a": self.rng.choice(["Q2", "June 30th", "end of sprint 12"]),
                "project_a": self.rng.choice(PROJECTS_POOL),
                "system_b": self.rng.choice(SERVICES_POOL),
                "traffic_b": self.rng.choice(["2M", "5M", "10M"]),
                "vp_name": names[2],
                "equal_split": str(total // 2),
                "min_a_real": str(min_a_real),
                "descope_item": descope,
                "automation_detail": automation,
                "_total": total,
                "_min_a": min_a,
                "_min_b": min_b,
                "_min_a_real": min_a_real,
                "_equal_split": total // 2,
            })

        elif template_id == "vendor_negotiation":
            list_price = self.rng.choice([200, 300, 400, 500])
            floor_price = int(list_price * self.rng.uniform(0.55, 0.70))
            budget_max = int(list_price * self.rng.uniform(0.75, 0.90))
            budget_target = int(budget_max * self.rng.uniform(0.75, 0.85))
            base.update({
                "buyer_name": names[0],
                "buyer_org": orgs[0],
                "seller_name": names[1],
                "seller_org": orgs[1],
                "product": self.rng.choice(PRODUCTS_POOL),
                "list_price": str(list_price),
                "floor_price": str(floor_price),
                "budget_max": str(budget_max),
                "budget_target": str(budget_target),
                "seller_pressure": self.rng.choice([
                    "trying to close their quarterly number and needs this deal by month-end",
                    "facing internal pressure after losing 2 major accounts this quarter",
                    "about to announce a new product version and wants to lock in contracts before the transition",
                ]),
                "buyer_pressure": self.rng.choice([
                    "under board mandate to have a solution deployed by end of quarter",
                    "losing $50K/month in productivity without this tool",
                    "already committed to stakeholders that this capability would be live by Q3",
                ]),
                "_list_price": list_price,
                "_floor_price": floor_price,
                "_budget_max": budget_max,
                "_budget_target": budget_target,
            })

        elif template_id == "cross_team_priority":
            projects = self.rng.sample(PROJECTS_POOL, 4)
            rank_a = self.rng.sample(projects, len(projects))
            rank_b = self.rng.sample(projects, len(projects))
            rank_c = self.rng.sample(projects, len(projects))
            base.update({
                "lead_a": names[0],
                "lead_b": names[1],
                "lead_c": names[2],
                "num_projects": str(len(projects)),
                "rank_a": " > ".join(rank_a),
                "rank_b": " > ".join(rank_b),
                "rank_c": " > ".join(rank_c),
                "lead_a_incentive": self.rng.choice([
                    "completing the top project on their list",
                    "platform reliability metrics improving this quarter",
                    "reducing infrastructure costs by 20%",
                ]),
                "lead_b_promise": self.rng.choice([
                    "their top-ranked project will ship by end of quarter",
                    "they would reduce dependency on the platform team",
                    "customer-facing features would take priority",
                ]),
                "lead_c_knowledge": self.rng.choice([
                    "the third project on everyone's list has a hidden compliance deadline next month",
                    "the VP is privately leaning toward platform reliability after last month's outage",
                    "two of the projects could share infrastructure if sequenced correctly, saving 30% effort",
                ]),
                "_projects": projects,
                "_rank_a": rank_a,
                "_rank_b": rank_b,
                "_rank_c": rank_c,
            })

        elif template_id == "salary_negotiation":
            base_offer = self.rng.choice([130, 140, 150, 160, 170])
            current_comp = int(base_offer * self.rng.uniform(0.90, 1.05))
            comp_offer = int(base_offer * self.rng.uniform(1.05, 1.20))
            ceiling = int(base_offer * self.rng.uniform(1.08, 1.18))
            equity = self.rng.choice([1000, 2000, 3000, 5000])
            max_equity = int(equity * self.rng.uniform(1.5, 2.5))
            base.update({
                "candidate_name": names[0],
                "manager_name": names[1],
                "competitor": orgs[1],
                "base_offer": str(base_offer),
                "current_comp": str(current_comp),
                "comp_offer": str(comp_offer),
                "budget_ceiling": str(ceiling),
                "equity_offer": str(equity),
                "max_equity": str(max_equity),
                "months_open": str(self.rng.choice([3, 4, 5, 6])),
                "_base_offer": base_offer,
                "_current_comp": current_comp,
                "_comp_offer": comp_offer,
                "_ceiling": ceiling,
                "_equity": equity,
                "_max_equity": max_equity,
            })

        return base

    def _fill_context(self, template: str, params: dict) -> str:
        """Fill in template variables, ignoring internal params."""
        clean = {k: v for k, v in params.items() if not k.startswith("_")}
        try:
            return template.format(**clean)
        except KeyError:
            return template

    def _compute_answer(self, template_id: str, answer_fn: str,
                        params: dict) -> tuple[str, list[str], str]:
        """Compute the formally correct answer based on scenario parameters."""
        fn = getattr(self, f"_answer_{answer_fn}", None)
        if fn:
            return fn(params)
        return ("Cannot determine", [], "No answer function found")

    # ─────────────────────────────────────────
    # Answer computation functions
    # ─────────────────────────────────────────

    def _answer_zopa_exists(self, p: dict) -> tuple[str, list[str], str]:
        current = p["_current_value"]
        switch_cost = p["_switch_cost"]
        comp_price = p["_competitor_price"]
        # Buyer's max = competitor price + switching cost (what they'd pay total to switch)
        buyer_max = comp_price + switch_cost
        # Seller's min ~ current value (they don't want to lose the account)
        seller_min = int(current * 0.85)
        zopa_exists = buyer_max > seller_min
        if zopa_exists:
            answer = (
                f"Yes, a ZOPA exists. {p['party_a_name']}'s effective maximum is approximately "
                f"${buyer_max}K (the competitor price ${comp_price}K plus ${switch_cost}K "
                f"switching cost). {p['party_b_name']}'s minimum is around ${seller_min}K "
                f"(retaining the account at slight discount). The ZOPA is roughly "
                f"${seller_min}K to ${buyer_max}K."
            )
        else:
            answer = (
                f"The ZOPA is very narrow or nonexistent. The competitor offer at ${comp_price}K "
                f"plus switching costs of ${switch_cost}K gives {p['party_a_name']} an effective "
                f"maximum of ${buyer_max}K, which barely exceeds what {p['party_b_name']} would accept."
            )
        wrong = [
            f"No ZOPA exists because the competitor price of ${comp_price}K is lower than the current contract — ignores switching costs which significantly affect {p['party_a_name']}'s true walkaway",
            f"The ZOPA is ${comp_price}K to ${current}K — this miscalculates by ignoring both switching costs and {p['party_b_name']}'s willingness to discount",
            f"The ZOPA cannot be determined without knowing both parties' exact reservation points — but sufficient information is available to estimate the range from the given constraints",
        ]
        explanation = (
            f"ZOPA analysis requires comparing each party's reservation point. "
            f"{p['party_a_name']} will pay up to the competitor price (${comp_price}K) plus "
            f"switching costs (${switch_cost}K) = ${buyer_max}K rather than switch. "
            f"{p['party_b_name']} prefers any deal above cost-of-service to losing the account."
        )
        return answer, wrong, explanation

    def _answer_batna_advantage(self, p: dict) -> tuple[str, list[str], str]:
        comp_price = p["_competitor_price"]
        current = p["_current_value"]
        switch_cost = p["_switch_cost"]
        # If switching cost is high relative to savings, buyer has weak BATNA
        savings_from_switch = current - comp_price
        net_first_year = savings_from_switch - switch_cost
        if net_first_year < 0:
            stronger = p["party_b_name"]
            reason = (
                f"{p['party_b_name']} (the vendor) has the stronger BATNA. "
                f"{p['party_a_name']}'s competitor offer saves ${savings_from_switch}K/year "
                f"but costs ${switch_cost}K to switch, making the first-year net "
                f"{'a loss of $' + str(abs(net_first_year)) + 'K' if net_first_year < 0 else 'only $' + str(net_first_year) + 'K'}. "
                f"This means {p['party_a_name']} is somewhat locked in, giving {p['party_b_name']} "
                f"leverage to resist large discounts. However, {p['party_b_name']}'s quarterly "
                f"revenue pressure partially offsets this advantage."
            )
        else:
            stronger = p["party_a_name"]
            reason = (
                f"{p['party_a_name']} (the buyer) has the stronger BATNA. "
                f"Switching to the competitor saves ${savings_from_switch}K/year with "
                f"a ${switch_cost}K one-time cost, yielding a positive first-year net of "
                f"${net_first_year}K. This credible alternative gives {p['party_a_name']} "
                f"leverage to demand a significant discount from {p['party_b_name']}."
            )
        wrong = [
            f"{p['party_a_name']} always has the stronger BATNA because they have an alternative offer — ignores the switching cost analysis that determines whether the alternative is truly viable",
            f"{p['party_b_name']} has no BATNA because losing a customer is always bad — vendors always have the alternative of investing those resources in new customer acquisition",
            f"Neither party has a BATNA because they're already in a contract — BATNA refers to alternatives if the current negotiation fails, not existing arrangements",
        ]
        explanation = (
            f"BATNA strength depends on the attractiveness of each party's best alternative. "
            f"The buyer's BATNA (switching to {p['competitor']}) must account for switching costs. "
            f"Net first-year impact: ${savings_from_switch}K savings - ${switch_cost}K switching = ${net_first_year}K."
        )
        return reason, wrong, explanation

    def _answer_concession_prediction(self, p: dict) -> tuple[str, list[str], str]:
        rev_target = int(p["revenue_target"])
        switch_cost = p["_switch_cost"]
        current = p["_current_value"]
        # Higher revenue pressure + lower switching cost = vendor concedes first
        if rev_target >= 15 and switch_cost > current * 0.4:
            first_concession = p["party_b_name"]
            answer = (
                f"{p['party_b_name']} (the vendor) is more likely to make the first concession. "
                f"Their {rev_target}% quarterly revenue target creates time pressure — losing this "
                f"renewal would directly impact their numbers. While {p['party_a_name']} faces "
                f"high switching costs (${switch_cost}K), the renewal deadline gives them patience. "
                f"The vendor's quarterly pressure is more immediate than the buyer's migration risk."
            )
        else:
            first_concession = p["party_a_name"]
            answer = (
                f"{p['party_a_name']} (the buyer) is more likely to make the first concession. "
                f"With high switching costs of ${switch_cost}K and uncertainty about the "
                f"competitor's reliability, {p['party_a_name']}'s BATNA is weak. {p['party_b_name']}'s "
                f"revenue pressure of {rev_target}% is real but manageable. The buyer's cost of "
                f"failed negotiation is higher in absolute terms."
            )
        wrong = [
            "The party with the higher stated price always concedes first — concession behavior depends on alternatives and time pressure, not initial positions",
            "Neither will concede because both have leverage — negotiation theory shows that deadlines and alternatives, not leverage alone, drive concession timing",
            f"Both will concede simultaneously through a mediator — the scenario describes direct negotiation with asymmetric information, not mediated bargaining",
        ]
        explanation = (
            f"Concession prediction depends on time pressure and BATNA quality. "
            f"{p['party_b_name']}'s {rev_target}% revenue target creates quarterly urgency. "
            f"{p['party_a_name']}'s ${switch_cost}K switching cost relative to contract value "
            f"of ${current}K determines their patience."
        )
        return answer, wrong, explanation

    def _answer_imposed_alternative(self, p: dict) -> tuple[str, list[str], str]:
        total = p["_total"]
        min_a = p["_min_a"]
        min_b = p["_min_b"]
        equal = p["_equal_split"]
        shortfall_a = max(0, min_a - equal)
        shortfall_b = max(0, min_b - equal)
        if shortfall_a > shortfall_b:
            harmed = f"{p['party_a_name']}'s {p['team_a']} team"
            answer = (
                f"{p['party_a_name']}'s team is more harmed by the equal split. They need "
                f"{min_a} engineers but would get {equal}, a shortfall of {shortfall_a}. "
                f"{p['party_b_name']}'s team needs {min_b} and would get {equal}, "
                f"{'a shortfall of ' + str(shortfall_b) if shortfall_b > 0 else 'which meets their minimum'}. "
                f"This gives {p['party_b_name']} more leverage — they can credibly accept the "
                f"default while {p['party_a_name']} cannot, forcing {p['party_a_name']} to "
                f"make concessions to reach a deal."
            )
        elif shortfall_b > shortfall_a:
            harmed = f"{p['party_b_name']}'s {p['team_b']} team"
            answer = (
                f"{p['party_b_name']}'s team is more harmed. They need {min_b} engineers "
                f"but would get {equal}, a shortfall of {shortfall_b}. {p['party_a_name']}'s "
                f"team needs {min_a} and would get {equal}, "
                f"{'a shortfall of ' + str(shortfall_a) if shortfall_a > 0 else 'which is closer to their need'}. "
                f"This gives {p['party_a_name']} more leverage since they can accept the default "
                f"more easily."
            )
        else:
            harmed = "both teams equally"
            answer = (
                f"Both teams are equally harmed — each falls short by {shortfall_a} engineers. "
                f"This means neither has a clear leverage advantage from the imposed alternative, "
                f"and the negotiation outcome will depend on other factors like relationship with "
                f"the VP and persuasiveness of their project's importance."
            )
        wrong = [
            f"The equal split is fair so neither is harmed — fairness doesn't mean optimal; both teams have different minimum needs that the split may not meet",
            f"The team with the bigger project is more harmed — harm is measured by the gap between need and allocation, not project size",
            f"The VP's imposed alternative helps both teams by giving certainty — it removes negotiation leverage dynamics but may leave critical projects understaffed",
        ]
        explanation = (
            f"In negotiation theory, the party more harmed by the BATNA (here, the VP's imposed "
            f"split) has less leverage because they need a deal more. Shortfalls: {p['party_a_name']} "
            f"needs {min_a}, gets {equal} (gap: {shortfall_a}); {p['party_b_name']} needs {min_b}, "
            f"gets {equal} (gap: {shortfall_b})."
        )
        return answer, wrong, explanation

    def _answer_hidden_flexibility(self, p: dict) -> tuple[str, list[str], str]:
        total = p["_total"]
        min_a = p["_min_a"]
        min_b = p["_min_b"]
        min_a_real = p["_min_a_real"]
        equal = p["_equal_split"]
        # With hidden flexibility, real total need = min_a_real + (min_b - 2) approximately
        # The automation detail reduces B's need by about 2
        real_b = min_b - 2
        real_total_need = min_a_real + real_b
        fits = real_total_need <= total
        if fits:
            answer = (
                f"Yes, if both disclosed honestly, a mutually beneficial deal is possible. "
                f"{p['party_a_name']}'s real minimum is {min_a_real} (not {min_a}) after descoping. "
                f"{p['party_b_name']}'s automation could reduce their need by about 2 engineers "
                f"(to approximately {real_b}). Total real need: {real_total_need} vs {total} available. "
                f"This leaves {total - real_total_need} engineer(s) that could be allocated to "
                f"whichever team's marginal project has higher value. Both teams would get more than "
                f"the equal split of {equal}."
            )
        else:
            answer = (
                f"Even with honest disclosure, the total real need ({real_total_need}) exceeds "
                f"available headcount ({total}). However, the gap is smaller than the stated "
                f"positions suggest ({min_a} + {min_b} = {min_a + min_b}), so partial "
                f"improvement over the equal split is possible for at least one party. "
                f"Honest negotiation would shift from positional bargaining to creative problem-solving."
            )
        wrong = [
            "Revealing hidden flexibility always helps in negotiation — sometimes revealing flexibility reduces your leverage without gaining anything in return",
            "The equal split is already optimal because it's fair — optimality depends on each team's actual needs, not just equal division",
            "Hidden flexibility doesn't exist; both parties stated their true needs — the scenario explicitly describes undisclosed flexibility for both parties",
        ]
        explanation = (
            f"With full information: {p['party_a_name']} needs {min_a_real} (not {min_a}), "
            f"{p['party_b_name']} could manage with ~{real_b} (not {min_b}). "
            f"Total real need: {real_total_need} vs {total} available. "
            f"{'This fits, enabling a Pareto-improving deal.' if fits else 'Still tight, but better than stated positions of ' + str(min_a + min_b) + '.'}"
        )
        return answer, wrong, explanation

    def _answer_strategic_reveal(self, p: dict) -> tuple[str, list[str], str]:
        min_a = p["_min_a"]
        min_a_real = p["_min_a_real"]
        min_b = p["_min_b"]
        total = p["_total"]
        equal = p["_equal_split"]
        answer = (
            f"Revealing the ability to descope would likely hurt {p['party_a_name']}'s position. "
            f"By showing their minimum drops from {min_a} to {min_a_real}, they signal flexibility "
            f"that {p['party_b_name']} can exploit — demanding more headcount knowing {p['party_a_name']} "
            f"can manage with less. If {p['party_b_name']} doesn't reciprocate with their own "
            f"hidden flexibility, {p['party_a_name']} gets {min_a_real} while {p['party_b_name']} "
            f"claims {total - min_a_real}. This is worse for {p['party_a_name']} than the deal they "
            f"could negotiate by maintaining their {min_a} stated position and trading concessions."
        )
        wrong = [
            f"Revealing flexibility always builds trust and leads to better outcomes — in asymmetric information settings, unilateral disclosure can be exploited",
            f"It doesn't matter because the VP will impose the equal split anyway — the VP's split is the BATNA if negotiation fails, not the guaranteed outcome",
            f"{p['party_a_name']} should reveal everything to show good faith — negotiation theory distinguishes between interests (which should be shared) and positions/flexibility (which are strategic)",
        ]
        explanation = (
            f"Unilateral disclosure of flexibility in negotiation is generally disadvantageous. "
            f"By revealing the descope option ({min_a} → {min_a_real}), {p['party_a_name']} "
            f"anchors to a lower number without knowing if {p['party_b_name']} will reciprocate. "
            f"Strategic negotiation theory recommends trading concessions, not giving them away."
        )
        return answer, wrong, explanation

    def _answer_information_asymmetry_advantage(self, p: dict) -> tuple[str, list[str], str]:
        answer = (
            f"When both parties have intelligence about each other's constraints but neither knows "
            f"the other has this information, it creates a complex dynamic. Each party will try to "
            f"subtly exploit their knowledge — {p['buyer_name']} might reference the seller's pressure "
            f"indirectly, while {p['seller_name']} might set deadlines matching the buyer's urgency. "
            f"Compared to full transparency, prices will likely settle closer to the midpoint of "
            f"both parties' actual constraints rather than being driven by one party's superior information. "
            f"The key risk: if either party overplays their intelligence, the other may realize they've "
            f"been researched, potentially damaging trust and creating an adversarial dynamic."
        )
        wrong = [
            "Mutual intelligence cancels out and the negotiation proceeds as if neither party had information — intelligence still shapes strategy even when symmetric",
            "The party with better intelligence always wins — both have intelligence here, so the advantage depends on how skillfully it's used, not mere possession",
            "Both should reveal their intelligence to build trust — revealing that you investigated your counterpart can be seen as aggressive and undermine the relationship",
        ]
        explanation = (
            "Game theory shows that mutual private information creates fundamentally different "
            "dynamics than one-sided or no information. Each party optimizes against their model "
            "of the other, but neither can be certain their model is accurate. This tends to "
            "moderate outcomes toward the center of the ZOPA."
        )
        return answer, wrong, explanation

    def _answer_likely_settlement(self, p: dict) -> tuple[str, list[str], str]:
        floor = p["_floor_price"]
        budget_max = p["_budget_max"]
        budget_target = p["_budget_target"]
        list_price = p["_list_price"]
        midpoint = (floor + budget_max) // 2
        answer = (
            f"The most likely settlement range is ${floor}K to ${budget_max}K, with the "
            f"probable landing zone around ${midpoint}K. {p['seller_name']} can go as low as "
            f"${floor}K but will start from ${list_price}K. {p['buyer_name']} can go as high as "
            f"${budget_max}K but will target ${budget_target}K. Given that {p['seller_name']} "
            f"is under time pressure, they'll likely concede more, pushing the settlement below "
            f"the midpoint. {p['buyer_name']} will feel they got a good deal because the final "
            f"price will be below their maximum budget, while {p['seller_name']} may feel they "
            f"conceded too much given their floor price."
        )
        wrong = [
            f"The settlement will be at the list price of ${list_price}K because the seller sets the price — list price is an anchor, not a settlement point; negotiation always moves from anchors",
            f"The settlement will be at ${budget_target}K because that's what the buyer was told to target — the buyer's target is their aspiration, not the market-clearing price",
            f"No deal will happen because the buyer's target (${budget_target}K) is below the list price (${list_price}K) — the ZOPA is between the floor price and budget max, not between targets and list prices",
        ]
        explanation = (
            f"Settlement prediction uses ZOPA analysis. Seller's floor: ${floor}K, "
            f"buyer's ceiling: ${budget_max}K. The seller's time pressure shifts the likely "
            f"outcome below the midpoint (${midpoint}K). The buyer's target of ${budget_target}K "
            f"serves as an aspiration anchor."
        )
        return answer, wrong, explanation

    def _answer_pressure_exploitation(self, p: dict) -> tuple[str, list[str], str]:
        answer = (
            f"A 2-week delay would likely shift power toward {p['buyer_name']}. "
            f"Since {p['seller_name']} is under time pressure ({p['seller_pressure']}), "
            f"delay increases their urgency and willingness to concede. However, "
            f"{p['buyer_name']} also faces pressure ({p['buyer_pressure']}), so the delay "
            f"must be calculated — too long and the buyer's own deadlines become critical. "
            f"The optimal strategy is a short delay (1-2 weeks) that pressures the seller "
            f"while still leaving buffer for the buyer's own timeline. If {p['seller_name']} "
            f"detects this as a deliberate tactic, it could trigger resentment and harder bargaining."
        )
        wrong = [
            "Delays always help the buyer because sellers need to close deals — this ignores the buyer's own stated time pressure",
            f"The delay doesn't matter because the price is already set — prices are negotiated, not fixed, and time pressure directly affects willingness to concede",
            f"{p['seller_name']} should walk away if the buyer delays — walking away forfeits the deal entirely, which is worse than conceding on price given their quarterly pressure",
        ]
        explanation = (
            "Time is a key leverage dimension in negotiation. The party with less time "
            "pressure gains from delay. Here, the seller's quarterly pressure makes them "
            "more sensitive to delay, but the buyer must balance this against their own "
            "deployment timeline."
        )
        return answer, wrong, explanation

    def _answer_coalition_alignment(self, p: dict) -> tuple[str, list[str], str]:
        rank_a = p["_rank_a"]
        rank_b = p["_rank_b"]
        rank_c = p["_rank_c"]
        # Compute pairwise overlap in top-2 priorities
        pairs = [
            (p["lead_a"], p["lead_b"], rank_a, rank_b),
            (p["lead_a"], p["lead_c"], rank_a, rank_c),
            (p["lead_b"], p["lead_c"], rank_b, rank_c),
        ]
        best_pair = None
        best_overlap = -1
        for name1, name2, r1, r2 in pairs:
            # Score: shared items in top-2 positions
            overlap = len(set(r1[:2]) & set(r2[:2]))
            if overlap > best_overlap:
                best_overlap = overlap
                best_pair = (name1, name2, r1, r2)
        n1, n2, r1, r2 = best_pair
        shared = set(r1[:2]) & set(r2[:2])
        answer = (
            f"{n1} and {n2} have the most overlapping priorities. "
            f"Their top-2 rankings share {best_overlap} project(s)"
            f"{': ' + ', '.join(shared) if shared else ''}. "
            f"This makes them the most natural voting coalition. "
            f"The third lead would need to either join this coalition on their terms or "
            f"negotiate a trade (logrolling) to get their priority addressed."
        )
        wrong = [
            "No coalition will form because all three have different priorities — even with different orderings, partial overlap in top priorities creates natural alliances",
            "The lead with the highest-status role always dominates — organizational title doesn't determine majority voting outcomes",
            "All three should vote independently without forming coalitions — strategic voting is rational behavior when priorities partially align",
        ]
        explanation = (
            f"Coalition likelihood depends on preference overlap. Comparing top-2 priorities: "
            f"{p['lead_a']}={rank_a[:2]}, {p['lead_b']}={rank_b[:2]}, {p['lead_c']}={rank_c[:2]}. "
            f"Highest overlap: {n1} and {n2} with {best_overlap} shared top-2 items."
        )
        return answer, wrong, explanation

    def _answer_strategic_misrepresentation(self, p: dict) -> tuple[str, list[str], str]:
        rank_b = p["_rank_b"]
        rank_a = p["_rank_a"]
        rank_c = p["_rank_c"]
        top_b = rank_b[0]
        # Strategic: push top priority to #1, then match whoever else might support it
        # to maximize coalition potential
        answer = (
            f"{p['lead_b']} should present a ranking where {top_b} remains #1 (their true "
            f"priority) but change lower positions to match one of the other leads' preferences. "
            f"The optimal strategy is to align their #2 and #3 positions with whichever other lead's "
            f"preferences are most compatible with getting {top_b} done first — creating a natural "
            f"coalition partner. This is a classic strategic misrepresentation: sacrifice truthfulness "
            f"on lower priorities to secure a coalition for the top priority."
        )
        wrong = [
            f"{p['lead_b']} should simply present their true ranking more forcefully — volume doesn't change voting outcomes; only voters' rankings do",
            f"{p['lead_b']} should put their lowest priority first as a sacrifice to seem generous — giving up position on your unimportant items doesn't guarantee others reciprocate on your important ones",
            f"Strategic misrepresentation is unethical and should not be considered — the question asks about strategy, not ethics; this is standard majority voting behavior",
        ]
        explanation = (
            f"In majority voting with strategic actors (Gibbard-Satterthwaite theorem), "
            f"misrepresenting lower preferences to build coalitions for top priorities is "
            f"a well-studied phenomenon. {p['lead_b']}'s optimal move is to align lower-ranked "
            f"preferences with a potential coalition partner."
        )
        return answer, wrong, explanation

    def _answer_logroll_opportunity(self, p: dict) -> tuple[str, list[str], str]:
        rank_a = p["_rank_a"]
        rank_b = p["_rank_b"]
        rank_c = p["_rank_c"]
        projects = p["_projects"]
        answer = (
            f"Yes, logrolling is possible. Each lead's top priority is different: "
            f"{p['lead_a']} wants {rank_a[0]}, {p['lead_b']} wants {rank_b[0]}, "
            f"{p['lead_c']} wants {rank_c[0]}. A deal where each lead's top priority "
            f"gets a high ranking (e.g., ordered by 'whose top priority is it?') could "
            f"make all three better off than simple majority voting, which would only "
            f"satisfy two of three leads. The sequence would be: negotiate which top "
            f"priorities go 1st and 2nd (requiring two leads to agree), then the third lead "
            f"accepts a lower position for their top item in exchange for better placement "
            f"of their second-choice item."
        )
        wrong = [
            "Logrolling is impossible when there are more than 2 parties — logrolling with 3+ parties is well-studied and often more productive than bilateral trades",
            "Everyone should just vote honestly; trading votes is manipulation — logrolling is a standard mechanism for improving collective outcomes in multi-issue voting",
            "The projects should be prioritized purely on technical merit — the question asks about negotiation strategy, not technical evaluation criteria",
        ]
        explanation = (
            "Logrolling (vote trading across issues) is Pareto-improving when parties "
            "have different intensities of preference across issues. If each lead cares "
            "most about a different project, trading lower-priority votes for support on "
            "top priorities makes everyone better off."
        )
        return answer, wrong, explanation

    def _answer_leverage_assessment(self, p: dict) -> tuple[str, list[str], str]:
        comp_offer = p["_comp_offer"]
        base_offer = p["_base_offer"]
        ceiling = p["_ceiling"]
        months = int(p["months_open"])
        # Candidate has competing offer but prefers this role
        # Manager has been searching a long time and next candidate is weak
        if months >= 4:
            answer = (
                f"{p['candidate_name']} has more leverage. They have a concrete competing "
                f"offer at ${comp_offer}K from {p['competitor']}, giving them a strong BATNA. "
                f"Meanwhile, {p['manager_name']} has had the role open for {months} months "
                f"with the next-best candidate scoring significantly lower. The cost of "
                f"failed negotiation is higher for the manager (extended vacancy, settling for "
                f"a weaker candidate) than for the candidate (taking the competing offer they "
                f"find less appealing but still viable). The candidate's leverage is strong but "
                f"not unlimited — their preference for this role over {p['competitor']} reduces "
                f"the credibility of walking away."
            )
        else:
            answer = (
                f"Leverage is roughly balanced. {p['candidate_name']} has a competing offer "
                f"at ${comp_offer}K, but their preference for this role weakens their walkaway "
                f"credibility. {p['manager_name']} has been searching for {months} months "
                f"(moderately long) and the weak next-best candidate gives them motivation to "
                f"close, but the shorter search timeframe means they aren't desperate. "
                f"The final outcome will depend on negotiation skill more than structural leverage."
            )
        wrong = [
            f"The company always has more leverage because they control the budget — leverage depends on alternatives, not position; the candidate's competing offer creates real power",
            f"{p['candidate_name']} has total control because they can just take the other offer — their stated preference for this role weakens their walkaway credibility",
            f"Leverage doesn't matter; the offer is the offer — salary negotiation is standard practice and companies typically build in negotiation room",
        ]
        explanation = (
            f"Leverage analysis considers both parties' BATNAs and time pressure. "
            f"Candidate's BATNA: ${comp_offer}K competing offer (but prefers this role). "
            f"Manager's BATNA: continue searching ({months} months in, weak alternative candidate). "
            f"The longer the search, the more leverage shifts to the candidate."
        )
        return answer, wrong, explanation

    def _answer_creative_structure(self, p: dict) -> tuple[str, list[str], str]:
        base_offer = p["_base_offer"]
        ceiling = p["_ceiling"]
        equity = p["_equity"]
        max_equity = p["_max_equity"]
        comp_offer = p["_comp_offer"]
        answer = (
            f"The most effective proposal addresses the budget ceiling constraint (${ceiling}K base) "
            f"while reaching competitive total comp. {p['candidate_name']} should propose: "
            f"(1) base salary at or near ${ceiling}K (the manager's ceiling), "
            f"(2) increased equity from {equity} to approximately {max_equity} units to bridge "
            f"the gap to the competing offer's total comp, and "
            f"(3) a signing bonus or guaranteed first-year bonus to address the immediate "
            f"compensation gap. This lets {p['manager_name']} stay within their base budget "
            f"while {p['candidate_name']} gets total compensation competitive with the "
            f"${comp_offer}K competing offer. Equity also aligns incentives long-term."
        )
        wrong = [
            f"Just demand ${comp_offer}K base — this may exceed the budget ceiling of ${ceiling}K, making the request impossible regardless of willingness",
            f"Accept the original offer of ${base_offer}K to avoid seeming greedy — under-negotiating leaves value on the table and signals low self-assessment",
            f"Ask for double the equity and nothing else — equity alone has uncertain value and doesn't address immediate cash flow needs",
        ]
        explanation = (
            f"Creative structuring works around constraints. Base ceiling: ${ceiling}K. "
            f"Equity authority: up to {max_equity} units. By moving value from constrained "
            f"dimensions (base salary) to flexible ones (equity, bonuses), both parties' "
            f"interests can be satisfied."
        )
        return answer, wrong, explanation

    def _answer_reveal_competing_offer(self, p: dict) -> tuple[str, list[str], str]:
        comp_offer = p["_comp_offer"]
        base_offer = p["_base_offer"]
        answer = (
            f"{p['candidate_name']} should reveal the competing offer but frame it carefully. "
            f"Benefits: the ${comp_offer}K offer establishes a market reference point above the "
            f"current ${base_offer}K offer, creating justified pressure to increase comp. "
            f"Risks: if {p['candidate_name']} reveals they prefer this role, the competing offer "
            f"loses its threat value — {p['manager_name']} may call the bluff. "
            f"Optimal framing: 'I have a strong offer at ${comp_offer}K and I'm genuinely considering "
            f"it, but I'm excited about this role's growth potential. Can we find a package that makes "
            f"the decision easier?' This signals the alternative is real without revealing it's less "
            f"preferred, maintaining walkaway credibility while showing genuine interest."
        )
        wrong = [
            f"Never reveal competing offers — they seem adversarial. This ignores that competing offers are the most legitimate form of negotiation leverage",
            f"Reveal the competing offer and say they'll leave unless matched exactly. This is an ultimatum that may backfire and precludes creative compensation structures",
            f"Fabricate a higher competing offer to get more leverage. This is unethical, easily verified, and if discovered would destroy the relationship and the offer",
        ]
        explanation = (
            f"Revealing a competing offer has strategic value (price anchor) and risk "
            f"(reduced walkaway credibility if preference is revealed). The optimal approach "
            f"discloses the offer's existence and amount while maintaining ambiguity about "
            f"which role the candidate would choose."
        )
        return answer, wrong, explanation
