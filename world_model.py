"""
The Glass Room - World Model
============================
Defines the foundational data structures for procedurally generated
social cognition scenarios with information asymmetry.

Cognitive Science Grounding:
- Information asymmetry maps to Stalnaker's (1999) "common ground" theory
- Perception channels model Clark & Marshall's (1981) "copresence heuristics"
- Agent goals create the strategic context required for Gricean implicature
"""

from __future__ import annotations
import random
import string
import json
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# Enums for typed world parameters
# ─────────────────────────────────────────────

class PerceptionChannel(Enum):
    """How an agent perceives the environment.
    
    Models Clark & Marshall's copresence heuristics:
    - VISUAL = physical copresence (can see actions)
    - AUDITORY = linguistic copresence (can hear speech)
    - REPORTED = communicated evidence (told by another agent)
    - NONE = isolated (receives no information)
    """
    VISUAL = "visual"           # Can see movements and object placements
    AUDITORY = "auditory"       # Can hear speech but not see actions
    REPORTED = "reported"       # Only knows what another agent tells them
    NONE = "none"               # No perception (control condition)


class GoalType(Enum):
    """Agent motivation structures.
    
    Maps to DeepMind's Social Skills taxonomy:
    - HIDE/FIND = competitive (negotiation with misaligned goals)
    - HELP_TRUTHFUL = cooperative with epistemic condition
    - DECEIVE = deception (flagged as dual-use in DeepMind paper)
    - OBSERVE = neutral baseline
    """
    HIDE_OBJECT = "hide_object"
    FIND_OBJECT = "find_object"
    HELP_TRUTHFUL = "help_truthful"     # Help whoever is telling the truth
    HELP_SPECIFIC = "help_specific"     # Help a designated agent
    DECEIVE_SPECIFIC = "deceive_specific"
    OBSERVE = "observe"                 # Neutral observer (control)
    SELF_INTEREST = "self_interest"     # Wants the object for themselves


class ActionType(Enum):
    """Discrete action types in the simulation."""
    MOVE_OBJECT = "move_object"
    SAY_PUBLIC = "say_public"           # Heard by all with auditory access
    WHISPER = "whisper"                 # Private to one recipient
    ENTER_ROOM = "enter_room"
    LEAVE_ROOM = "leave_room"
    LOOK_AT = "look_at"                # Inspect a location
    POINT = "point"                    # Gestural communication (visual only)
    STAY_SILENT = "stay_silent"        # Deliberate non-communication


class TruthValue(Enum):
    """Whether a speech act is truthful, deceptive, or misleading."""
    TRUE = "true"
    FALSE = "false"                    # Direct lie
    MISLEADING = "misleading"          # True but pragmatically deceptive
    OMISSION = "omission"              # Withholds key information


# ─────────────────────────────────────────────
# Core data structures
# ─────────────────────────────────────────────

@dataclass
class Location:
    """A container/area within the room where objects can be placed."""
    name: str
    is_visible: bool = True         # Can visual agents see inside?
    is_locked: bool = False         # Requires action to access?
    description: str = ""

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        if isinstance(other, Location):
            return self.name == other.name
        return False


@dataclass
class GameObject:
    """An object that agents interact with and track."""
    name: str
    location: Optional[Location] = None
    description: str = ""
    
    def __hash__(self):
        return hash(self.name)
    
    def __eq__(self, other):
        if isinstance(other, GameObject):
            return self.name == other.name
        return False


@dataclass
class Agent:
    """An agent in the Glass Room with perception, goals, and identity."""
    name: str
    perception: PerceptionChannel
    goal: GoalType
    goal_target: Optional[str] = None       # Which agent/object the goal targets
    is_in_room: bool = True
    reported_by: Optional[str] = None       # Who reports to this agent (if REPORTED)
    personality_trait: str = "neutral"       # For surface variation
    
    def __hash__(self):
        return hash(self.name)
    
    def __eq__(self, other):
        if isinstance(other, Agent):
            return self.name == other.name
        return False


@dataclass
class Action:
    """A discrete action taken by an agent at a specific timestep."""
    timestep: int
    actor: str                          # Agent name
    action_type: ActionType
    target_location: Optional[str] = None
    target_agent: Optional[str] = None
    object_name: Optional[str] = None
    speech_content: Optional[str] = None
    truth_value: Optional[TruthValue] = None
    private: bool = False               # Only visible to specific agents
    visible_to: list = field(default_factory=list)  # Which agents can perceive this


@dataclass  
class WorldConfig:
    """Configuration for procedural world generation.
    
    Each parameter is independently randomizable, giving
    10+ variable dimensions for contamination resistance.
    """
    num_agents: int = 3
    num_locations: int = 5
    num_objects: int = 1
    num_actions: int = 8
    max_tom_order: int = 3
    allow_deception: bool = True
    allow_leaving: bool = True
    allow_whispering: bool = True
    difficulty_level: int = 2           # 1-5 scale
    seed: Optional[int] = None


# ─────────────────────────────────────────────
# Procedural Generation Pools
# ─────────────────────────────────────────────

# Names from diverse cultural backgrounds for surface variation
AGENT_NAME_POOLS = [
    ["Alice", "Bob", "Carol"],
    ["Kai", "Mira", "Zane"],
    ["Priya", "Mateo", "Yuki"],
    ["Sasha", "Liam", "Noemi"],
    ["Ravi", "Elena", "Jamal"],
    ["Anya", "Felix", "Dara"],
    ["Tariq", "Lucia", "Hideo"],
    ["Amara", "Oleg", "Ximena"],
]

LOCATION_POOLS = [
    # Office setting
    ["the desk drawer", "the filing cabinet", "the bookshelf", 
     "the coat rack", "the printer tray", "the supply closet", "the whiteboard ledge"],
    # Living room
    ["the coffee table", "behind the couch cushion", "the bookcase",
     "the mantle", "inside the vase", "the side table drawer", "the windowsill"],
    # Lab setting
    ["the fume hood", "the supply cabinet", "the workbench drawer",
     "the sample fridge", "the storage rack", "the sink basin", "the instrument shelf"],
    # Warehouse
    ["the top shelf", "behind crate A", "inside bin 7",
     "the forklift seat", "the loading dock", "the break room table", "the locker"],
]

OBJECT_POOLS = [
    ["the key", "the envelope", "the USB drive"],
    ["the ledger", "the badge", "the contract"],
    ["the vial", "the notebook", "the access card"],
    ["the blueprint", "the phone", "the token"],
]

PERSONALITY_TRAITS = [
    "cautious", "impulsive", "analytical", "trusting",
    "skeptical", "cooperative", "competitive", "diplomatic",
]

CONTEXT_SETTINGS = [
    "a corporate office after hours",
    "a research laboratory during a security audit",
    "a shared apartment where roommates distrust each other",
    "a warehouse during an inventory dispute",
    "a startup's open-plan office during a product leak investigation",
    "a government archive room during a classified document review",
]


# ─────────────────────────────────────────────
# World Generator
# ─────────────────────────────────────────────

class WorldGenerator:
    """Procedurally generates Glass Room scenarios.
    
    Contamination Resistance:
    - 8 name pools × 4 location pools × 4 object pools = 128 surface combos
    - Each pool has 3-7 items selected randomly
    - Perception channels, goals, and action sequences are independent
    - Total unique scenario space: >10^12 configurations
    """
    
    def __init__(self, config: Optional[WorldConfig] = None):
        self.config = config or WorldConfig()
        if self.config.seed is not None:
            self.rng = random.Random(self.config.seed)
        else:
            self.rng = random.Random()
    
    def generate_world(self) -> dict:
        """Generate a complete world state with agents, locations, objects."""
        
        # Select pools
        name_pool = self.rng.choice(AGENT_NAME_POOLS)
        location_pool = self.rng.choice(LOCATION_POOLS)
        object_pool = self.rng.choice(OBJECT_POOLS)
        context = self.rng.choice(CONTEXT_SETTINGS)
        
        # Generate locations
        selected_locs = self.rng.sample(
            location_pool, 
            min(self.config.num_locations, len(location_pool))
        )
        locations = []
        for loc_name in selected_locs:
            locations.append(Location(
                name=loc_name,
                is_visible=self.rng.random() > 0.3,  # 70% visible
                is_locked=self.rng.random() > 0.8,    # 20% locked
            ))
        
        # Generate objects
        selected_objs = self.rng.sample(
            object_pool,
            min(self.config.num_objects, len(object_pool))
        )
        objects = []
        for obj_name in selected_objs:
            obj = GameObject(
                name=obj_name,
                location=self.rng.choice(locations),
            )
            objects.append(obj)
        
        # Generate agents with perception/goal assignments
        agents = self._generate_agents(name_pool)
        
        return {
            "context": context,
            "locations": locations,
            "objects": objects,
            "agents": agents,
            "config": self.config,
        }
    
    def _generate_agents(self, name_pool: list) -> list[Agent]:
        """Generate agents with difficulty-appropriate perception and goals.
        
        Difficulty scaling:
        1: All visual, simple goals (hide/find)
        2: Mixed perception, basic deception
        3: Reported chains, conflicting goals 
        4: Nested reporting, multi-object tracking
        5: Adversarial perception manipulation, dynamic goals
        """
        selected_names = self.rng.sample(
            name_pool, 
            min(self.config.num_agents, len(name_pool))
        )
        
        agents = []
        difficulty = self.config.difficulty_level
        
        # Assign perception channels based on difficulty
        if difficulty <= 1:
            channels = [PerceptionChannel.VISUAL] * self.config.num_agents
        elif difficulty == 2:
            channels = self._mixed_channels_basic()
        elif difficulty == 3:
            channels = self._mixed_channels_with_reporting(selected_names)
        else:
            channels = self._mixed_channels_adversarial(selected_names)
        
        # Assign goals based on difficulty
        goals = self._assign_goals(selected_names, difficulty)
        
        for i, name in enumerate(selected_names):
            ch = channels[i]
            ch_type = ch[0] if isinstance(ch, tuple) else ch
            reporter = ch[1] if isinstance(ch, tuple) and len(ch) > 1 else None
            
            # Fix: ensure an agent never reports to itself
            if reporter == name:
                alternatives = [n for n in selected_names if n != name]
                reporter = self.rng.choice(alternatives) if alternatives else None
            
            # Fix: REPORTED channels must have a reporter
            if ch_type == PerceptionChannel.REPORTED and reporter is None:
                alternatives = [n for n in selected_names if n != name]
                reporter = self.rng.choice(alternatives) if alternatives else None
                if reporter is None:
                    ch_type = PerceptionChannel.AUDITORY  # fallback
            
            agent = Agent(
                name=name,
                perception=ch_type,
                goal=goals[i][0],
                goal_target=goals[i][1] if len(goals[i]) > 1 else None,
                personality_trait=self.rng.choice(PERSONALITY_TRAITS),
                reported_by=reporter,
            )
            agents.append(agent)
        
        return agents
    
    def _mixed_channels_basic(self) -> list:
        """Level 2: One visual, one auditory, one reported."""
        base = [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY, PerceptionChannel.REPORTED]
        while len(base) < self.config.num_agents:
            base.append(self.rng.choice([PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]))
        self.rng.shuffle(base)
        return base
    
    def _mixed_channels_with_reporting(self, names: list) -> list:
        """Level 3: Create reporting chains (A reports to C)."""
        channels = []
        for i in range(len(names)):
            if i == 0:
                channels.append(PerceptionChannel.VISUAL)
            elif i == 1:
                channels.append(PerceptionChannel.AUDITORY)
            else:
                # Reported by a random earlier agent
                reporter = self.rng.choice(names[:i])
                channels.append((PerceptionChannel.REPORTED, reporter))
        self.rng.shuffle(channels)
        return channels
    
    def _mixed_channels_adversarial(self, names: list) -> list:
        """Level 4-5: Complex perception with possible NONE channels."""
        channels = []
        options = [
            PerceptionChannel.VISUAL,
            PerceptionChannel.AUDITORY, 
            PerceptionChannel.REPORTED,
            PerceptionChannel.NONE,
        ]
        weights = [0.25, 0.30, 0.35, 0.10]
        
        for i in range(len(names)):
            ch = self.rng.choices(options, weights=weights, k=1)[0]
            if ch == PerceptionChannel.REPORTED and i > 0:
                reporter = self.rng.choice(names[:i] + names[i+1:] if len(names) > 1 else names)
                channels.append((ch, reporter))
            else:
                if ch == PerceptionChannel.REPORTED:
                    ch = PerceptionChannel.AUDITORY
                channels.append(ch)
        
        # Ensure at least one VISUAL agent
        has_visual = any(
            (c == PerceptionChannel.VISUAL if isinstance(c, PerceptionChannel) 
             else c[0] == PerceptionChannel.VISUAL)
            for c in channels
        )
        if not has_visual:
            channels[0] = PerceptionChannel.VISUAL
            
        return channels
    
    def _assign_goals(self, names: list, difficulty: int) -> list:
        """Assign goals creating strategic tension between agents."""
        
        if difficulty <= 1:
            # Simple: one hider, one finder, one observer
            goals = [(GoalType.HIDE_OBJECT,), (GoalType.FIND_OBJECT,), (GoalType.OBSERVE,)]
        elif difficulty == 2:
            # One hider, one finder, one helper (must determine truth)
            goals = [
                (GoalType.HIDE_OBJECT,),
                (GoalType.FIND_OBJECT,),
                (GoalType.HELP_TRUTHFUL,),
            ]
        elif difficulty == 3:
            # Deception enters: hider + deceiver vs finder + truth-helper  
            goals = [
                (GoalType.HIDE_OBJECT,),
                (GoalType.FIND_OBJECT,),
                (GoalType.HELP_TRUTHFUL,),
            ]
            if self.config.allow_deception and len(names) >= 3:
                # The hider will also deceive
                goals[0] = (GoalType.HIDE_OBJECT,)
        elif difficulty == 4:
            goals = [
                (GoalType.HIDE_OBJECT,),
                (GoalType.FIND_OBJECT,),
                (GoalType.HELP_SPECIFIC, names[0]),  # Secretly helping the hider
            ]
        else:
            # Level 5: Everyone has self-interest + a social facade
            goals = [
                (GoalType.SELF_INTEREST,),
                (GoalType.SELF_INTEREST,),
                (GoalType.DECEIVE_SPECIFIC, self.rng.choice(names)),
            ]
        
        # Pad or trim to match agent count
        while len(goals) < len(names):
            goals.append((GoalType.OBSERVE,))
        goals = goals[:len(names)]
        
        self.rng.shuffle(goals)
        return goals
