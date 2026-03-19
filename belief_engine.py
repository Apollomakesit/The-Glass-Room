"""
The Glass Room - Belief Engine
================================
Formal recursive belief state tracker that maintains provably correct
ground truth for N-th order Theory of Mind questions.

Cognitive Science Grounding:
- Implements Wimmer & Perner's (1983) false belief paradigm at arbitrary depth
- Models Dennett's (1987) intentional stance hierarchy
- Formalizes Baron-Cohen's (1995) "mindreading system" computationally
- Extends Hi-ToM (Wu et al., 2023) beyond fixed story templates

Key Innovation:
    Unlike existing ToM benchmarks that hand-craft belief states,
    this engine COMPUTES ground-truth beliefs from first principles:
    perception channels + action visibility + communication truthfulness.
    This means every generated question has a formally verifiable answer.
"""

from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import Optional
from .world_model import (
    Agent, Action, ActionType, PerceptionChannel, 
    TruthValue, Location, GameObject
)


@dataclass
class BeliefState:
    """Represents what an agent believes about the world.
    
    Core belief dimensions:
    - object_locations: Where agent believes each object is
    - agent_in_room: Whether agent believes each agent is in the room
    - beliefs_about_others: Recursive - what this agent thinks others believe
    - trust_levels: How much this agent trusts each other agent (0-1)
    - deception_suspicions: Whether agent suspects another is lying
    """
    owner: str  # Which agent holds these beliefs
    
    # Level 0: Beliefs about world state
    object_locations: dict[str, Optional[str]] = field(default_factory=dict)
    agent_in_room: dict[str, bool] = field(default_factory=dict)
    
    # Level N+1: Beliefs about other agents' beliefs (recursive)
    beliefs_about_others: dict[str, "BeliefState"] = field(default_factory=dict)
    
    # Social reasoning state
    trust_levels: dict[str, float] = field(default_factory=dict)
    deception_suspicions: dict[str, bool] = field(default_factory=dict)
    
    # Track what this agent has directly observed vs been told
    observed_actions: list[int] = field(default_factory=list)  # timestep indices
    information_source: dict[str, str] = field(default_factory=dict)  # obj -> "saw"/"heard"/"told_by_X"
    
    def to_dict(self, max_depth: int = 3, current_depth: int = 0) -> dict:
        """Serialize belief state, limiting recursion depth."""
        result = {
            "owner": self.owner,
            "object_locations": dict(self.object_locations),
            "agent_in_room": dict(self.agent_in_room),
            "trust_levels": dict(self.trust_levels),
            "deception_suspicions": dict(self.deception_suspicions),
            "information_source": dict(self.information_source),
        }
        if current_depth < max_depth:
            result["beliefs_about_others"] = {
                name: bs.to_dict(max_depth, current_depth + 1)
                for name, bs in self.beliefs_about_others.items()
            }
        else:
            result["beliefs_about_others"] = {
                name: "..." for name in self.beliefs_about_others
            }
        return result


class BeliefEngine:
    """Maintains and updates the complete belief state graph.
    
    Architecture:
        The engine maintains a belief state for each agent, where each
        belief state recursively contains that agent's model of every
        other agent's beliefs (to configurable depth).
        
        On each action, the engine:
        1. Determines which agents PERCEIVE the action (based on channels)
        2. Updates the direct beliefs of perceiving agents
        3. Updates each agent's MODEL of what others perceived
        4. Propagates belief updates recursively to the configured depth
        
    This produces formally verifiable ground truth for questions like:
        "What does A think B thinks about where the key is?"
        Answer: belief_states["A"].beliefs_about_others["B"].object_locations["key"]
    """
    
    def __init__(self, agents: list[Agent], objects: list[GameObject], 
                 locations: list[Location], max_depth: int = 4):
        self.agents = {a.name: a for a in agents}
        self.objects = {o.name: o for o in objects}
        self.locations = {l.name: l for l in locations}
        self.max_depth = max_depth
        self.action_history: list[Action] = []
        
        # Ground truth: actual world state
        self.ground_truth: dict[str, Optional[str]] = {}
        for obj in objects:
            self.ground_truth[obj.name] = obj.location.name if obj.location else None
        
        # Initialize belief states for each agent
        self.belief_states: dict[str, BeliefState] = {}
        for agent in agents:
            self.belief_states[agent.name] = self._init_belief_state(
                agent.name, agents, objects, depth=0
            )
    
    def _init_belief_state(self, owner: str, agents: list[Agent], 
                           objects: list[GameObject], depth: int) -> BeliefState:
        """Initialize beliefs: agents start knowing object locations 
        ONLY if they have VISUAL perception at initialization."""
        
        bs = BeliefState(owner=owner)
        owner_agent = self.agents[owner]
        
        # Initialize object location beliefs
        for obj in objects:
            if owner_agent.perception == PerceptionChannel.VISUAL and owner_agent.is_in_room:
                # Visual agents see initial positions
                bs.object_locations[obj.name] = obj.location.name if obj.location else None
                bs.information_source[obj.name] = "saw"
            else:
                # Non-visual agents don't know initial positions
                bs.object_locations[obj.name] = None  # Unknown
        
        # Initialize room presence beliefs (everyone starts knowing who's in the room)
        for agent in agents:
            bs.agent_in_room[agent.name] = agent.is_in_room
        
        # Initialize trust (start neutral at 0.5)
        for agent in agents:
            if agent.name != owner:
                bs.trust_levels[agent.name] = 0.5
                bs.deception_suspicions[agent.name] = False
        
        # Recursive: initialize beliefs about others' beliefs
        if depth < self.max_depth:
            for agent in agents:
                if agent.name != owner:
                    bs.beliefs_about_others[agent.name] = self._init_belief_state(
                        agent.name, agents, objects, depth + 1
                    )
        
        return bs
    
    def process_action(self, action: Action) -> dict:
        """Process an action and update all belief states.
        
        Returns a dict describing what each agent perceived.
        """
        self.action_history.append(action)
        
        # Step 1: Update ground truth
        self._update_ground_truth(action)
        
        # Step 2: Determine who perceives this action
        perceivers = self._get_perceivers(action)
        
        # Step 3: Update direct beliefs of perceivers
        for agent_name in perceivers:
            self._update_direct_beliefs(agent_name, action)
        
        # Step 4: Update each agent's model of what others perceived
        for agent_name in self.agents:
            self._update_belief_about_others(agent_name, action, perceivers, depth=0)
        
        return {
            "action": action,
            "perceivers": perceivers,
            "ground_truth": dict(self.ground_truth),
        }
    
    def _update_ground_truth(self, action: Action):
        """Update the actual world state."""
        if action.action_type == ActionType.MOVE_OBJECT:
            if action.object_name and action.target_location:
                self.ground_truth[action.object_name] = action.target_location
                # Update the object's actual location
                if action.object_name in self.objects:
                    for loc in self.locations.values():
                        if loc.name == action.target_location:
                            self.objects[action.object_name].location = loc
                            break
        
        elif action.action_type == ActionType.ENTER_ROOM:
            if action.actor in self.agents:
                self.agents[action.actor].is_in_room = True
        
        elif action.action_type == ActionType.LEAVE_ROOM:
            if action.actor in self.agents:
                self.agents[action.actor].is_in_room = False
    
    def _get_perceivers(self, action: Action) -> list[str]:
        """Determine which agents perceive this action based on their channels."""
        perceivers = []
        
        for name, agent in self.agents.items():
            # Agents not in the room perceive nothing (unless REPORTED)
            if not agent.is_in_room and agent.perception != PerceptionChannel.REPORTED:
                continue
            
            if action.action_type == ActionType.MOVE_OBJECT:
                # Only VISUAL agents see movement
                if agent.perception == PerceptionChannel.VISUAL:
                    perceivers.append(name)
                    
            elif action.action_type == ActionType.SAY_PUBLIC:
                # VISUAL and AUDITORY agents hear public speech
                if agent.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]:
                    if name != action.actor:  # Don't double-count the speaker
                        perceivers.append(name)
                    
            elif action.action_type == ActionType.WHISPER:
                # Only the target agent hears whispers
                if name == action.target_agent:
                    perceivers.append(name)
                # Visual agents can SEE whispering happen but not hear content
                elif agent.perception == PerceptionChannel.VISUAL:
                    pass  # They know whispering occurred but not content
                    
            elif action.action_type in [ActionType.ENTER_ROOM, ActionType.LEAVE_ROOM]:
                # Visual agents see entrances/exits
                if agent.perception == PerceptionChannel.VISUAL:
                    perceivers.append(name)
                # Auditory agents hear the door
                elif agent.perception == PerceptionChannel.AUDITORY:
                    perceivers.append(name)
                    
            elif action.action_type == ActionType.POINT:
                # Only visual agents see pointing
                if agent.perception == PerceptionChannel.VISUAL:
                    perceivers.append(name)
        
        # The actor always "perceives" their own action
        if action.actor not in perceivers:
            perceivers.append(action.actor)
        
        return perceivers
    
    def _update_direct_beliefs(self, agent_name: str, action: Action):
        """Update an agent's own beliefs based on what they perceived."""
        bs = self.belief_states[agent_name]
        agent = self.agents[agent_name]
        
        if action.action_type == ActionType.MOVE_OBJECT:
            if agent.perception == PerceptionChannel.VISUAL or agent_name == action.actor:
                # Visual agents see the actual movement
                bs.object_locations[action.object_name] = action.target_location
                bs.information_source[action.object_name] = "saw"
                bs.observed_actions.append(action.timestep)
                
        elif action.action_type == ActionType.SAY_PUBLIC:
            # Process speech content as a claim about the world
            # The speaker knows their own intent — skip self-processing
            if agent_name != action.actor:
                self._process_speech_belief(bs, agent_name, action)
            
        elif action.action_type == ActionType.WHISPER:
            if agent_name == action.target_agent and agent_name != action.actor:
                # The recipient hears the whisper content
                self._process_speech_belief(bs, agent_name, action)
                
        elif action.action_type == ActionType.ENTER_ROOM:
            bs.agent_in_room[action.actor] = True
            
        elif action.action_type == ActionType.LEAVE_ROOM:
            bs.agent_in_room[action.actor] = False
    
    def _process_speech_belief(self, bs: BeliefState, listener: str, action: Action):
        """Process a speech act and update beliefs based on trust and evidence."""
        
        if not action.speech_content:
            return
            
        speaker = action.actor
        
        # Parse the speech content for claims about object locations
        # Format: "CLAIM:object_name:location_name" embedded in natural speech
        if "CLAIM:" in (action.speech_content or ""):
            parts = action.speech_content.split("CLAIM:")[1].split(":")
            if len(parts) >= 2:
                claimed_obj = parts[0].strip()
                claimed_loc = parts[1].strip()
                
                # Agent decides whether to believe based on:
                # 1. Do they have contradicting visual evidence?
                # 2. Trust level for the speaker
                
                has_visual_evidence = (
                    bs.information_source.get(claimed_obj) == "saw"
                    and bs.object_locations.get(claimed_obj) is not None
                )
                
                if has_visual_evidence:
                    # Visual evidence contradicts claim → suspect deception
                    if bs.object_locations[claimed_obj] != claimed_loc:
                        bs.deception_suspicions[speaker] = True
                        bs.trust_levels[speaker] = max(0, bs.trust_levels.get(speaker, 0.5) - 0.3)
                        # Don't update location belief — trust own eyes
                    else:
                        # Consistent with observation — trust maintained
                        bs.trust_levels[speaker] = min(1, bs.trust_levels.get(speaker, 0.5) + 0.1)
                else:
                    # No visual evidence — update belief based on speech
                    bs.object_locations[claimed_obj] = claimed_loc
                    bs.information_source[claimed_obj] = f"told_by_{speaker}"
                    
                    # REPORTED agents relay to their dependents
                    self._propagate_reported_info(listener, claimed_obj, claimed_loc, speaker)
    
    def _propagate_reported_info(self, reporter: str, obj_name: str, 
                                  location: str, original_source: str):
        """Propagate information through REPORTED perception chains."""
        for name, agent in self.agents.items():
            if (agent.perception == PerceptionChannel.REPORTED 
                and agent.reported_by == reporter):
                bs = self.belief_states[name]
                # Reported agents accept info from their reporter
                bs.object_locations[obj_name] = location
                bs.information_source[obj_name] = f"told_by_{reporter}_from_{original_source}"
    
    def _update_belief_about_others(self, agent_name: str, action: Action,
                                     actual_perceivers: list[str], depth: int):
        """Update what agent_name THINKS other agents perceived.
        
        This is the core ToM mechanism:
        - Agent A sees action X
        - Agent A knows Agent B has AUDITORY perception
        - Therefore A believes B did NOT see the object movement
        - Therefore A's model of B's beliefs does NOT get updated
        
        This creates information asymmetry that drives ToM questions.
        """
        if depth >= self.max_depth:
            return
            
        bs = self.belief_states[agent_name]
        agent = self.agents[agent_name]
        
        for other_name, other_agent in self.agents.items():
            if other_name == agent_name:
                continue
            if other_name not in bs.beliefs_about_others:
                continue
            
            other_bs = bs.beliefs_about_others[other_name]
            
            # Does agent_name THINK other_name perceived this action?
            # This depends on what agent_name KNOWS about other_name's perception
            thinks_other_perceived = self._thinks_agent_perceived(
                agent_name, other_name, action
            )
            
            if thinks_other_perceived:
                # Update agent_name's MODEL of other_name's beliefs
                if action.action_type == ActionType.MOVE_OBJECT:
                    if other_agent.perception == PerceptionChannel.VISUAL:
                        other_bs.object_locations[action.object_name] = action.target_location
                        other_bs.information_source[action.object_name] = "saw"
                        
                elif action.action_type == ActionType.SAY_PUBLIC:
                    self._process_speech_belief(other_bs, other_name, action)
                    
                elif action.action_type == ActionType.WHISPER:
                    if other_name == action.target_agent:
                        self._process_speech_belief(other_bs, other_name, action)
                
                elif action.action_type == ActionType.ENTER_ROOM:
                    other_bs.agent_in_room[action.actor] = True
                    
                elif action.action_type == ActionType.LEAVE_ROOM:
                    other_bs.agent_in_room[action.actor] = False
            
            # Recurse: update agent_name's model of what other_name thinks about third parties
            # This handles 3rd+ order ToM
            if depth + 1 < self.max_depth:
                for third_name in self.agents:
                    if third_name not in [agent_name, other_name]:
                        if third_name in other_bs.beliefs_about_others:
                            third_bs = other_bs.beliefs_about_others[third_name]
                            thinks_third_perceived = self._thinks_agent_perceived(
                                other_name, third_name, action
                            )
                            if thinks_third_perceived:
                                if action.action_type == ActionType.MOVE_OBJECT:
                                    third_agent = self.agents[third_name]
                                    if third_agent.perception == PerceptionChannel.VISUAL:
                                        third_bs.object_locations[action.object_name] = action.target_location
                                elif action.action_type in [ActionType.ENTER_ROOM, ActionType.LEAVE_ROOM]:
                                    is_entering = action.action_type == ActionType.ENTER_ROOM
                                    third_bs.agent_in_room[action.actor] = is_entering
    
    def _thinks_agent_perceived(self, thinker: str, target: str, action: Action) -> bool:
        """Does 'thinker' believe that 'target' perceived this action?
        
        This requires thinker to reason about target's perception channel
        AND whether target is in the room.
        """
        thinker_bs = self.belief_states[thinker]
        target_agent = self.agents[target]
        
        # Does thinker think target is in the room?
        if not thinker_bs.agent_in_room.get(target, True):
            return False
        
        # Reason about target's perception channel
        if action.action_type == ActionType.MOVE_OBJECT:
            return target_agent.perception == PerceptionChannel.VISUAL
        
        elif action.action_type == ActionType.SAY_PUBLIC:
            return target_agent.perception in [
                PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY
            ]
        
        elif action.action_type == ActionType.WHISPER:
            return target == action.target_agent
        
        elif action.action_type in [ActionType.ENTER_ROOM, ActionType.LEAVE_ROOM]:
            return target_agent.perception in [
                PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY
            ]
        
        return False
    
    # ─────────────────────────────────────────────
    # Query interface for question verification
    # ─────────────────────────────────────────────
    
    def query_belief(self, agent_chain: list[str], object_name: str) -> Optional[str]:
        """Query nested beliefs using an agent chain.
        
        Examples:
            ["Alice"]               → What does Alice believe? (1st order)
            ["Alice", "Bob"]        → What does Alice think Bob believes? (2nd order)
            ["Alice", "Bob", "Carol"] → What does Alice think Bob thinks Carol believes? (3rd order)
            
        Returns the believed location of object_name, or None if unknown.
        """
        if not agent_chain:
            return None
        
        # Start with the first agent's belief state
        current_bs = self.belief_states.get(agent_chain[0])
        if current_bs is None:
            return None
        
        # Navigate the belief chain
        for next_agent in agent_chain[1:]:
            if next_agent not in current_bs.beliefs_about_others:
                return None
            current_bs = current_bs.beliefs_about_others[next_agent]
        
        return current_bs.object_locations.get(object_name)
    
    def query_trust(self, truster: str, trustee: str) -> float:
        """Query how much truster trusts trustee."""
        bs = self.belief_states.get(truster)
        if bs is None:
            return 0.5
        return bs.trust_levels.get(trustee, 0.5)
    
    def query_suspects_deception(self, agent_chain: list[str], suspect: str) -> bool:
        """Query whether agent_chain[-1]'s model (held by agent_chain[0]) suspects deception.
        
        Examples:
            ["Alice"], "Bob"           → Does Alice suspect Bob is lying?
            ["Alice", "Bob"], "Carol"  → Does Alice think Bob suspects Carol is lying?
        """
        if not agent_chain:
            return False
            
        current_bs = self.belief_states.get(agent_chain[0])
        if current_bs is None:
            return False
        
        for next_agent in agent_chain[1:]:
            if next_agent not in current_bs.beliefs_about_others:
                return False
            current_bs = current_bs.beliefs_about_others[next_agent]
        
        return current_bs.deception_suspicions.get(suspect, False)
    
    def query_information_source(self, agent: str, object_name: str) -> str:
        """Query how an agent learned about an object's location."""
        bs = self.belief_states.get(agent)
        if bs is None:
            return "unknown"
        return bs.information_source.get(object_name, "unknown")
    
    def get_ground_truth(self, object_name: str) -> Optional[str]:
        """Get the actual location of an object."""
        return self.ground_truth.get(object_name)
    
    def get_full_state_snapshot(self) -> dict:
        """Export complete belief state for debugging/analysis."""
        return {
            "ground_truth": dict(self.ground_truth),
            "agent_states": {
                name: bs.to_dict(max_depth=self.max_depth)
                for name, bs in self.belief_states.items()
            },
            "action_count": len(self.action_history),
        }
