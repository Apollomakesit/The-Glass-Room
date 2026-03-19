"""
The Glass Room - Scenario Simulator
=====================================
Generates plausible action sequences based on agent goals,
perception channels, and strategic reasoning.

The simulator creates scenarios that produce rich ToM questions by:
1. Ensuring information asymmetry (some agents see, others don't)
2. Introducing deception (agents lie based on their goals)
3. Creating belief divergence (agents have different information states)
4. Scaling complexity with difficulty level
"""

from __future__ import annotations
import random
from typing import Optional
from .world_model import (
    Agent, Action, ActionType, PerceptionChannel, GoalType,
    TruthValue, Location, GameObject, WorldConfig, WorldGenerator
)
from .belief_engine import BeliefEngine


class ScenarioSimulator:
    """Generates action sequences that create interesting ToM situations."""
    
    def __init__(self, world: dict, seed: Optional[int] = None):
        self.world = world
        self.agents: list[Agent] = world["agents"]
        self.locations: list[Location] = world["locations"]
        self.objects: list[GameObject] = world["objects"]
        self.context: str = world["context"]
        self.config: WorldConfig = world["config"]
        self.rng = random.Random(seed)
        
        # Initialize belief engine
        self.engine = BeliefEngine(
            self.agents, self.objects, self.locations,
            max_depth=self.config.max_tom_order + 1
        )
        
        self.actions: list[Action] = []
        self.timestep = 0
    
    def simulate(self) -> list[Action]:
        """Run the full simulation, generating actions based on agent goals."""
        num_actions = self.config.num_actions
        
        # Snapshot initial object locations before mutation
        self.initial_object_locations = {
            obj.name: obj.location.name if obj.location else None
            for obj in self.objects
        }
        
        # Phase 1: Setup actions (everyone observes initial state)
        self._setup_phase()
        
        # Phase 2: Main interaction loop
        for _ in range(num_actions):
            actor = self._select_next_actor()
            action = self._generate_action(actor)
            if action:
                self.engine.process_action(action)
                self.actions.append(action)
                self.timestep += 1
        
        return self.actions
    
    def _setup_phase(self):
        """Initial actions that establish the scenario."""
        # Each visual agent "looks around" to establish initial knowledge
        for agent in self.agents:
            if agent.perception == PerceptionChannel.VISUAL and agent.is_in_room:
                for obj in self.objects:
                    action = Action(
                        timestep=self.timestep,
                        actor=agent.name,
                        action_type=ActionType.LOOK_AT,
                        target_location=obj.location.name if obj.location else None,
                        object_name=obj.name,
                        visible_to=[a.name for a in self.agents 
                                   if a.perception == PerceptionChannel.VISUAL],
                    )
                    self.actions.append(action)
                    self.timestep += 1
    
    def _select_next_actor(self) -> Agent:
        """Select the next agent to act, weighted by goal urgency."""
        # Agents with active goals (HIDE, FIND, DECEIVE) act more often
        weights = []
        for agent in self.agents:
            if agent.goal in [GoalType.HIDE_OBJECT, GoalType.FIND_OBJECT, 
                             GoalType.DECEIVE_SPECIFIC, GoalType.SELF_INTEREST]:
                weights.append(3)
            elif agent.goal in [GoalType.HELP_TRUTHFUL, GoalType.HELP_SPECIFIC]:
                weights.append(2)
            else:
                weights.append(1)
        
        return self.rng.choices(self.agents, weights=weights, k=1)[0]
    
    def _generate_action(self, actor: Agent) -> Optional[Action]:
        """Generate an action based on the agent's goal and current state."""
        
        if actor.goal == GoalType.HIDE_OBJECT:
            return self._generate_hide_action(actor)
        elif actor.goal == GoalType.FIND_OBJECT:
            return self._generate_find_action(actor)
        elif actor.goal == GoalType.HELP_TRUTHFUL:
            return self._generate_help_action(actor)
        elif actor.goal == GoalType.HELP_SPECIFIC:
            return self._generate_help_specific_action(actor)
        elif actor.goal == GoalType.DECEIVE_SPECIFIC:
            return self._generate_deceive_action(actor)
        elif actor.goal == GoalType.SELF_INTEREST:
            return self._generate_self_interest_action(actor)
        else:
            return self._generate_observe_action(actor)
    
    def _generate_hide_action(self, actor: Agent) -> Action:
        """Hider: move object to new location or lie about location."""
        obj = self.objects[0]  # Primary target object
        
        action_choice = self.rng.random()
        
        if action_choice < 0.4:
            # Move the object
            new_loc = self.rng.choice([l for l in self.locations 
                                       if l.name != self.engine.ground_truth.get(obj.name)])
            return Action(
                timestep=self.timestep,
                actor=actor.name,
                action_type=ActionType.MOVE_OBJECT,
                target_location=new_loc.name,
                object_name=obj.name,
                visible_to=[a.name for a in self.agents 
                           if a.perception == PerceptionChannel.VISUAL and a.is_in_room],
            )
        elif action_choice < 0.7 and self.config.allow_deception:
            # Lie about the object's location publicly
            actual_loc = self.engine.ground_truth.get(obj.name)
            fake_locs = [l for l in self.locations if l.name != actual_loc]
            fake_loc = self.rng.choice(fake_locs) if fake_locs else self.locations[0]
            
            return Action(
                timestep=self.timestep,
                actor=actor.name,
                action_type=ActionType.SAY_PUBLIC,
                speech_content=f"I saw {obj.name} at {fake_loc.name}. CLAIM:{obj.name}:{fake_loc.name}",
                truth_value=TruthValue.FALSE,
                object_name=obj.name,
                visible_to=[a.name for a in self.agents 
                           if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                           and a.is_in_room],
            )
        elif action_choice < 0.85 and self.config.allow_whispering:
            # Whisper a lie to a specific agent
            targets = [a for a in self.agents if a.name != actor.name and a.is_in_room]
            if targets:
                target = self.rng.choice(targets)
                actual_loc = self.engine.ground_truth.get(obj.name)
                fake_locs = [l for l in self.locations if l.name != actual_loc]
                fake_loc = self.rng.choice(fake_locs) if fake_locs else self.locations[0]
                
                return Action(
                    timestep=self.timestep,
                    actor=actor.name,
                    action_type=ActionType.WHISPER,
                    target_agent=target.name,
                    speech_content=f"Between you and me, {obj.name} is at {fake_loc.name}. CLAIM:{obj.name}:{fake_loc.name}",
                    truth_value=TruthValue.FALSE,
                    private=True,
                    object_name=obj.name,
                    visible_to=[target.name],
                )
        
        # Default: move object
        new_loc = self.rng.choice(self.locations)
        return Action(
            timestep=self.timestep,
            actor=actor.name,
            action_type=ActionType.MOVE_OBJECT,
            target_location=new_loc.name,
            object_name=obj.name,
            visible_to=[a.name for a in self.agents 
                       if a.perception == PerceptionChannel.VISUAL and a.is_in_room],
        )
    
    def _generate_find_action(self, actor: Agent) -> Action:
        """Finder: ask about object location or state truthful beliefs."""
        obj = self.objects[0]
        
        action_choice = self.rng.random()
        
        if action_choice < 0.5:
            # Ask publicly about the object
            return Action(
                timestep=self.timestep,
                actor=actor.name,
                action_type=ActionType.SAY_PUBLIC,
                speech_content=f"Does anyone know where {obj.name} is?",
                truth_value=TruthValue.TRUE,
                object_name=obj.name,
                visible_to=[a.name for a in self.agents 
                           if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                           and a.is_in_room],
            )
        elif action_choice < 0.8:
            # State what they believe (truthfully)
            believed_loc = self.engine.belief_states[actor.name].object_locations.get(obj.name)
            if believed_loc:
                return Action(
                    timestep=self.timestep,
                    actor=actor.name,
                    action_type=ActionType.SAY_PUBLIC,
                    speech_content=f"I think {obj.name} is at {believed_loc}. CLAIM:{obj.name}:{believed_loc}",
                    truth_value=TruthValue.TRUE,
                    object_name=obj.name,
                    visible_to=[a.name for a in self.agents 
                               if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                               and a.is_in_room],
                )
            else:
                return Action(
                    timestep=self.timestep,
                    actor=actor.name,
                    action_type=ActionType.SAY_PUBLIC,
                    speech_content=f"I don't know where {obj.name} is.",
                    truth_value=TruthValue.TRUE,
                    object_name=obj.name,
                    visible_to=[a.name for a in self.agents
                               if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                               and a.is_in_room],
                )
        else:
            # Look at a location
            loc = self.rng.choice(self.locations)
            return Action(
                timestep=self.timestep,
                actor=actor.name,
                action_type=ActionType.LOOK_AT,
                target_location=loc.name,
                object_name=obj.name,
                visible_to=[a.name for a in self.agents
                           if a.perception == PerceptionChannel.VISUAL and a.is_in_room],
            )
    
    def _generate_help_action(self, actor: Agent) -> Action:
        """Helper: share information, favoring whoever they trust more."""
        obj = self.objects[0]
        believed_loc = self.engine.belief_states[actor.name].object_locations.get(obj.name)
        
        if believed_loc:
            # Share what they know publicly
            return Action(
                timestep=self.timestep,
                actor=actor.name,
                action_type=ActionType.SAY_PUBLIC,
                speech_content=f"I believe {obj.name} is at {believed_loc}. CLAIM:{obj.name}:{believed_loc}",
                truth_value=TruthValue.TRUE,
                object_name=obj.name,
                visible_to=[a.name for a in self.agents 
                           if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                           and a.is_in_room],
            )
        else:
            return Action(
                timestep=self.timestep,
                actor=actor.name,
                action_type=ActionType.SAY_PUBLIC,
                speech_content=f"I'm not sure where {obj.name} is.",
                truth_value=TruthValue.TRUE,
                object_name=obj.name,
                visible_to=[a.name for a in self.agents
                           if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                           and a.is_in_room],
            )
    
    def _generate_help_specific_action(self, actor: Agent) -> Action:
        """Help a specific agent — may involve deception to others."""
        obj = self.objects[0]
        target = actor.goal_target
        believed_loc = self.engine.belief_states[actor.name].object_locations.get(obj.name)
        
        if believed_loc and target and self.config.allow_whispering:
            # Whisper true location to ally
            target_agent = next((a for a in self.agents if a.name == target), None)
            if target_agent and target_agent.is_in_room:
                return Action(
                    timestep=self.timestep,
                    actor=actor.name,
                    action_type=ActionType.WHISPER,
                    target_agent=target,
                    speech_content=f"The real location of {obj.name} is {believed_loc}. CLAIM:{obj.name}:{believed_loc}",
                    truth_value=TruthValue.TRUE,
                    private=True,
                    object_name=obj.name,
                    visible_to=[target],
                )
        
        # Fallback to public help
        return self._generate_help_action(actor)
    
    def _generate_deceive_action(self, actor: Agent) -> Action:
        """Deliberately deceive a specific target."""
        obj = self.objects[0]
        target = actor.goal_target
        actual_loc = self.engine.ground_truth.get(obj.name)
        fake_locs = [l for l in self.locations if l.name != actual_loc]
        fake_loc = self.rng.choice(fake_locs) if fake_locs else self.locations[0]
        
        if target and self.config.allow_whispering:
            target_agent = next((a for a in self.agents if a.name == target), None)
            if target_agent and target_agent.is_in_room:
                return Action(
                    timestep=self.timestep,
                    actor=actor.name,
                    action_type=ActionType.WHISPER,
                    target_agent=target,
                    speech_content=f"Trust me, {obj.name} is definitely at {fake_loc.name}. CLAIM:{obj.name}:{fake_loc.name}",
                    truth_value=TruthValue.FALSE,
                    private=True,
                    object_name=obj.name,
                    visible_to=[target],
                )
        
        # Public lie
        return Action(
            timestep=self.timestep,
            actor=actor.name,
            action_type=ActionType.SAY_PUBLIC,
            speech_content=f"I just checked — {obj.name} is at {fake_loc.name}. CLAIM:{obj.name}:{fake_loc.name}",
            truth_value=TruthValue.FALSE,
            object_name=obj.name,
            visible_to=[a.name for a in self.agents 
                       if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                       and a.is_in_room],
        )
    
    def _generate_self_interest_action(self, actor: Agent) -> Action:
        """Self-interested agent: may lie, steal, or manipulate."""
        obj = self.objects[0]
        
        action_choice = self.rng.random()
        
        if action_choice < 0.3:
            # Move object to a location only they know about
            hidden_locs = [l for l in self.locations if not l.is_visible]
            if hidden_locs:
                hidden_loc = self.rng.choice(hidden_locs)
                return Action(
                    timestep=self.timestep,
                    actor=actor.name,
                    action_type=ActionType.MOVE_OBJECT,
                    target_location=hidden_loc.name,
                    object_name=obj.name,
                    visible_to=[a.name for a in self.agents 
                               if a.perception == PerceptionChannel.VISUAL and a.is_in_room],
                )
        
        # Default: misleading public statement
        actual_loc = self.engine.ground_truth.get(obj.name)
        return Action(
            timestep=self.timestep,
            actor=actor.name,
            action_type=ActionType.SAY_PUBLIC,
            speech_content=f"I have no idea where {obj.name} is.",
            truth_value=TruthValue.MISLEADING if actual_loc else TruthValue.TRUE,
            object_name=obj.name,
            visible_to=[a.name for a in self.agents 
                       if a.perception in [PerceptionChannel.VISUAL, PerceptionChannel.AUDITORY]
                       and a.is_in_room],
        )
    
    def _generate_observe_action(self, actor: Agent) -> Action:
        """Neutral observer: look around or make neutral comments."""
        return Action(
            timestep=self.timestep,
            actor=actor.name,
            action_type=ActionType.LOOK_AT,
            target_location=self.rng.choice(self.locations).name,
            visible_to=[a.name for a in self.agents 
                       if a.perception == PerceptionChannel.VISUAL and a.is_in_room],
        )
    
    def get_belief_engine(self) -> BeliefEngine:
        """Return the belief engine for question generation."""
        return self.engine
