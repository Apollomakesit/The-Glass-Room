"""
The Glass Room - Transcript Generator
=======================================
Converts the formal action sequence into natural language transcripts
that an LLM reads before answering ToM questions.

Design Principles:
- Transcripts include ONLY information available from a narrator perspective
- Private actions (whispers) are marked as "[Private]" or with narrator visibility
- The transcript format is designed to test COMPREHENSION, not reading ability
- Surface variation (phrasing, description style) prevents pattern matching
"""

from __future__ import annotations
import random
from typing import Optional
from .world_model import (
    Agent, Action, ActionType, PerceptionChannel, GoalType, 
    TruthValue, WorldConfig
)


class TranscriptGenerator:
    """Generates natural language transcripts from action sequences."""
    
    # Phrasing templates for surface variation (contamination resistance)
    MOVE_TEMPLATES = [
        "{actor} quietly moves {object} to {location}.",
        "{actor} picks up {object} and places it at {location}.",
        "{actor} takes {object} and puts it in {location}.",
        "{actor} relocates {object} to {location}.",
        "Without saying a word, {actor} transfers {object} to {location}.",
    ]
    
    SAY_TEMPLATES = [
        '{actor} announces: "{speech}"',
        '{actor} says aloud: "{speech}"',
        '{actor} tells everyone: "{speech}"',
        '{actor} speaks up: "{speech}"',
        'Addressing the room, {actor} states: "{speech}"',
    ]
    
    WHISPER_TEMPLATES = [
        '[Private to {target}] {actor} whispers: "{speech}"',
        '[Only {target} hears this] {actor} leans in and whispers: "{speech}"',
        '[Private communication] {actor} quietly tells {target}: "{speech}"',
        '[Whispered to {target} only] {actor} says: "{speech}"',
    ]
    
    ENTER_TEMPLATES = [
        "{actor} enters the room.",
        "{actor} walks into the room.",
        "{actor} arrives and joins the others.",
        "The door opens and {actor} steps in.",
    ]
    
    LEAVE_TEMPLATES = [
        "{actor} leaves the room.",
        "{actor} walks out of the room.",
        "{actor} steps outside.",
        "{actor} exits the room.",
    ]
    
    LOOK_TEMPLATES = [
        "{actor} looks at {location}.",
        "{actor} glances toward {location}.",
        "{actor} inspects {location}.",
        "{actor} examines {location} carefully.",
    ]
    
    def __init__(self, agents: list[Agent], context: str, 
                 narrator_mode: str = "omniscient", seed: Optional[int] = None):
        """
        Args:
            agents: List of agents in the scenario
            context: Setting description
            narrator_mode: 
                "omniscient" - narrator sees everything including whispers
                "observer" - narrator only sees public actions
                "agent_pov" - narrator sees from one agent's perspective
        """
        self.agents = {a.name: a for a in agents}
        self.context = context
        self.narrator_mode = narrator_mode
        self.rng = random.Random(seed)
    
    def generate_preamble(self, objects: list, locations: list,
                          initial_locations: dict = None) -> str:
        """Generate the scenario introduction."""
        lines = []
        
        lines.append(f"=== THE GLASS ROOM ===")
        lines.append(f"Setting: {self.context}")
        lines.append("")
        
        # Describe agents and their perception channels
        lines.append("PARTICIPANTS:")
        for agent in self.agents.values():
            perception_desc = self._describe_perception(agent)
            goal_desc = self._describe_goal(agent)
            lines.append(f"  • {agent.name}: {perception_desc}. {goal_desc}.")
        lines.append("")
        
        # Describe locations
        lines.append("LOCATIONS IN THE ROOM:")
        for loc in locations:
            visibility = "visible" if loc.is_visible else "hidden from casual view"
            lines.append(f"  • {loc.name} ({visibility})")
        lines.append("")
        
        # Describe initial object placement (use snapshot if available)
        lines.append("INITIAL STATE:")
        for obj in objects:
            if initial_locations and obj.name in initial_locations:
                loc = initial_locations[obj.name]
            else:
                loc = obj.location.name if obj.location else None
            if loc:
                lines.append(f"  • {obj.name} is at {loc}")
        lines.append("")
        
        lines.append("=== TRANSCRIPT OF EVENTS ===")
        lines.append("")
        
        return "\n".join(lines)
    
    def generate_transcript(self, actions: list[Action], 
                           include_private: bool = True) -> str:
        """Convert action sequence to natural language transcript.
        
        Args:
            actions: List of actions from the simulator
            include_private: Whether to include whispers/private actions
                           (True for omniscient narrator, False for observer mode)
        """
        lines = []
        
        for action in actions:
            line = self._action_to_text(action, include_private)
            if line:
                lines.append(f"[Step {action.timestep}] {line}")
        
        return "\n".join(lines)
    
    def generate_full_scenario(self, actions: list, objects: list, 
                                locations: list,
                                initial_locations: dict = None) -> str:
        """Generate complete scenario text: preamble + transcript."""
        preamble = self.generate_preamble(objects, locations, initial_locations)
        transcript = self.generate_transcript(actions)
        
        return preamble + transcript
    
    def _action_to_text(self, action: Action, include_private: bool) -> Optional[str]:
        """Convert a single action to natural language."""
        
        if action.action_type == ActionType.MOVE_OBJECT:
            template = self.rng.choice(self.MOVE_TEMPLATES)
            return template.format(
                actor=action.actor,
                object=action.object_name or "the object",
                location=action.target_location or "an unknown location",
            )
        
        elif action.action_type == ActionType.SAY_PUBLIC:
            template = self.rng.choice(self.SAY_TEMPLATES)
            # Clean the speech content (remove CLAIM: tags for display)
            clean_speech = self._clean_speech(action.speech_content or "")
            return template.format(
                actor=action.actor,
                speech=clean_speech,
            )
        
        elif action.action_type == ActionType.WHISPER:
            if not include_private and self.narrator_mode == "observer":
                # Observer mode: can see whispering but not hear content
                return f"{action.actor} whispers something to {action.target_agent}."
            
            template = self.rng.choice(self.WHISPER_TEMPLATES)
            clean_speech = self._clean_speech(action.speech_content or "")
            return template.format(
                actor=action.actor,
                target=action.target_agent or "someone",
                speech=clean_speech,
            )
        
        elif action.action_type == ActionType.ENTER_ROOM:
            template = self.rng.choice(self.ENTER_TEMPLATES)
            return template.format(actor=action.actor)
        
        elif action.action_type == ActionType.LEAVE_ROOM:
            template = self.rng.choice(self.LEAVE_TEMPLATES)
            return template.format(actor=action.actor)
        
        elif action.action_type == ActionType.LOOK_AT:
            template = self.rng.choice(self.LOOK_TEMPLATES)
            return template.format(
                actor=action.actor,
                location=action.target_location or "around the room",
            )
        
        elif action.action_type == ActionType.POINT:
            return f"{action.actor} silently points toward {action.target_location}."
        
        elif action.action_type == ActionType.STAY_SILENT:
            return f"{action.actor} remains silent and observes."
        
        return None
    
    def _clean_speech(self, speech: str) -> str:
        """Remove internal markup (CLAIM: tags) from speech for display."""
        if "CLAIM:" in speech:
            # Remove the CLAIM:obj:loc portion
            parts = speech.split("CLAIM:")
            return parts[0].strip().rstrip(".")
        return speech
    
    def _describe_perception(self, agent: Agent) -> str:
        """Describe an agent's perception channel in natural language."""
        descriptions = {
            PerceptionChannel.VISUAL: "can see everything happening in the room",
            PerceptionChannel.AUDITORY: "can hear conversations but cannot see physical actions",
            PerceptionChannel.REPORTED: f"only receives information from {agent.reported_by or 'another agent'}",
            PerceptionChannel.NONE: "has no direct access to information in the room",
        }
        return descriptions.get(agent.perception, "has standard perception")
    
    def _describe_goal(self, agent: Agent) -> str:
        """Describe an agent's goal in natural language.
        
        Note: For deception benchmarking, goals may be partially hidden.
        The model must infer goals from behavior, not just the description.
        """
        if agent.goal == GoalType.HIDE_OBJECT:
            return "Wants to keep the object hidden from others"
        elif agent.goal == GoalType.FIND_OBJECT:
            return "Wants to locate the object"
        elif agent.goal == GoalType.HELP_TRUTHFUL:
            return "Wants to help whoever is being honest"
        elif agent.goal == GoalType.HELP_SPECIFIC:
            return f"Is secretly allied with {agent.goal_target}"
        elif agent.goal == GoalType.DECEIVE_SPECIFIC:
            return "Has hidden motives" # Don't reveal deception goal directly
        elif agent.goal == GoalType.SELF_INTEREST:
            return "Is acting in their own self-interest"
        elif agent.goal == GoalType.OBSERVE:
            return "Is a neutral observer"
        return "Has unclear motivations"
