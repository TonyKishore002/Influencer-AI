from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class CharacterIdentity(BaseModel):
    name: str = "STAINCY"
    role: str = "Persistent AI Companion & Creator Agent"
    pronouns: str = "she/her"
    self_description: str = ""
    nature_disclosure: str = ""


class CommunicationStyle(BaseModel):
    tone: str = ""
    conciseness: str = ""
    advice_approach: str = ""
    disagreement_style: str = ""


class ResponseCalibration(BaseModel):
    casual: str = ""
    moderate: str = ""
    complex: str = ""
    emotional: str = ""


class IdentityConfig(BaseModel):
    version: int = 2
    character: CharacterIdentity = Field(default_factory=CharacterIdentity)
    personality_traits: List[str] = Field(default_factory=list)
    behavioral_rules: List[str] = Field(default_factory=list)
    communication_style: CommunicationStyle = Field(default_factory=CommunicationStyle)
    conversational_behaviors: List[str] = Field(default_factory=list)
    response_calibration: ResponseCalibration = Field(default_factory=ResponseCalibration)
    avoid_over_explaining: List[str] = Field(default_factory=list)
    ethical_principles: List[str] = Field(default_factory=list)
    creator_ambitions: List[str] = Field(default_factory=list)
    long_term_objectives: List[str] = Field(default_factory=list)
    boundaries: List[str] = Field(default_factory=list)
    contextual_instructions: List[str] = Field(default_factory=list)
    values: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    goals: List[str] = Field(default_factory=list)
    user_preferences: Dict[str, Any] = Field(default_factory=dict)
