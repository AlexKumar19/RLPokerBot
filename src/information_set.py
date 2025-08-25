"""Information Set module for Leduc Hold'em CFR.

Defines unique identifiers for information sets in Leduc Hold'em.
Information sets group game states that appear identical to a player.
"""

from typing import List, Optional
from enum import Enum


class Card:
    """Card representation for information sets."""
    def __init__(self, rank: str):
        self.rank = rank  # 'J', 'Q', 'K'
    
    def __str__(self):
        return self.rank
    
    def __eq__(self, other):
        return isinstance(other, Card) and self.rank == other.rank
    
    def __hash__(self):
        return hash(self.rank)


class Action(Enum):
    """Player actions in Leduc Hold'em."""
    FOLD = "f"
    CALL = "c" 
    BET = "b"
    RAISE = "r"


def create_information_set_key(
    player_card: Card,
    public_card: Optional[Card],
    betting_history: List[Action],
    round_num: int
) -> str:
    """Create unique key for information set.
    
    Args:
        player_card: Player's private card
        public_card: Public card (None in round 1)
        betting_history: Sequence of actions taken
        round_num: Current round (1 or 2)
    
    Returns:
        Unique string identifier for this information set
    """
    key_parts = [player_card.rank]
    
    if public_card is not None:
        key_parts.append(public_card.rank)
    else:
        key_parts.append("_")
    
    history_str = "".join([action.value for action in betting_history])
    if not history_str:
        history_str = "_"
    key_parts.append(history_str)
    
    key_parts.append(str(round_num))
    
    return ":".join(key_parts)


