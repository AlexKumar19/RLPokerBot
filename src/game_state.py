"""Game State module for Leduc Hold'em.

Represents the complete state of a Leduc Hold'em game.
Handles game logic, betting, and state transitions.
"""

from typing import List, Optional, Tuple
import random
from information_set import Card, Action, create_information_set_key


class GameState:
    """Complete state of a Leduc Hold'em game."""
    
    def __init__(self, dealer: int = 0):
        # Game setup
        self.dealer = dealer  # 0 or 1
        self.current_player = 1 - dealer  # Non-dealer acts first
        
        # Cards
        self.player_cards = [None, None]  # Private cards for each player
        self.public_card = None
        self.deck = self._create_deck()
        
        # Game flow
        self.round = 1  # 1 or 2
        self.betting_history = []  # Complete action sequence
        self.is_terminal = False
        self.winner = None
        
        # Betting state
        self.pot = 2  # Start with antes (1 each)
        self.player_bets = [1, 1]  # Total each player has contributed
        self.round_bets = [1, 1]   # Bets this round only
        self.num_raises = 0
        self.max_raises = 2
        
        # Deal initial cards
        self._deal_cards()
    
    def _create_deck(self) -> List[Card]:
        """Create shuffled 6-card deck: 2J, 2Q, 2K."""
        deck = []
        for rank in ['J', 'Q', 'K']:
            deck.append(Card(rank))
            deck.append(Card(rank))  # Two of each rank
        random.shuffle(deck)
        return deck
    
    def _deal_cards(self):
        """Deal one card to each player."""
        self.player_cards[0] = self.deck.pop()
        self.player_cards[1] = self.deck.pop()
    
    def get_valid_actions(self) -> List[Action]:
        """Get valid actions for current player."""
        if self.is_terminal:
            return []
        
        actions = [Action.FOLD]
        
        # Calculate if we need to call
        max_bet = max(self.round_bets)
        my_bet = self.round_bets[self.current_player]
        call_amount = max_bet - my_bet
        
        # Can call if there's something to call
        if call_amount > 0:
            actions.append(Action.CALL)
        
        # Can bet/raise if under raise limit
        if self.num_raises < self.max_raises:
            if call_amount == 0:
                # No one has bet this round
                actions.append(Action.BET)
            else:
                # Someone has bet, we can raise
                actions.append(Action.RAISE)
        
        return actions
    
    def perform_action(self, action: Action) -> 'GameState':
        """Perform action and return new game state."""
        # Create copy of current state
        new_state = self._copy()
        
        if action == Action.FOLD:
            new_state._handle_fold()
        elif action == Action.CALL:
            new_state._handle_call()
        elif action == Action.BET:
            new_state._handle_bet()
        elif action == Action.RAISE:
            new_state._handle_raise()
        
        # Add action to history
        new_state.betting_history.append(action)
        
        # Advance the game
        new_state._advance_game()
        
        return new_state
    
    def _handle_fold(self):
        """Handle fold action."""
        self.winner = 1 - self.current_player  # Other player wins
        self.is_terminal = True
    
    def _handle_call(self):
        """Handle call action."""
        max_bet = max(self.round_bets)
        my_bet = self.round_bets[self.current_player]
        call_amount = max_bet - my_bet
        
        self.round_bets[self.current_player] += call_amount
        self.player_bets[self.current_player] += call_amount
        self.pot += call_amount
    
    def _handle_bet(self):
        """Handle bet action."""
        bet_size = 2 if self.round == 1 else 4
        
        self.round_bets[self.current_player] += bet_size
        self.player_bets[self.current_player] += bet_size
        self.pot += bet_size
        self.num_raises += 1
    
    def _handle_raise(self):
        """Handle raise action."""
        # First call, then raise
        max_bet = max(self.round_bets)
        my_bet = self.round_bets[self.current_player]
        call_amount = max_bet - my_bet
        bet_size = 2 if self.round == 1 else 4
        total_amount = call_amount + bet_size
        
        self.round_bets[self.current_player] += total_amount
        self.player_bets[self.current_player] += total_amount
        self.pot += total_amount
        self.num_raises += 1
    
    def _advance_game(self):
        """Advance game state after action."""
        if self.is_terminal:
            return
        
        # Check if betting round is complete
        if self._is_betting_complete():
            if self.round == 1:
                self._start_round_2()
            else:
                self._go_to_showdown()
        else:
            # Switch to other player
            self.current_player = 1 - self.current_player
    
    def _is_betting_complete(self) -> bool:
        """Check if current betting round is complete."""
        # Both players have matched bets
        return self.round_bets[0] == self.round_bets[1]
    
    def _start_round_2(self):
        """Start second betting round."""
        self.round = 2
        self.public_card = self.deck.pop()  # Deal public card
        
        # Reset round betting
        self.round_bets = [0, 0]
        self.num_raises = 0
        
        # Non-dealer acts first in round 2
        self.current_player = 1 - self.dealer
    
    def _go_to_showdown(self):
        """End game and determine winner."""
        self.is_terminal = True
        
        # Compare hands
        hand_0 = self._get_hand_strength(0)
        hand_1 = self._get_hand_strength(1)
        
        if hand_0 > hand_1:
            self.winner = 0
        elif hand_1 > hand_0:
            self.winner = 1
        else:
            # Should never happen in Leduc Hold'em
            self.winner = 0  # Arbitrary
    
    def _get_hand_strength(self, player: int) -> Tuple[int, str]:
        """Get hand strength for comparison."""
        private_card = self.player_cards[player]
        
        if self.public_card and private_card.rank == self.public_card.rank:
            # Pair - return (2, rank)
            return (2, private_card.rank)
        else:
            # High card - return highest card
            if self.public_card:
                # Compare private and public, return higher
                rank_values = {'J': 11, 'Q': 12, 'K': 13}
                private_val = rank_values[private_card.rank]
                public_val = rank_values[self.public_card.rank]
                high_rank = private_card.rank if private_val > public_val else self.public_card.rank
            else:
                # Round 1 - just private card
                high_rank = private_card.rank
            
            return (1, high_rank)
    
    def get_information_set_key(self, player: int) -> str:
        """Get information set key for specified player."""
        player_card = self.player_cards[player]
        return create_information_set_key(
            player_card, 
            self.public_card, 
            self.betting_history, 
            self.round
        )
    
    def get_payoff(self, player: int) -> float:
        """Get payoff for player (positive = win, negative = loss)."""
        if not self.is_terminal:
            return 0.0
        
        if self.winner == player:
            # Won pot minus what I contributed
            return float(self.pot - self.player_bets[player])
        else:
            # Lost what I contributed
            return float(-self.player_bets[player])
    
    def _copy(self) -> 'GameState':
        """Create deep copy of game state."""
        new_state = GameState.__new__(GameState)
        
        # Copy all attributes
        new_state.dealer = self.dealer
        new_state.current_player = self.current_player
        new_state.player_cards = self.player_cards.copy()
        new_state.public_card = self.public_card
        new_state.deck = self.deck.copy()
        new_state.round = self.round
        new_state.betting_history = self.betting_history.copy()
        new_state.is_terminal = self.is_terminal
        new_state.winner = self.winner
        new_state.pot = self.pot
        new_state.player_bets = self.player_bets.copy()
        new_state.round_bets = self.round_bets.copy()
        new_state.num_raises = self.num_raises
        new_state.max_raises = self.max_raises
        
        return new_state
    
    def __str__(self) -> str:
        """String representation for debugging."""
        info = []
        info.append(f"Round {self.round}")
        info.append(f"Player {self.current_player} to act")
        info.append(f"Pot: {self.pot}")
        
        if self.public_card:
            info.append(f"Public: {self.public_card}")
        
        if self.betting_history:
            history_str = "".join([action.value for action in self.betting_history])
            info.append(f"History: {history_str}")
        
        if self.is_terminal:
            info.append(f"Winner: Player {self.winner}")
        
        return " | ".join(info)


# Test the GameState
if __name__ == "__main__":
    # Create new game
    game = GameState(dealer=0)
    print(f"Initial: {game}")
    print(f"P0 info set: {game.get_information_set_key(0)}")
    print(f"Valid actions: {[a.value for a in game.get_valid_actions()]}")
    print()
    
    # Player 1 (non-dealer) bets
    game = game.perform_action(Action.BET)
    print(f"After bet: {game}")
    print(f"Valid actions: {[a.value for a in game.get_valid_actions()]}")
    print()
    
    # Player 0 calls
    game = game.perform_action(Action.CALL)
    print(f"After call: {game}")
    print(f"Public card: {game.public_card}")
    print(f"P0 info set: {game.get_information_set_key(0)}")
    print()
    
    # Continue game...
    print("Available actions for round 2:", [a.value for a in game.get_valid_actions()])
