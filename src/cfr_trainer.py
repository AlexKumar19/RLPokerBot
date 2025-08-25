"""CFR Trainer for Leduc Hold'em.

Implements Counterfactual Regret Minimization to learn optimal poker strategy.
"""

from typing import Dict, List, Tuple
import random
from collections import defaultdict
import numpy as np
import pickle
import os
from datetime import datetime

from game_state import GameState
from information_set import Action


class CFRTrainer:
    """Counterfactual Regret Minimization trainer."""
    
    def __init__(self):
        # Regret tracking: info_set -> action -> cumulative regret
        self.regret_sum: Dict[str, Dict[Action, float]] = defaultdict(lambda: defaultdict(float))
        
        # Strategy tracking: info_set -> action -> cumulative strategy weight
        self.strategy_sum: Dict[str, Dict[Action, float]] = defaultdict(lambda: defaultdict(float))
        
        # Current iteration count
        self.iterations = 0
    
    def get_strategy(self, info_set: str, valid_actions: List[Action]) -> Dict[Action, float]:
        """Get current strategy for information set using regret matching.
        
        Args:
            info_set: Information set key
            valid_actions: List of valid actions from this state
            
        Returns:
            Dictionary mapping actions to probabilities
        """
        strategy = {}
        regrets = self.regret_sum[info_set]
        
        # Calculate positive regrets
        positive_regret_sum = 0.0
        for action in valid_actions:
            positive_regret_sum += max(0.0, regrets[action])
        
        # Create strategy based on positive regrets
        for action in valid_actions:
            if positive_regret_sum > 0:
                # Probability proportional to positive regret
                strategy[action] = max(0.0, regrets[action]) / positive_regret_sum
            else:
                # No positive regrets - uniform strategy
                strategy[action] = 1.0 / len(valid_actions)
        
        return strategy
    
    def get_average_strategy(self, info_set: str, valid_actions: List[Action]) -> Dict[Action, float]:
        """Get average strategy over all iterations.
        
        This converges to the Nash equilibrium strategy.
        """
        strategy = {}
        strategy_sums = self.strategy_sum[info_set]
        
        # Calculate total strategy weight
        total_weight = sum(strategy_sums[action] for action in valid_actions)
        
        # Normalize to get probabilities
        for action in valid_actions:
            if total_weight > 0:
                strategy[action] = strategy_sums[action] / total_weight
            else:
                # No data yet - uniform strategy
                strategy[action] = 1.0 / len(valid_actions)
        
        return strategy
    
    def cfr(self, game_state: GameState, player: int, reach_prob_0: float, reach_prob_1: float) -> float:
        """Counterfactual Regret Minimization recursive algorithm.
        
        Args:
            game_state: Current game state
            player: Player whose regrets we're updating (0 or 1)
            reach_prob_0: Probability player 0 reaches this state
            reach_prob_1: Probability player 1 reaches this state
            
        Returns:
            Expected utility for the player at this state
        """
        # Base case: terminal state
        if game_state.is_terminal:
            return game_state.get_payoff(player)
        
        # Get information set for current player
        current_player = game_state.current_player
        info_set = game_state.get_information_set_key(current_player)
        valid_actions = game_state.get_valid_actions()
        
        # Get current strategy for this information set
        strategy = self.get_strategy(info_set, valid_actions)
        
        # Calculate utilities for each action
        action_utilities = {}
        expected_utility = 0.0
        
        for action in valid_actions:
            # Calculate new reach probabilities after this action
            if current_player == 0:
                new_reach_prob_0 = reach_prob_0 * strategy[action]
                new_reach_prob_1 = reach_prob_1
            else:
                new_reach_prob_0 = reach_prob_0
                new_reach_prob_1 = reach_prob_1 * strategy[action]
            
            # Recursively get utility from resulting state
            new_state = game_state.perform_action(action)
            action_utilities[action] = self.cfr(new_state, player, new_reach_prob_0, new_reach_prob_1)
            
            # Add to expected utility
            expected_utility += strategy[action] * action_utilities[action]
        
        # Update regrets if this is the player we're updating
        if current_player == player:
            # Calculate counterfactual reach probability (opponent's contribution)
            cf_reach_prob = reach_prob_1 if player == 0 else reach_prob_0
            
            for action in valid_actions:
                # Regret = what I could have gotten - what I expect to get
                regret = action_utilities[action] - expected_utility
                self.regret_sum[info_set][action] += cf_reach_prob * regret
                
                # Update strategy sum (for average strategy calculation)
                my_reach_prob = reach_prob_0 if player == 0 else reach_prob_1
                self.strategy_sum[info_set][action] += my_reach_prob * strategy[action]
        
        return expected_utility
    
    def train(self, iterations: int = 10000):
        """Train the CFR algorithm.
        
        Args:
            iterations: Number of training iterations
        """
        print(f"Training CFR for {iterations:,} iterations...")
        
        for i in range(iterations):
            # Create new game
            game = GameState()
            
            # Update regrets for player 0 (player 1 follows current strategy)
            self.cfr(game, player=0, reach_prob_0=1.0, reach_prob_1=1.0)
            
            # Create new game  
            game = GameState()
            
            # Update regrets for player 1 (player 0 follows current strategy)
            self.cfr(game, player=1, reach_prob_0=1.0, reach_prob_1=1.0)
            
            self.iterations += 1
            
            # Print progress with percentage
            if (i + 1) % 5000 == 0:
                progress = ((i + 1) / iterations) * 100
                print(f"Progress: {i + 1:,}/{iterations:,} ({progress:.1f}%)")
        
        print(f"Training complete! Total iterations: {self.iterations:,}")
    
    def get_strategy_for_play(self, info_set: str, valid_actions: List[Action]) -> Action:
        """Get action to take using average strategy (for actual play).
        
        Args:
            info_set: Information set key
            valid_actions: Valid actions from this state
            
        Returns:
            Action to take
        """
        avg_strategy = self.get_average_strategy(info_set, valid_actions)
        
        # Sample action based on probabilities
        actions = list(avg_strategy.keys())
        probabilities = list(avg_strategy.values())
        
        return np.random.choice(actions, p=probabilities)
    
    def save_strategy(self, filename: str = None):
        """Save the trained strategy to a file.
        
        Args:
            filename: Optional filename. If None, generates timestamp-based name.
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"strategy_{timestamp}_{self.iterations}iter.pkl"
        
        # Create strategies directory if it doesn't exist
        os.makedirs("strategies", exist_ok=True)
        filepath = os.path.join("strategies", filename)
        
        # Prepare data to save
        save_data = {
            'regret_sum': dict(self.regret_sum),
            'strategy_sum': dict(self.strategy_sum),
            'iterations': self.iterations,
            'timestamp': datetime.now().isoformat()
        }
        
        # Convert defaultdict to regular dict for pickle
        for info_set in save_data['regret_sum']:
            save_data['regret_sum'][info_set] = dict(save_data['regret_sum'][info_set])
        for info_set in save_data['strategy_sum']:
            save_data['strategy_sum'][info_set] = dict(save_data['strategy_sum'][info_set])
        
        # Save to file
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"Strategy saved to: {filepath}")
        return filepath
    
    def load_strategy(self, filepath: str):
        """Load a previously trained strategy.
        
        Args:
            filepath: Path to the saved strategy file
        """
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        # Restore data structures
        self.regret_sum = defaultdict(lambda: defaultdict(float))
        self.strategy_sum = defaultdict(lambda: defaultdict(float))
        
        for info_set, actions in save_data['regret_sum'].items():
            for action_str, regret in actions.items():
                action = Action(action_str)  # Convert string back to Action enum
                self.regret_sum[info_set][action] = regret
        
        for info_set, actions in save_data['strategy_sum'].items():
            for action_str, strategy in actions.items():
                action = Action(action_str)
                self.strategy_sum[info_set][action] = strategy
        
        self.iterations = save_data['iterations']
        
        print(f"Strategy loaded from: {filepath}")
        print(f"Loaded {self.iterations} iterations of training")
    
    def print_strategy(self, max_info_sets: int = 20):
        """Print learned strategies for debugging."""
        print("\n=== Learned Strategies (Average) ===")
        
        count = 0
        for info_set in sorted(self.strategy_sum.keys()):
            if count >= max_info_sets:
                break
                
            print(f"\nInfo Set: {info_set}")
            
            # Get all actions that have been tried
            actions = list(self.strategy_sum[info_set].keys())
            if not actions:
                continue
                
            avg_strategy = self.get_average_strategy(info_set, actions)
            
            for action, prob in avg_strategy.items():
                print(f"  {action.value}: {prob:.3f}")
            
            count += 1


# Train and save strategy
if __name__ == "__main__":
    print("🎯 Training Leduc Hold'em CFR Bot")
    print("=" * 50)
    
    # Create trainer
    trainer = CFRTrainer()
    
    # Train for a substantial number of iterations
    iterations = 100000
    print(f"Training for {iterations:,} iterations...")
    trainer.train(iterations=iterations)
    
    # Save the trained strategy
    filepath = trainer.save_strategy()
    
    # Print some key strategies
    print("\n🧠 Key Learned Strategies:")
    trainer.print_strategy(max_info_sets=15)
    
    print(f"\n✅ Training complete!")
    print(f"📁 Strategy saved to: {filepath}")
    print(f"🔢 Total iterations: {trainer.iterations:,}")
