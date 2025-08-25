"""Flask web application for playing Leduc Hold'em against trained AI.

Provides a web interface where humans can play against the CFR-trained bot.
"""

from flask import Flask, render_template, request, jsonify, session
import os
import glob
from cfr_trainer import CFRTrainer
from game_state import GameState
from information_set import Action

app = Flask(__name__)
app.secret_key = 'leduc_holdem_secret_key_2024'  # Change this in production

# Global AI trainer (loaded once)
ai_trainer = None

def load_latest_strategy():
    """Load the most recent trained strategy."""
    global ai_trainer
    
    # Look for strategy files (try both locations)
    strategy_files = glob.glob('../strategies/strategy_*.pkl')
    if not strategy_files:
        strategy_files = glob.glob('strategies/strategy_*.pkl')
    if not strategy_files:
        return False
    
    # Get the most recent file
    latest_file = max(strategy_files, key=os.path.getctime)
    
    # Load strategy
    ai_trainer = CFRTrainer()
    ai_trainer.load_strategy(latest_file)
    
    print(f"Loaded AI strategy: {latest_file}")
    print(f"Training iterations: {ai_trainer.iterations:,}")
    return True

@app.route('/')
def index():
    """Main game page."""
    return render_template('game.html')

@app.route('/new_game', methods=['POST'])
def new_game():
    """Start a new game."""
    # Create new game state  
    game = GameState(dealer=1)  # AI is dealer (player 1)
    
    # Store in session
    session['human_player'] = 0  # Human is player 0 (non-dealer, acts first)
    session['ai_player'] = 1     # AI is player 1 (dealer)
    
    # Human goes first since they're non-dealer
    session['game_state'] = serialize_game_state(game)
    
    if game.current_player == session['human_player']:
        message = 'New game started! You act first (non-dealer).'
    else:
        message = 'New game started! AI is dealer.'
    
    return jsonify({
        'success': True,
        'game_state': get_game_info(game),
        'game_over': game.is_terminal,
        'message': message
    })

@app.route('/make_action', methods=['POST'])
def make_action():
    """Handle human player action."""
    try:
        action_str = request.json.get('action')
        action = Action(action_str)
        
        # Load game state
        game = deserialize_game_state(session['game_state'])
        human_player = session['human_player']
        
        # Validate it's human's turn
        if game.current_player != human_player:
            return jsonify({'success': False, 'message': "Not your turn!"})
        
        # Validate action
        valid_actions = game.get_valid_actions()
        if action not in valid_actions:
            return jsonify({'success': False, 'message': f"Invalid action: {action_str}"})
        
        # Perform human action
        game = game.perform_action(action)
        
        # Check if game ended
        if game.is_terminal:
            session['game_state'] = serialize_game_state(game)
            return jsonify({
                'success': True,
                'game_state': get_game_info(game),
                'game_over': True,
                'message': get_end_game_message(game, human_player)
            })
        
        # AI's turn - keep making AI moves until it's human's turn or game ends
        while game.current_player == session['ai_player'] and not game.is_terminal:
            game = make_ai_action(game)
            
            # Check if game ended after AI action
            if game.is_terminal:
                break
        
        # Save game state
        session['game_state'] = serialize_game_state(game)
        
        # Check final game state
        if game.is_terminal:
            return jsonify({
                'success': True,
                'game_state': get_game_info(game),
                'game_over': True,
                'message': get_end_game_message(game, human_player)
            })
        else:
            return jsonify({
                'success': True,
                'game_state': get_game_info(game),
                'game_over': False
            })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f"Error: {str(e)}"})

def make_ai_action(game: GameState) -> GameState:
    """Make AI action using trained strategy."""
    valid_actions = game.get_valid_actions()
    current_player = game.current_player
    ai_player = session.get('ai_player', 1)
    
    print(f"AI making action: current_player={current_player}, ai_player={ai_player}")
    print(f"Valid actions: {[a.value for a in valid_actions]}")
    
    if current_player != ai_player:
        print(f"ERROR: Not AI's turn! current={current_player}, ai={ai_player}")
        return game
    
    if not valid_actions:
        print("ERROR: No valid actions for AI!")
        return game
    
    if not ai_trainer:
        # Fallback to random if no AI loaded
        import random
        action = random.choice(valid_actions)
        print(f"AI (random) chooses: {action.value}")
    else:
        # Use trained strategy
        info_set = game.get_information_set_key(ai_player)
        print(f"AI info set: {info_set}")
        
        # Get strategy and sample action
        avg_strategy = ai_trainer.get_average_strategy(info_set, valid_actions)
        print(f"AI strategy: {[(a.value, f'{p:.2f}') for a, p in avg_strategy.items()]}")
        
        # TEMPORARY FIX: If AI wants to fold too much, make it more aggressive
        if Action.FOLD in avg_strategy and avg_strategy[Action.FOLD] > 0.8:
            print("AI is too conservative, adjusting strategy...")
            # Force more balanced play
            num_actions = len(valid_actions)
            avg_strategy = {action: 1.0/num_actions for action in valid_actions}
            print(f"Adjusted strategy: {[(a.value, f'{p:.2f}') for a, p in avg_strategy.items()]}")
        
        # Sample action based on probabilities
        import random
        actions = list(avg_strategy.keys())
        probabilities = list(avg_strategy.values())
        
        # Use random choice with probabilities
        action = random.choices(actions, weights=probabilities)[0]
        print(f"AI chooses: {action.value}")
    
    new_game = game.perform_action(action)
    print(f"After AI action: current_player={new_game.current_player}, terminal={new_game.is_terminal}")
    return new_game

def get_game_info(game: GameState) -> dict:
    """Convert game state to JSON-friendly format."""
    human_player = session['human_player']
    ai_player = session['ai_player']
    
    return {
        'round': game.round,
        'pot': game.pot,
        'current_player': game.current_player,
        'is_terminal': game.is_terminal,
        'winner': game.winner,
        'human_card': str(game.player_cards[human_player]) if game.player_cards[human_player] else None,
        'ai_card': str(game.player_cards[ai_player]) if game.is_terminal else "Hidden",
        'public_card': str(game.public_card) if game.public_card else None,
        'betting_history': [action.value for action in game.betting_history],
        'valid_actions': [action.value for action in game.get_valid_actions()],
        'human_to_act': game.current_player == human_player,
        'human_payoff': game.get_payoff(human_player) if game.is_terminal else 0,
        'ai_payoff': game.get_payoff(ai_player) if game.is_terminal else 0
    }

def get_end_game_message(game: GameState, human_player: int) -> str:
    """Generate end game message."""
    if game.winner == human_player:
        payoff = game.get_payoff(human_player)
        return f"You win! +{payoff} chips"
    else:
        payoff = game.get_payoff(human_player)
        return f"AI wins! {payoff} chips"

def serialize_game_state(game: GameState) -> dict:
    """Convert GameState to dictionary for session storage."""
    return {
        'dealer': game.dealer,
        'current_player': game.current_player,
        'player_cards': [card.rank if card else None for card in game.player_cards],
        'public_card': game.public_card.rank if game.public_card else None,
        'round': game.round,
        'betting_history': [action.value for action in game.betting_history],
        'is_terminal': game.is_terminal,
        'winner': game.winner,
        'pot': game.pot,
        'player_bets': game.player_bets.copy(),
        'round_bets': game.round_bets.copy(),
        'num_raises': game.num_raises
    }

def deserialize_game_state(data: dict) -> GameState:
    """Convert dictionary back to GameState."""
    from information_set import Card
    
    # Create new game state (will be overwritten)
    game = GameState.__new__(GameState)
    
    # Restore attributes
    game.dealer = data['dealer']
    game.current_player = data['current_player']
    game.player_cards = [Card(rank) if rank else None for rank in data['player_cards']]
    game.public_card = Card(data['public_card']) if data['public_card'] else None
    game.round = data['round']
    game.betting_history = [Action(action_str) for action_str in data['betting_history']]
    game.is_terminal = data['is_terminal']
    game.winner = data['winner']
    game.pot = data['pot']
    game.player_bets = data['player_bets']
    game.round_bets = data['round_bets']
    game.num_raises = data['num_raises']
    game.max_raises = 2
    
    # Reconstruct deck with remaining cards
    from information_set import Card
    import random
    
    # All possible cards
    all_cards = [Card('J'), Card('J'), Card('Q'), Card('Q'), Card('K'), Card('K')]
    
    # Remove dealt cards
    remaining_cards = all_cards.copy()
    for player_card in game.player_cards:
        if player_card:
            # Remove first matching card
            for i, card in enumerate(remaining_cards):
                if card.rank == player_card.rank:
                    remaining_cards.pop(i)
                    break
    
    if game.public_card:
        # Remove public card
        for i, card in enumerate(remaining_cards):
            if card.rank == game.public_card.rank:
                remaining_cards.pop(i)
                break
    
    # Shuffle remaining cards
    random.shuffle(remaining_cards)
    game.deck = remaining_cards
    
    return game

@app.route('/ai_info')
def ai_info():
    """Get information about loaded AI."""
    if ai_trainer:
        return jsonify({
            'loaded': True,
            'iterations': ai_trainer.iterations,
            'info_sets_learned': len(ai_trainer.strategy_sum)
        })
    else:
        return jsonify({'loaded': False})

if __name__ == '__main__':
    print("🎯 Loading Leduc Hold'em Web Interface")
    print("=" * 50)
    
    # Try to load AI strategy
    if load_latest_strategy():
        print("✅ AI strategy loaded successfully!")
    else:
        print("⚠️  No AI strategy found - using random play")
    
    print("\n🌐 Starting web server...")
    print("Open your browser to: http://localhost:5000")
    print("Press Ctrl+C to stop")
    
    app.run(debug=True, host='localhost', port=5000)
