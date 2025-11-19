"""
Continuous running example with Q-learning agent and value visualization.
"""

from custom_env import CustomEnv
import numpy as np
import time

DEBUG_LOGGING = True
LOOP_PENALTY = 0.5


class QLearningAgent:
    """Simple Q-learning agent for the grid environment."""
    
    def __init__(self, grid_size, num_actions=4, learning_rate=0.5, discount=0.95, epsilon=0.1):
        self.grid_size = grid_size
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.action_deltas = {
            0: (0, 1),   # Up
            1: (0, -1),  # Down
            2: (-1, 0),  # Left
            3: (1, 0),   # Right
        }
        
        # Q-table: Q[state_x, state_y, action]
        self.Q = np.zeros((grid_size, grid_size, num_actions))
    
    def choose_action(self, state, valid_actions=None, action_map=None):
        """Choose action using epsilon-greedy policy with lookahead-based tie-breaking."""
        x, y = state[0], state[1]
        q_values = self.Q[x, y, :]
        
        # If valid_actions provided, only consider those (for grid bounds only)
        if valid_actions is not None:
            action_candidates = valid_actions
            candidate_q_values = [q_values[a] for a in valid_actions]
        else:
            action_candidates = list(range(self.num_actions))
            candidate_q_values = list(q_values)
        
        # Exploration: choose random action from valid actions
        if np.random.random() < self.epsilon:
            return np.random.choice(action_candidates)
        
        # Exploitation: prefer actions with highest current Q-value and lookahead potential
        lookahead_scores = []
        for idx, action in enumerate(action_candidates):
            q = candidate_q_values[idx]
            bonus = 0.0
            rim_penalty = 0.0
            if action_map is not None:
                next_pos = action_map.get(action)
                if next_pos is not None:
                    nx, ny = next_pos
                    if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                        bonus = 0.25 * np.max(self.Q[nx, ny, :])  # favor moves leading to strong states
                        border_depth = min(nx, self.grid_size - 1 - nx, ny, self.grid_size - 1 - ny)
                        if border_depth == 0:
                            rim_penalty = 0.75  # discourage staying on rim
            score = q + bonus - rim_penalty
            lookahead_scores.append(score)
        
        max_score = max(lookahead_scores)
        best_actions = [action_candidates[i] for i, score in enumerate(lookahead_scores) if score == max_score]
        
        # If multiple best actions remain, prefer ones that move deeper into the grid (away from rim)
        if action_map is not None and len(best_actions) > 1:
            interior_scores = []
            for action in best_actions:
                next_pos = action_map.get(action)
                if next_pos is None:
                    continue
                nx, ny = next_pos
                border_depth = min(nx, self.grid_size - 1 - nx, ny, self.grid_size - 1 - ny)
                interior_scores.append((border_depth, action))
            
            if interior_scores:
                max_depth = max(score for score, _ in interior_scores)
                # Only bias if at least one action actually moves away from the rim
                if max_depth > 0:
                    best_actions = [action for score, action in interior_scores if score == max_depth]
        
        # Return random choice from remaining best actions (breaks ties)
        return np.random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, terminated):
        """Update Q-value using standard Q-learning update rule."""
        x, y = state[0], state[1]
        next_x, next_y = next_state[0], next_state[1]
        
        # Current Q-value
        current_q = self.Q[x, y, action]
        
        # Maximum Q-value for next state (no future value if terminated)
        next_max_q = 0 if terminated else np.max(self.Q[next_x, next_y, :])
        
        td_target = reward + self.discount * next_max_q
        td_error = td_target - current_q
        
        if reward < 0:
            # Boost learning rate proportionally to the magnitude of the negative reward
            # so bad experiences rapidly drive the value down.
            effective_lr = min(1.0, self.learning_rate + 0.05 * abs(reward))
            new_q = current_q + effective_lr * td_error
            # Prevent negative rewards from ever increasing the Q-value
            if new_q > current_q:
                new_q = current_q
        else:
            # Standard update for neutral/positive rewards
            new_q = current_q + self.learning_rate * td_error
        
        self.Q[x, y, action] = new_q
    
    def get_state_values(self):
        """Get state values (max Q-value for each state) for visualization."""
        state_values = np.zeros((self.grid_size, self.grid_size))
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                valid_qs = []
                for action, (dx, dy) in self.action_deltas.items():
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                        valid_qs.append(self.Q[x, y, action])
                if valid_qs:
                    state_values[x, y] = np.max(valid_qs)
        return state_values
    
    def update_terminal_state(self, state, reward):
        """Push the Q-values of a terminal state toward the observed terminal reward."""
        x, y = state
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            return
        
        for action in range(self.num_actions):
            current_q = self.Q[x, y, action]
            td_error = reward - current_q  # Terminal so no future value
            
            if reward < 0:
                effective_lr = min(1.0, self.learning_rate + 0.05 * abs(reward))
                new_q = current_q + effective_lr * td_error
                if new_q > current_q:
                    new_q = current_q
            else:
                new_q = current_q + self.learning_rate * td_error
            
            self.Q[x, y, action] = new_q
    
    def reinforce_success_path(self, state_path, action_path, final_reward, scale=0.9):
        """Propagate terminal reward backward only along the actions actually taken."""
        propagated_reward = final_reward * scale
        for idx in range(len(action_path) - 1, -1, -1):
            x, y = state_path[idx]
            action = action_path[idx]
            current_q = self.Q[x, y, action]
            td_error = propagated_reward - current_q
            self.Q[x, y, action] = current_q + self.learning_rate * td_error
            propagated_reward *= self.discount

    def penalize_state(self, state, penalty=LOOP_PENALTY):
        """Decrease all Q-values for the provided state to discourage revisiting."""
        x, y = state
        x = int(x)
        y = int(y)
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            return
        self.Q[x, y, :] -= penalty


def run_continuous_environment():
    """Run the environment continuously with Q-learning agent."""
    print("=" * 50)
    print("Grid Navigation Environment with Q-Learning")
    print("=" * 50)
    print("Controls:")
    print("  - Restart button: Reset the environment")
    print("  - Terminate button: Stop the program")
    print("=" * 50)
    print("Visualization:")
    print("  - Red cells: Negative/low values (bad to visit)")
    print("  - Green cells: Positive/high values (good to visit)")
    print("  - Color intensity shows learned value")
    print("=" * 50)
    
    # Create the environment
    env = CustomEnv(render_mode="human", grid_size=10)
    
    # Create Q-learning agent
    agent = QLearningAgent(grid_size=10, learning_rate=0.5, discount=0.95, epsilon=0.2)
    
    episode_count = 0
    
    def record_transition(states, actions, indices, action, next_state):
        """Append (state, action) while collapsing loops so reinforcement only sees simple paths."""
        actions.append(action)
        next_tuple = tuple(next_state)
        if next_tuple in indices:
            idx = indices[next_tuple]
            if DEBUG_LOGGING:
                loop_segment = states[idx:]
                print(f"[LOOP] Detected revisit to {next_tuple} at index {idx}. Trimming loop segment: {loop_segment}")
            agent.penalize_state(next_tuple, penalty=LOOP_PENALTY)
            states = states[:idx + 1]
            actions = actions[:idx]
            indices = {s: i for i, s in enumerate(states)}
        else:
            states.append(next_tuple)
            indices[next_tuple] = len(states) - 1
        return states, actions, indices
    
    while True:
        # Check for terminate request
        if env.terminate_requested:
            print("\nTerminating...")
            break
        
        # Reset if restart requested or episode finished
        if env.restart_requested:
            # Only reset Q-values if restart button was clicked (not automatic episode restart)
            if env.restart_button_clicked:
                print(f"\nRestarting environment (Q-values reset)...")
                # Reset Q-table on restart button click
                agent.Q = np.zeros((10, 10, 4))
            else:
                print(f"\nRestarting environment...")
            
            env.restart_requested = False
            env.restart_button_clicked = False  # Clear the flag
        
        # Reset the environment
        observation, info = env.reset()
        episode_count += 1
        print(f"\nEpisode {episode_count} started")
        print(f"Agent position: ({observation[0]}, {observation[1]})")
        print(f"Target position: ({env.target[0]}, {env.target[1]})")
        
        # Update visualization with current Q-values
        state_values = agent.get_state_values()
        env.set_state_values(state_values)
        
        total_reward = 0
        steps = 0
        episode_states = [tuple(observation)]
        episode_actions = []
        state_indices = {tuple(observation): 0}
        
        # Run episode
        while True:
            # Check for terminate request
            if env.terminate_requested:
                print("\nTerminating...")
                env.close()
                return
            
            # Check for restart request
            if env.restart_requested:
                print("\nRestart requested...")
                break
            
            # Check speed slider for pause functionality
            current_speed = env.get_speed()
            if current_speed <= 0:
                if env.fig is not None:
                    env.fig.canvas.flush_events()
                time.sleep(0.05)
                continue
            
            # Let the agent choose any action - no filtering, agent learns through Q-values
            x, y = observation[0], observation[1]
            
            # Get all actions within grid bounds
            action_map = {
                0: (x, y + 1),   # Up
                1: (x, y - 1),   # Down
                2: (x - 1, y),   # Left
                3: (x + 1, y),   # Right
            }
            
            # Get all valid actions (within grid bounds only)
            valid_actions = []
            for a in range(4):
                next_pos = action_map[a]
                if (0 <= next_pos[0] < agent.grid_size and 
                    0 <= next_pos[1] < agent.grid_size):
                    valid_actions.append(a)
            
            # Agent chooses action based purely on Q-values - no filters, no checks
            # The agent is the sole decider and learns through Q-learning
            if valid_actions:
                action = agent.choose_action(
                    observation,
                    valid_actions=valid_actions,
                    action_map={a: action_map[a] for a in valid_actions}
                )
            else:
                # No valid actions (edge case) - choose randomly
                action = np.random.randint(4)
            
            # Step the environment
            next_observation, reward, terminated, info = env.step(action)
            if DEBUG_LOGGING:
                print(f"[STEP {steps + 1}] Pos {tuple(observation)} -> {tuple(next_observation)} via action {action}, reward {reward:.2f}")
            
            # Update Q-values - pure Q-learning, no extra penalties or filters
            agent.update(observation, action, reward, next_observation, terminated)
            
            # If we hit a death square, also update the terminal state's Q-values
            if info.get('hit_death', False):
                agent.update_terminal_state(next_observation, reward)
            
            # Update visualization with current Q-values (ensure it's updated every step)
            state_values = agent.get_state_values()
            env.set_state_values(state_values)
            
            observation = next_observation
            episode_states, episode_actions, state_indices = record_transition(
                episode_states, episode_actions, state_indices, action, observation
            )
            total_reward += reward
            steps += 1
            
            # Determine render frequency and delay based on slider speed
            effective_speed = max(1.0, current_speed)
            render_interval = max(1, int(effective_speed / 50.0))
            if steps % render_interval == 0:
                env.render()
                if env.fig is not None:
                    env.fig.canvas.flush_events()
            # Use speed from slider to control delay between steps (movement speed)
            base_delay = 0.3
            delay = base_delay / effective_speed if effective_speed < 400 else 0.0
            if delay > 0:
                time.sleep(delay)
            
            # Check if episode is done
            if terminated:
                print(f"\nEpisode {episode_count} finished!")
                print(f"Steps taken: {steps}")
                print(f"Total reward: {total_reward:.2f}")
                # Check if it was success or death
                if info.get('hit_death', False):
                    print("DEATH! Agent hit a death square!")
                elif info.get('reached_target', False):
                    print("SUCCESS! Star found!")
                    success_path = list(episode_states)
                    success_actions = list(episode_actions)
                    agent.reinforce_success_path(success_path, success_actions, reward)
                else:
                    print("Episode terminated.")
                print(f"Max Q-value: {np.max(agent.Q):.2f}")
                # No delay - runs at maximum speed
                # Automatically restart after episode ends
                env.restart_requested = True
                break
            
    
    env.close()
    print("\nEnvironment closed.")


if __name__ == "__main__":
    run_continuous_environment()
