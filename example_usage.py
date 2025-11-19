"""
Continuous running example with Q-learning agent and value visualization.
"""

from custom_env import CustomEnv
import numpy as np
import time


class QLearningAgent:
    """Simple Q-learning agent for the grid environment."""
    
    def __init__(self, grid_size, num_actions=4, learning_rate=0.1, discount=0.95, epsilon=0.1):
        self.grid_size = grid_size
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        
        # Q-table: Q[state_x, state_y, action]
        self.Q = np.zeros((grid_size, grid_size, num_actions))
        
        # Track state visits for visualization
        self.state_visits = np.zeros((grid_size, grid_size))
    
    def get_state_key(self, state):
        """Convert state array to tuple key."""
        return tuple(state)
    
    def choose_action(self, state, explore=True):
        """Choose action using epsilon-greedy policy."""
        if explore and np.random.random() < self.epsilon:
            return np.random.randint(self.num_actions)
        else:
            x, y = state[0], state[1]
            return np.argmax(self.Q[x, y, :])
    
    def update(self, state, action, reward, next_state, terminated):
        """Update Q-value using Q-learning update rule."""
        x, y = state[0], state[1]
        next_x, next_y = next_state[0], next_state[1]
        
        # Current Q-value
        current_q = self.Q[x, y, action]
        
        # Maximum Q-value for next state
        if terminated:
            next_max_q = 0  # Terminal state has no future value
        else:
            next_max_q = np.max(self.Q[next_x, next_y, :])
        
        # Q-learning update
        new_q = current_q + self.learning_rate * (reward + self.discount * next_max_q - current_q)
        self.Q[x, y, action] = new_q
        
        # Track state visits
        self.state_visits[x, y] += 1
    
    def reduce_q_value(self, position, penalty=-1.0):
        """Reduce Q-values of a specific cell (the one the agent came from when hitting death)."""
        x, y = position
        # Check if position is within grid bounds
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            # Apply penalty to all actions for this state
            for action in range(self.num_actions):
                self.Q[x, y, action] += penalty
                # Ensure Q-values don't go too negative
                self.Q[x, y, action] = max(self.Q[x, y, action], -100)
    
    def reduce_action_q_value(self, position, action, penalty=-1.0):
        """Reduce Q-value of a specific action from a specific cell (the action that led to death)."""
        x, y = position
        # Check if position is within grid bounds
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            # Apply penalty to the specific action that led to death
            self.Q[x, y, action] += penalty
            # Ensure Q-value doesn't go too negative
            self.Q[x, y, action] = max(self.Q[x, y, action], -100)
    
    def set_death_square_q_values(self, position, value=-1.0):
        """Set all Q-values for a death square to a negative value."""
        x, y = position
        # Check if position is within grid bounds
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            # Set all actions for this state to negative value
            for action in range(self.num_actions):
                self.Q[x, y, action] = value
    
    def decrease_death_square_q_values(self, position, penalty=-1.0):
        """Decrease all Q-values for a death square by the penalty amount (accumulates)."""
        x, y = position
        # Check if position is within grid bounds
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            # Decrease all actions for this state by penalty amount
            for action in range(self.num_actions):
                self.Q[x, y, action] += penalty
                # Ensure Q-value doesn't go too negative
                self.Q[x, y, action] = max(self.Q[x, y, action], -100)
    
    def get_state_values(self):
        """Get state values (max Q-value for each state) for visualization."""
        # Return max Q-value for each state
        return np.max(self.Q, axis=2)
    
    def reset_visits(self):
        """Reset state visit counts."""
        self.state_visits = np.zeros((self.grid_size, self.grid_size))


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
    agent = QLearningAgent(grid_size=10, learning_rate=0.2, discount=0.95, epsilon=0.2)
    
    episode_count = 0
    
    while True:
        # Check for terminate request
        if env.terminate_requested:
            print("\nTerminating...")
            break
        
        # Reset if restart requested or episode finished
        if env.restart_requested:
            env.restart_requested = False
            print(f"\nRestarting environment...")
            # Optionally reset Q-table on restart (comment out to keep learning)
            # agent.Q = np.zeros((10, 10, 4))
        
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
        max_steps = 500  # Prevent infinite loops
        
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
            
            # Choose action using Q-learning policy
            action = agent.choose_action(observation, explore=True)
            
            # Step the environment
            next_observation, reward, terminated, truncated, info = env.step(action)
            
            # Check if a new death square was created (from clicking)
            # Death squares start at 0 Q-value and are only penalized when entered
            if hasattr(env, '_death_square_created') and env._death_square_created is not None:
                env._death_square_created = None  # Clear the flag (no initialization needed)
            
            # Update Q-values
            agent.update(observation, action, reward, next_observation, terminated)
            
            # If agent hit a death square, penalize the action that led to it
            if info.get('hit_death', False):
                # The previous position is where the agent came from
                previous_pos = tuple(observation)
                # Reduce Q-value for the specific action that led to death
                agent.reduce_action_q_value(previous_pos, action, penalty=-1.0)
                # Also decrease the death square's Q-values by 1 (accumulates each time it's hit)
                death_pos = tuple(next_observation)
                agent.decrease_death_square_q_values(death_pos, penalty=-1.0)
            
            # Update visualization with current Q-values
            state_values = agent.get_state_values()
            env.set_state_values(state_values)
            
            observation = next_observation
            total_reward += reward
            steps += 1
            
            # Render the environment
            env.render()
            
            # Process GUI events (like slider updates)
            if env.fig is not None:
                env.fig.canvas.flush_events()
            
            # Use speed from slider to control delay between steps (movement speed)
            base_delay = 0.2
            current_speed = env.get_speed()
            # Ensure speed is at least 1 to avoid division issues
            current_speed = max(1.0, current_speed)
            delay = base_delay / current_speed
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
                else:
                    print("Episode terminated.")
                print(f"Max Q-value: {np.max(agent.Q):.2f}")
                # No delay - runs at maximum speed
                # Automatically restart after episode ends
                env.restart_requested = True
                break
            
            if truncated or steps >= max_steps:
                print(f"\nEpisode {episode_count} truncated after {steps} steps")
                print(f"Total reward: {total_reward:.2f}")
                print(f"Max Q-value: {np.max(agent.Q):.2f}")
                # No delay - runs at maximum speed
                # Automatically restart
                env.restart_requested = True
                break
    
    env.close()
    print("\nEnvironment closed.")


if __name__ == "__main__":
    run_continuous_environment()
