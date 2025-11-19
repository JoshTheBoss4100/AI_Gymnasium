# AI_Gymnasium

A project for creating and working with OpenAI Gymnasium environments.

## Setup

1. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   ```

2. **Activate the virtual environment:**
   ```bash
   source venv/bin/activate  # On Linux/Mac
   # or
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import gymnasium; print(gymnasium.__version__)"
   ```

**Note:** Always activate the virtual environment before running scripts or installing packages.

## Project Structure

- `custom_env.py` - Custom Gymnasium environment implementation
- `example_usage.py` - Example scripts demonstrating how to use the environment
- `requirements.txt` - Python dependencies

## Usage

### Running the Example

Make sure your virtual environment is activated, then:

```bash
python example_usage.py
```

### Creating Your Own Environment

To create a custom Gymnasium environment, you need to:

1. **Inherit from `gym.Env`:**
   ```python
   import gymnasium as gym
   from gymnasium import spaces
   
   class MyEnv(gym.Env):
       ...
   ```

2. **Define action and observation spaces:**
   - `self.action_space` - What actions the agent can take
   - `self.observation_space` - What observations the agent receives

3. **Implement required methods:**
   - `reset(seed, options)` - Reset environment to initial state
   - `step(action)` - Execute one step in the environment
   - `render()` - (Optional) Render the environment
   - `close()` - (Optional) Clean up resources

4. **Follow the Gymnasium API:**
   - `reset()` returns: `(observation, info)`
   - `step(action)` returns: `(observation, reward, terminated, truncated, info)`

## Example Environment

The `CustomEnv` class demonstrates a simple 2D navigation environment where:
- **Action space:** Discrete(4) - Up, Down, Left, Right
- **Observation space:** Box(2,) - (x, y) position
- **Goal:** Move agent towards a target position
- **Reward:** Negative distance to target

## Resources

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Creating Custom Environments](https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/)
- [Gymnasium API Reference](https://gymnasium.farama.org/api/env/)
