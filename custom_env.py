import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.widgets as widgets
from matplotlib.colors import LinearSegmentedColormap, Normalize


class CustomEnv(gym.Env):
    """
    A discrete grid-based Gymnasium environment.
    Agent moves from one grid cell to another to reach the target star.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, render_mode=None, grid_size=10):
        super().__init__()
        
        self.grid_size = grid_size
        
        # Define action and observation spaces
        # Action space: discrete actions (0, 1, 2, 3) representing up, down, left, right
        self.action_space = spaces.Discrete(4)
        
        # Observation space: discrete grid position (x, y)
        self.observation_space = spaces.Box(
            low=0, high=grid_size-1, shape=(2,), dtype=np.int32
        )
        
        # Environment state (discrete grid coordinates)
        self.state = None
        self.target = None
        self.target_initialized = False  # Track if target has been set
        self.target_manually_moved = False  # Track if target was manually moved by user
        
        # Starting position
        self.start_position = None  # Fixed starting position (None = random)
        self.start_position_set = False  # Track if starting position has been set
        self.start_position_plot = None  # Visual marker for starting position
        
        # Grid cell states: 0=empty, 1=obstacle, 2=death
        self.grid_cell_states = {}  # (x, y) -> state (0, 1, or 2)
        self.obstacle_rects = {}  # Store obstacle/death rectangle patches
        self.visit_counts = np.zeros((grid_size, grid_size), dtype=np.int32)
        
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        
        # Rendering setup
        self.fig = None
        self.ax = None
        self.agent_rect = None
        self.target_plot = None
        self.grid_cells = {}
        self.restart_requested = False
        self.terminate_requested = False
        self.should_reset_target = False  # Flag to reset target only on restart button
        self.restart_button_clicked = False  # Track if restart button was clicked (vs automatic restart)
        self.shift_pressed = False  # Track if Shift key is currently pressed
        
        # Q-value visualization
        self.state_values = None  # Will store state values for visualization
        self.value_cmap = None  # Colormap for Q-values
        self.value_vmin = -50  # Minimum value for normalization
        self.value_vmax = 50   # Maximum value for normalization
        
        # Speed control
        self.speed = 1.0  # Base speed (1x)
        self.speed_slider = None
        
    def reset(self, seed=None, options=None):
        """Reset the environment to an initial state."""
        super().reset(seed=seed)
        
        # Use fixed starting position if set, otherwise random
        if self.start_position is not None and self.start_position_set:
            self.state = np.array(self.start_position, dtype=np.int32)
        else:
            # Initialize state randomly (discrete grid position)
            self.state = self.np_random.integers(0, self.grid_size, size=(2,), dtype=np.int32)
        
        # Only reset target if it's the first time or if restart button was clicked
        # Restart button always resets the target, even if it was manually moved
        if not self.target_initialized or self.should_reset_target:
            # Set target randomly (make sure it's different from starting position)
            self.target = self.np_random.integers(0, self.grid_size, size=(2,), dtype=np.int32)
            # Make sure target is not on obstacle, death square, or start position
            while (np.array_equal(self.state, self.target) or 
                   self.grid_cell_states.get(tuple(self.target), 0) in [1, 2] or
                   (self.start_position is not None and tuple(self.target) == self.start_position)):
                self.target = self.np_random.integers(0, self.grid_size, size=(2,), dtype=np.int32)
            self.target_initialized = True
            self.should_reset_target = False  # Clear the flag after using it
            self.target_manually_moved = False  # Reset manual move flag on restart
        
        # Make sure agent doesn't start on target, obstacle, or death square
        # If using fixed start position, try to find a valid nearby position if needed
        if self.start_position is not None and self.start_position_set:
            # If fixed start is invalid, find nearest valid position
            if (np.array_equal(self.state, self.target) or 
                self.grid_cell_states.get(tuple(self.state), 0) in [1, 2]):
                # Try to find a valid nearby position
                found_valid = False
                for offset in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
                    try_pos = np.array(self.start_position) + np.array(offset)
                    try_pos = np.clip(try_pos, 0, self.grid_size - 1)
                    if (not np.array_equal(try_pos, self.target) and 
                        self.grid_cell_states.get(tuple(try_pos), 0) not in [1, 2]):
                        self.state = try_pos.astype(np.int32)
                        found_valid = True
                        break
                if not found_valid:
                    # Fall back to random if no valid nearby position
                    self.state = self.np_random.integers(0, self.grid_size, size=(2,), dtype=np.int32)
        else:
            # Random starting position - make sure it's valid
            while (np.array_equal(self.state, self.target) or 
                   self.grid_cell_states.get(tuple(self.state), 0) in [1, 2]):
                self.state = self.np_random.integers(0, self.grid_size, size=(2,), dtype=np.int32)
        
        # Reset visit counts for new episode
        self.visit_counts.fill(0)
        self.visit_counts[self.state[0], self.state[1]] = 1
        
        observation = self.state.astype(np.int32)
        info = {}
        
        return observation, info
    
    def step(self, action):
        """Execute one time step within the environment."""
        # Map actions to movements (discrete grid steps)
        action_map = {
            0: np.array([0, 1], dtype=np.int32),   # Up
            1: np.array([0, -1], dtype=np.int32),  # Down
            2: np.array([-1, 0], dtype=np.int32),  # Left
            3: np.array([1, 0], dtype=np.int32),   # Right
        }
        
        # Update state based on action
        movement = action_map[action]
        new_state = self.state + movement
        
        # Clip state to grid bounds
        new_state = np.clip(new_state, 0, self.grid_size - 1)
        
        # Check for obstacles (block movement)
        cell_state = self.grid_cell_states.get(tuple(new_state), 0)
        reward = -1.0  # Strong movement penalty applies to every attempted step
        
        if cell_state == 1:  # Obstacle
            # Can't move to obstacle, stay in current position
            new_state = self.state.copy()
            reward = -8.0  # Stronger penalty so Q-values drop faster
            self.state = new_state
        else:
            # Move to new state (including death squares - agent moves there then dies)
            self.state = new_state
            # Optional: rim penalty removed per latest request
        
       
        
        # Check for death square (terminate episode after moving there)
        terminated = False
        if cell_state == 2:  # Death square
            terminated = True
            reward = -10.0  # Strong negative reward for death
        elif np.array_equal(self.state, self.target):
            terminated = True
            reward = 30.0  # Strong positive reward so successful paths become vividly green
        
        
        observation = self.state.astype(np.int32)
        info = {
            "reached_target": np.array_equal(self.state, self.target),
            "hit_obstacle": cell_state == 1,
            "hit_death": cell_state == 2,
        }
        
        return observation, reward, terminated, info
    
    def set_state_values(self, state_values):
        """Set state values for visualization (Q-values or state values)."""
        self.state_values = state_values
    
    def render(self):
        """Render the environment as a 2D grid visualization."""
        if self.render_mode == "human":
            if self.fig is None:
                # Initialize the figure
                self.fig, self.ax = plt.subplots(figsize=(10, 10))
                self.ax.set_xlim(-0.5, self.grid_size - 0.5)
                self.ax.set_ylim(-0.5, self.grid_size - 0.5)
                self.ax.set_aspect('equal')
                
                # Remove axis labels and ticks
                self.ax.set_xticks([])
                self.ax.set_yticks([])
                self.ax.set_xticklabels([])
                self.ax.set_yticklabels([])
                
                # Initialize state values if not provided
                if self.state_values is None:
                    self.state_values = np.zeros((self.grid_size, self.grid_size))
                
                # Create custom colormap: red (negative) -> white (neutral) -> green (positive)
                colors = ['red', 'white', 'green']
                n_bins = 100
                self.value_cmap = LinearSegmentedColormap.from_list('value_map', colors, N=n_bins)
                
                # Store normalization bounds (will be updated dynamically)
                # Start with reasonable initial bounds
                self.value_vmin = -50
                self.value_vmax = 50
                
                # Draw individual grid cells with colors based on Q-values
                self.grid_cells = {}
                self.obstacle_rects = {}
                for i in range(self.grid_size):
                    for j in range(self.grid_size):
                        # Get value for this cell
                        value = self.state_values[i, j]
                        
                        # Use piecewise normalization (same as in update)
                        if value <= 0:
                            # Negative values: map -50 to 0, where 0 -> 0.5 (white)
                            # Values below -50 will be clipped to 0 (red)
                            normalized = 0.5 * (1.0 + value / 50.0)
                            normalized = np.clip(normalized, 0, 0.5)
                        else:
                            # Positive values: map 0 to 50, where 0 -> 0.5 (white), 50 -> 1.0 (green)
                            normalized = 0.5 + 0.5 * (value / 50.0)
                            normalized = np.clip(normalized, 0.5, 1.0)
                        
                        # Get color from colormap
                        cell_color = self.value_cmap(normalized)
                        
                        rect = Rectangle((i - 0.5, j - 0.5), 1, 1, 
                                       linewidth=1.5, edgecolor='gray', 
                                       facecolor=cell_color, alpha=0.8, zorder=1)
                        self.ax.add_patch(rect)
                        self.grid_cells[(i, j)] = rect
                        
                        # Initialize cell state if not set
                        if (i, j) not in self.grid_cell_states:
                            self.grid_cell_states[(i, j)] = 0
                        
                        # Draw obstacle/death overlay if needed (after cell is drawn)
                        # This ensures the cell color is set first, then overlay is added
                        self._update_cell_overlay(i, j)
                
                # Connect click event and keyboard events to track Shift key
                self.fig.canvas.mpl_connect('button_press_event', self._on_cell_click)
                self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
                self.fig.canvas.mpl_connect('key_release_event', self._on_key_release)
                
                # Create custom normalization that matches our piecewise mapping
                # This ensures the colorbar accurately reflects the actual color mapping
                class PiecewiseNormalize(Normalize):
                    def __call__(self, value, clip=None):
                        # Apply the same piecewise normalization as in the cell coloring
                        if clip is None:
                            clip = self.clip
                        
                        value = np.asarray(value, dtype=float)
                        result = np.zeros_like(value, dtype=float)
                        
                        # Negative values: map -50 to 0, where 0 -> 0.5 (white)
                        # Values below -50 will be clipped to 0 (red)
                        neg_mask = value <= 0
                        result[neg_mask] = 0.5 * (1.0 + value[neg_mask] / 50.0)
                        result[neg_mask] = np.clip(result[neg_mask], 0, 0.5)
                        
                        # Positive values: map 0 to 50, where 0 -> 0.5 (white), 50 -> 1.0 (green)
                        pos_mask = value > 0
                        result[pos_mask] = 0.5 + 0.5 * (value[pos_mask] / 50.0)
                        result[pos_mask] = np.clip(result[pos_mask], 0.5, 1.0)
                        
                        if clip:
                            result = np.clip(result, 0, 1)
                        
                        return result
                    
                    def inverse(self, value):
                        """Inverse mapping for colorbar positioning."""
                        value = np.asarray(value, dtype=float)
                        result = np.zeros_like(value, dtype=float)
                        
                        # Map from normalized [0, 1] back to Q-value range
                        # 0 to 0.5 maps to -50 to 0
                        neg_mask = value <= 0.5
                        result[neg_mask] = 50.0 * (2.0 * value[neg_mask] - 1.0)
                        
                        # 0.5 to 1.0 maps to 0 to 50
                        pos_mask = value > 0.5
                        result[pos_mask] = 50.0 * (2.0 * value[pos_mask] - 1.0)
                        
                        return result
                
                # Add colorbar using custom normalization
                # Create a dummy array with values spanning the range to properly initialize colorbar
                dummy_values = np.linspace(-50, 50, 1000)
                piecewise_norm = PiecewiseNormalize(vmin=-50, vmax=50)
                sm = plt.cm.ScalarMappable(cmap=self.value_cmap, norm=piecewise_norm)
                sm.set_array(dummy_values)
                cbar = plt.colorbar(sm, ax=self.ax, fraction=0.046, pad=0.04)
                cbar.set_label('State Value (Red=Bad, White=0, Green=Good)', rotation=270, labelpad=20)
                # Add ticks to show key values
                # Note: Due to piecewise mapping, 0 will appear at the white position (middle)
                cbar.set_ticks([-50, -25, 0, 25, 50])
                
                # Draw target (star)
                self.target_plot, = self.ax.plot(self.target[0], self.target[1], 'g*', 
                                                 markersize=30, label='Target', zorder=5)
                
                # Draw starting position marker if set
                if self.start_position is not None and self.start_position_set:
                    self.start_position_plot, = self.ax.plot(self.start_position[0], self.start_position[1], 
                                                           'bs', markersize=15, label='Start', zorder=5, 
                                                           markerfacecolor='none', markeredgewidth=3)
                
                # Draw agent (blue square)
                self.agent_rect = Rectangle((self.state[0] - 0.4, self.state[1] - 0.4), 
                                          0.8, 0.8, facecolor='blue', 
                                          edgecolor='darkblue', linewidth=2, zorder=5)
                self.ax.add_patch(self.agent_rect)
                
                self.ax.set_title('Grid Navigation - Find the Star!', fontsize=16, pad=20)
                
                # Adjust subplot to make room for slider and buttons
                plt.subplots_adjust(bottom=0.15)
                
                # Add speed slider underneath the grid
                ax_slider = plt.axes([0.2, 0.05, 0.5, 0.03])
                self.speed_slider = widgets.Slider(ax_slider, 'Speed', 0, 100, 
                                                   valinit=0.0, valstep=1.0)
                self.speed_slider.on_changed(self._on_speed_changed)
                
                # Add buttons
                ax_restart = plt.axes([0.7, 0.10, 0.15, 0.04])
                ax_terminate = plt.axes([0.86, 0.10, 0.13, 0.04])
                
                self.restart_button = widgets.Button(ax_restart, 'Restart', color='lightblue')
                self.terminate_button = widgets.Button(ax_terminate, 'Terminate', color='lightcoral')
                
                self.restart_button.on_clicked(self._on_restart_clicked)
                self.terminate_button.on_clicked(self._on_terminate_clicked)
                
                plt.ion()  # Turn on interactive mode
                plt.show()
            
            # Update agent position
            self.agent_rect.set_xy((self.state[0] - 0.4, self.state[1] - 0.4))
            
            # Update target position
            self.target_plot.set_data([self.target[0]], [self.target[1]])
            
            # Update starting position marker if set
            if self.start_position is not None and self.start_position_set and self.start_position_plot is not None:
                self.start_position_plot.set_data([self.start_position[0]], [self.start_position[1]])
            
            # Update individual cell colors based on Q-values
            if self.state_values is not None and len(self.grid_cells) > 0:
                # Use piecewise normalization to ensure 0 maps to white (0.5)
                # Negative values: -50 to 0 maps to 0 to 0.5 (red to white)
                # Values below -50 are clipped to red (0)
                # Positive values: 0 to 50 maps to 0.5 to 1.0 (white to green)
                
                # Update each cell's color (including death squares - they should show Q-values)
                for i in range(self.grid_size):
                    for j in range(self.grid_size):
                        # Skip if this is an obstacle (obstacles have gray overlay covering Q-values)
                        cell_state = self.grid_cell_states.get((i, j), 0)
                        if cell_state == 1:  # Obstacle - skip color update (gray overlay covers it)
                            continue
                        
                        # Get value for this cell
                        value = self.state_values[i, j]
                        
                        # Piecewise normalization: 0 always maps to 0.5 (white)
                        if value <= 0:
                            # Negative values: map -50 to 0, where 0 -> 0.5 (white)
                            # Values below -50 will be clipped to 0 (red)
                            normalized = 0.5 * (1.0 + value / 50.0)
                            normalized = np.clip(normalized, 0, 0.5)
                        else:
                            # Positive values: map 0 to 50, where 0 -> 0.5 (white), 50 -> 1.0 (green)
                            normalized = 0.5 + 0.5 * (value / 50.0)
                            normalized = np.clip(normalized, 0.5, 1.0)
                        
                        # Get color from colormap
                        cell_color = self.value_cmap(normalized)
                        # Update cell color (death squares will show Q-value colors with X overlay on top)
                        # Force update by setting both facecolor and edgecolor
                        self.grid_cells[(i, j)].set_facecolor(cell_color)
                        self.grid_cells[(i, j)].set_alpha(0.8)  # Ensure opacity is correct
            
            # Update title with status
            distance = np.linalg.norm(self.state - self.target)
            if np.array_equal(self.state, self.target):
                self.ax.set_title('SUCCESS! Star Found!', fontsize=16, pad=20, color='green')
            else:
                self.ax.set_title(f'Grid Navigation - Find the Star! (Distance: {distance:.1f})', 
                                fontsize=16, pad=20)
            
            # Process any pending events (like slider updates)
            if self.fig is not None:
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
            # No pause - runs at maximum speed
            
        elif self.render_mode == "rgb_array":
            # Return RGB array for video recording
            if self.fig is None:
                old_mode = self.render_mode
                self.render_mode = "human"
                self.render()
                self.render_mode = old_mode
            self.fig.canvas.draw()
            buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
            width, height = self.fig.canvas.get_width_height()
            buf = buf.reshape((height, width, 3))
            return buf
    
    def _on_cell_click(self, event):
        """Handle clicking on a grid cell to cycle through states or set starting position."""
        if event.inaxes != self.ax:
            return
        
        # Convert click coordinates to grid cell
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        
        # Check if click is within grid bounds
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            # Right-click (button 3) sets starting position
            if event.button == 3:
                # Don't allow setting start on target, obstacle, or death square
                if (not np.array_equal(np.array([x, y]), self.target) and
                    self.grid_cell_states.get((x, y), 0) not in [1, 2]):
                    self.start_position = (x, y)
                    self.start_position_set = True
                    # Update visual marker
                    if self.start_position_plot is not None:
                        self.start_position_plot.set_data([x], [y])
                    else:
                        # Create marker if it doesn't exist
                        if self.ax is not None:
                            self.start_position_plot, = self.ax.plot(x, y, 'bs', 
                                                                   markersize=15, label='Start', zorder=5,
                                                                   markerfacecolor='none', markeredgewidth=3)
                    self.fig.canvas.draw_idle()
                return
            
            # Left-click (button 1) - check for Shift modifier to move star, otherwise cycle cell states
            if event.button == 1:
                # Shift+Left-click: Move star to clicked position
                if self.shift_pressed:
                    new_target_pos = np.array([x, y], dtype=np.int32)
                    
                    # Validate new star position
                    # Check if position is valid (not on agent, obstacle, death square, or start position)
                    cell_state = self.grid_cell_states.get((x, y), 0)
                    is_on_agent = np.array_equal(new_target_pos, self.state)
                    is_on_obstacle = cell_state == 1
                    is_on_death = cell_state == 2
                    is_on_start = self.start_position is not None and (x, y) == self.start_position
                    
                    if not (is_on_agent or is_on_obstacle or is_on_death or is_on_start):
                        # Valid position - move the star
                        self.target = new_target_pos
                        self.target_manually_moved = True  # Mark as manually moved
                        
                        # Update visual representation
                        if self.target_plot is not None:
                            self.target_plot.set_data([x], [y])
                        
                        # Redraw
                        self.fig.canvas.draw_idle()
                    # If invalid, silently ignore
                    return
                
                # Regular left-click: Don't allow modifying target cell
                if np.array_equal(np.array([x, y]), self.target):
                    return
                
                # Don't allow modifying starting position cell
                if self.start_position is not None and (x, y) == self.start_position:
                    return
                
                # Cycle through states: 0 (empty) -> 1 (obstacle) -> 2 (death) -> 0 (empty)
                current_state = self.grid_cell_states.get((x, y), 0)
                new_state = (current_state + 1) % 3
                self.grid_cell_states[(x, y)] = new_state
                
                # If a death square was just created, immediately recolor the cell
                if new_state == 2 and hasattr(self, 'state_values') and self.state_values is not None:
                    self.state_values[x, y] = 0.0
                    cell_state = self.grid_cell_states.get((x, y), 0)
                    if cell_state != 1 and (x, y) in self.grid_cells:
                        value = self.state_values[x, y]
                        if value <= 0:
                            normalized = 0.5 * (1.0 + value / 50.0)
                            normalized = np.clip(normalized, 0, 0.5)
                        else:
                            normalized = 0.5 + 0.5 * (value / 50.0)
                            normalized = np.clip(normalized, 0.5, 1.0)
                        self.grid_cells[(x, y)].set_facecolor(self.value_cmap(normalized))
                
                # Update visual representation
                self._update_cell_overlay(x, y)
                
                # Redraw
                self.fig.canvas.draw_idle()
    
    def _update_cell_overlay(self, x, y):
        """Update the visual overlay for a cell (obstacle or death square)."""
        # Remove existing overlay if any
        if (x, y) in self.obstacle_rects:
            overlay = self.obstacle_rects[(x, y)]
            if isinstance(overlay, tuple):
                # Death square with multiple elements (lines) or obstacle
                for element in overlay:
                    if hasattr(element, 'remove'):
                        element.remove()
            else:
                # Single obstacle rectangle
                if hasattr(overlay, 'remove'):
                    overlay.remove()
            del self.obstacle_rects[(x, y)]
        
        # Get current state
        cell_state = self.grid_cell_states.get((x, y), 0)
        
        if cell_state == 1:  # Obstacle - show as gray square
            obstacle_rect = Rectangle((x - 0.4, y - 0.4), 0.8, 0.8,
                                    facecolor='gray', edgecolor='darkgray',
                                    linewidth=2, alpha=0.8, zorder=3)
            self.ax.add_patch(obstacle_rect)
            self.obstacle_rects[(x, y)] = obstacle_rect
        elif cell_state == 2:  # Death square - show as X pattern only, no background overlay
            # Don't draw background rectangle - let Q-value colors show through
            # Just draw the X pattern to indicate death square (black, thinner lines)
            line1 = plt.Line2D([x - 0.3, x + 0.3], [y - 0.3, y + 0.3],
                             color='black', linewidth=2.5, zorder=4, alpha=0.8)
            line2 = plt.Line2D([x - 0.3, x + 0.3], [y + 0.3, y - 0.3],
                             color='black', linewidth=2.5, zorder=4, alpha=0.8)
            self.ax.add_line(line1)
            self.ax.add_line(line2)
            # Store just the lines (no background rectangle)
            self.obstacle_rects[(x, y)] = (line1, line2)
    
    def _on_key_press(self, event):
        """Handle key press events to track Shift key state."""
        if event.key and ('shift' in event.key.lower() or event.key == 'shift'):
            self.shift_pressed = True
    
    def _on_key_release(self, event):
        """Handle key release events to track Shift key state."""
        if event.key and ('shift' in event.key.lower() or event.key == 'shift'):
            self.shift_pressed = False
    
    def _on_speed_changed(self, val):
        """Handle speed slider change."""
        self.speed = float(val)
        # Force update to ensure value is stored
        if self.speed_slider is not None:
            self.speed = float(self.speed_slider.val)
    
    def get_speed(self):
        """Get current speed multiplier."""
        # Always read directly from slider if it exists and is initialized
        if self.speed_slider is not None and hasattr(self.speed_slider, 'val'):
            try:
                return float(self.speed_slider.val)
            except:
                return self.speed
        return self.speed if self.speed > 0 else 1.0
    
    def _on_restart_clicked(self, event):
        """Handle restart button click."""
        self.restart_requested = True
        self.restart_button_clicked = True  # Mark that button was clicked (not automatic)
        self.should_reset_target = True  # Flag to reset target position on next reset
        self.target_manually_moved = False  # Reset manual move flag so target can be reset
        
        # Clear all obstacles and death squares on restart
        # Remove all visual overlays
        for key in list(self.obstacle_rects.keys()):
            overlay = self.obstacle_rects[key]
            if isinstance(overlay, tuple):
                # Death square with multiple elements (lines)
                for element in overlay:
                    if hasattr(element, 'remove'):
                        element.remove()
            else:
                # Single obstacle rectangle
                if hasattr(overlay, 'remove'):
                    overlay.remove()
        
        # Clear all cell states (obstacles and death squares)
        self.grid_cell_states.clear()
        self.obstacle_rects.clear()
        
        # Redraw to update the display
        if self.fig is not None:
            self.fig.canvas.draw_idle()
    
    def _on_terminate_clicked(self, event):
        """Handle terminate button click."""
        self.terminate_requested = True
    
    def close(self):
        """Clean up resources."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
