import gymnasium as gym
import numpy as np

class MountainCarRewardWrapper(gym.Wrapper):
    """
    Used to modify the reward of MountainCar
    """
    def __init__(self, env: gym.Env):
        super().__init__(env)

    def step(self, action: np.ndarray):
        next_state, reward, terminated, truncated, info = self.env.step(action)

        # In MountainCar-v0, state = [position, velocity]
        position = next_state[0]
        velocity = next_state[1]

        height = np.sin(3 * position) # the relation between height and position
        min_height = -1 # the start position (lowest position) is about -\pi/6, with height sin(-\pi/2) = -1 

        gravity_energy = 9.8 * (height - min_height) # Assume that the mass is 1 kilogram, this is the gravitational potential energy
        kinetic_energy = 0.5 * velocity * velocity # the kinetic energy
        mechanical_energy = gravity_energy + kinetic_energy # The mechanical energy

        if position > -0.3:
            velocity_reward = 10 * max(velocity, 0) # When the car is at the right side, encourage it to have right velocity
        else:
            velocity_reward = 0

        position_reward = 1 * position

        step_penalty = -1.5 # encourage the car to arrive as soon as possible

        modified_reward = 0.1 * mechanical_energy + velocity_reward + position_reward + step_penalty

        return next_state, modified_reward, terminated, truncated, info