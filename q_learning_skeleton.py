import numpy as np

NUM_EPISODES = 1000
MAX_EPISODE_LENGTH = 500

DEFAULT_DISCOUNT = 0.9
EPSILON = 0.05
LEARNINGRATE = 0.1


class QLearner():
    """
    TODO: Complete the Q-learning agent.
    """
    def __init__(self, num_states, num_actions,
                 discount=DEFAULT_DISCOUNT, learning_rate=LEARNINGRATE):
        self.name = "agent1"
        self.num_states = num_states
        self.num_actions = num_actions
        self.discount = discount
        self.learning_rate = learning_rate

        self.Q = np.zeros((num_states, num_actions))
        self.episode_rewards = 0

    def reset_episode(self):
        """
        You may want to update some of the statistics here.
        """
        self.episode_rewards = 0

    def process_experience(self, state, action, next_state, reward, done):
        """
        Update the Q-value based on the state, action, next state and reward.
        """
        current_q = self.Q[state, action]

        if done:
            target = reward
        else:
            target = reward + self.discount * np.max(self.Q[next_state])
        
        self.Q[state, action] = (1 - self.learning_rate) * current_q + self.learning_rate * target
        self.episode_rewards += reward

    def select_action(self, state):
        """
        Returns an action, selected based on the current state
        """
        if np.random.rand() < EPSILON:
            return np.random.randint(0,self.num_actions)
        else:
            return np.argmax(self.Q[state])

    def report(self):
        """
        Print status information in the main loop
        """
        print(f"Total reward for this episode: {self.episode_rewards}")
