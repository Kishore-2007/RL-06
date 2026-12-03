# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

## Date : 30-11-2026

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

To implement the SARSA control algorithm using the Gymnasium FrozenLake-v1 environment and learn an optimal or near-optimal action-value function. The agent must learn to select appropriate actions to reach the goal while avoiding the hole states.

## Software Requirements

- Python 3.x 
- Gymnasium 
- NumPy 
- Matplotlib 
- Jupyter Notebook / Google Colab

## Environment Description

FrozenLake-v1 is a discrete reinforcement-learning environment consisting of a 4×4 grid. The agent starts from the initial state and must reach the goal while avoiding holes. The environment has 16 states and 4 possible actions: Left, Down, Right, and Up. A reward of 1 is obtained for reaching the goal, while other transitions normally provide zero reward.

## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---


## Algorithm

1. Create the custom FrozenLake-v1 environment with start state 5 and goal state 10.
2. Initialize the Q-table with zeros and set α, γ, ε, ε_min, and ε_decay.
3. Reset the environment and obtain the starting state S.
4. Select action A using the epsilon-greedy policy.
5. Execute A and observe reward R and next state S'.
6. Select the next action A' using the current epsilon-greedy policy.
7. Update Q(S,A) using the SARSA update rule.
8. Set S = S' and A = A', and repeat until the episode ends.
9. Decrease epsilon using ε = max(ε_min, ε × ε_decay).
10. Repeat training for all episodes and obtain the final Q-table, policy, and rewards.

## Python Program

```python

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create FrozenLake Environment
# -------------------------------------------------
env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)

num_states = env.observation_space.n
num_actions = env.action_space.n

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
num_episodes = 10000
max_steps_per_episode = 100

alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor

epsilon = 1.0        # Initial exploration rate
epsilon_min = 0.05
epsilon_decay = 0.9995

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------
Q = np.zeros((num_states, num_actions))

# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------
def epsilon_greedy_action(state, epsilon):

    if np.random.random() < epsilon:
        # Exploration: Choose a random action
        return env.action_space.sample()

    else:
        # Exploitation: Choose the best-known action
        return np.argmax(Q[state])

# -------------------------------------------------
# SARSA Training
# -------------------------------------------------
episode_rewards = []

for episode in range(num_episodes):

    state, _ = env.reset()

    action = epsilon_greedy_action(state, epsilon)

    done = False
    truncated = False

    rewards_current_episode = 0

    for step in range(max_steps_per_episode):

        # Perform current action
        next_state, reward, done, truncated, _ = env.step(action)

        # Select next action
        if not done:
            next_action = epsilon_greedy_action(next_state, epsilon)

            # SARSA Update Rule
            Q[state, action] = Q[state, action] + alpha * (
                reward + gamma * Q[next_state, next_action]
                - Q[state, action]
            )

        else:
            # No future reward after reaching terminal state
            Q[state, action] = Q[state, action] + alpha * (
                reward - Q[state, action]
            )

        # Update state and action
        state = next_state

        rewards_current_episode += reward

        if done or truncated:
            break

        action = next_action

    # Epsilon decay
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # Store episode reward
    episode_rewards.append(rewards_current_episode)


# -------------------------------------------------
# Derive State-Value Function and Policy
# -------------------------------------------------
state_values = np.max(Q, axis=1)

learned_policy = np.argmax(Q, axis=1)

# -------------------------------------------------
# Display Functions
# -------------------------------------------------
def print_value_function(values):

    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))


def print_policy(policy):

    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\nLearned Policy:")
    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------

print("\n")
print("Name : Kishore S")
print("Register Number : 212224230130")

print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)

print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])

print("\nAverage reward over last 1000 episodes:",
      average_reward)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------
window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

print("\n")
print("Name : Kishore S")
print("Register Number : 212224230130")

plt.figure(figsize=(8, 5))

plt.plot(moving_average)

plt.xlabel("Episode")
plt.ylabel("Average Reward")

plt.title("SARSA Learning Curve - FrozenLake")

plt.grid(True)

plt.show()

# -------------------------------------------------
# Close Environment
# -------------------------------------------------
env.close()

```

## Output

#### Q Table :
<img width="434" height="400" alt="image" src="https://github.com/user-attachments/assets/0b3078ee-1bde-4b94-ac21-9cec9ecf893c" />

#### Learned Policy :
<img width="537" height="145" alt="image" src="https://github.com/user-attachments/assets/90a7b048-91f7-4549-9758-9327e8c0d82d" />

#### State Value Fucntion :
<img width="450" height="114" alt="image" src="https://github.com/user-attachments/assets/8182650b-a67b-4fe9-b1d7-abc9e1f2be04" />

#### Plot Learning Curve :
<img width="880" height="580" alt="image" src="https://github.com/user-attachments/assets/920ed279-2cea-41d7-8ee4-f9ec0257e54d" />


## Result

The SARSA control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment.

## Inference

The experiment demonstrates that SARSA can learn an effective policy through an epsilon-greedy exploration strategy. During training, the agent initially explores different actions and gradually exploits actions with higher Q-values as epsilon decreases.


---

