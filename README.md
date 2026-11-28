# CliffWalking: Q-Learning and SARSA

A tabular Reinforcement Learning project that implements and compares **Q-learning** and **SARSA** on Gymnasium's `CliffWalking-v1` environment.

The goal is to train an agent to navigate the environment, reach the destination, and avoid falling from the cliff. The project focuses on understanding two Temporal-Difference (TD) control methods and the difference between **off-policy** and **on-policy** learning.

## Project Overview

This project contains two implementations:

- **Q-learning:** An off-policy TD control algorithm that updates action values using the maximum estimated value of the next state.
- **SARSA:** An on-policy TD control algorithm that updates action values using the next action selected by the current policy.

Both implementations use a Q-table and an epsilon-greedy policy to balance exploration and exploitation.

## Environment

The experiments use Gymnasium's `CliffWalking-v1` environment.

| Property | Value |
|---|---:|
| State space | 48 discrete states |
| Action space | 4 discrete actions |
| Q-table dimensions | 48 × 4 |
| Training episodes | 500 |

The agent learns which action to take in each state while navigating toward the goal and avoiding the cliff.

## Algorithms

### Q-learning (Off-policy)

Q-learning uses the maximum estimated action value in the next state to update the current state-action pair:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
\]

The update target is based on the greedy action value of the next state, even when the behaviour policy is exploring.

### SARSA (On-policy)

SARSA uses the value of the next action actually selected by the current policy:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[r + \gamma Q(s',a') - Q(s,a)\right]
\]

SARSA stands for **State, Action, Reward, State, Action**. Since the update uses the action selected by the current policy, it learns with respect to that policy's behaviour.

## Hyperparameters

The same hyperparameter values are used in both notebooks.

| Parameter | Value |
|---|---:|
| Learning rate (\(\alpha\)) | 0.5 |
| Discount factor (\(\gamma\)) | 0.99 |
| Exploration rate (\(\epsilon\)) | 0.1 |
| Training episodes | 500 |
| Initial Q-table values | 0 |
| Action-selection strategy | Epsilon-greedy |

## Evaluation Results

After training, each notebook runs the learned policy greedily by selecting the action with the highest Q-value for the current state.

| Algorithm | Total reward | Episode length |
|---|---:|---:|
| Q-learning | **-13** | **13 steps** |
| SARSA | -17 | 17 steps |

### Observations

- Both learned policies reached the goal in their recorded evaluation episode.
- In these runs, Q-learning reached the goal in fewer steps and received a higher total reward.
- These values come from one recorded greedy evaluation episode per algorithm. They are not averages across multiple episodes or random seeds, so they should not be treated as a definitive performance ranking.

## Key Concepts Demonstrated

- Reinforcement Learning and Markov Decision Processes
- State-action value functions and Q-tables
- Temporal-Difference learning
- Epsilon-greedy exploration and exploitation
- Off-policy learning with Q-learning
- On-policy learning with SARSA
- Policy evaluation in a discrete environment

## Technologies

- Python
- NumPy
- Gymnasium
- Matplotlib
- Jupyter Notebook
