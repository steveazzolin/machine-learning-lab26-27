# LAB3 – Reinforcement Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB3_RL/main.ipynb)

**Notebook:** [`main.ipynb`](main.ipynb) · **Slides:** [`reinforcement_learning.pdf`](../../slides/pdfs/reinforcement_learning.pdf)

In Reinforcement Learning (RL) an **agent** learns by trial and error. It interacts with an **environment** and tries to maximize the total **reward** it collects. In this lab we solve the same control task, **Cart Pole**, with agents of increasing complexity: from a table of values to a neural network, and finally to an agent that learns a model of the world and trains inside its own "dream".

We use [Gymnasium](https://gymnasium.farama.org/), the standard library of RL environments, and [PyTorch](https://pytorch.org/) for the neural networks.

---

## How to Run It

* **Google Colab:** click on the badge above and run the cells from the top. All the required packages (`gymnasium`, `torch`, ...) are pre-installed on Colab. A GPU is not needed: the networks are tiny.
* **Locally:** follow the [Getting Started](../../README.md#getting-started) section of the main README, then open `notebooks/LAB3_RL/main.ipynb` from Jupyter.

This notebook does not need any other file: the environment is provided by Gymnasium.

> To *watch* the agent play in a window, create the environment with `gym.make("CartPole-v1", render_mode="human")`. This only works locally (not on Colab) and requires `pip install "gymnasium[classic-control]"`.

---

## The Task: Cart Pole

<img src="https://gymnasium.farama.org/_images/cart_pole.gif" height="150" />

A pole is attached to a cart moving along a track. The agent must keep the pole upright by pushing the cart left or right.

* **Actions:** push left (0) or push right (1).
* **State:** cart position, cart velocity, pole angle, pole angular velocity (all continuous).
* **Reward:** +1 for each step with the pole up, up to 500 steps.
* **End of an episode:** *terminated* if the pole tilts more than 12° or the cart leaves the track; *truncated* when the 500-step limit is reached.

---

## What You Will Learn

### 1. Tabular Methods: SARSA and Q-learning

Both learn a table $Q(s,a)$, the expected return of taking action $a$ in state $s$. Since Cart Pole states are continuous, we first **discretize** them into bins.

* **SARSA** is *on-policy*: it learns the value of the $\epsilon$-greedy policy the agent actually follows.
* **Q-learning** is *off-policy*: it learns the value of the greedy policy, using $\max_{a'} Q(s',a')$ in the update.

We implement the $\epsilon$-greedy exploration strategy and compare the learning curves of the two agents.

### 2. Deep Q-learning

We replace the table with a **neural network** (as in [Mnih et al., Nature 2015](https://www.nature.com/articles/nature14236)), so no discretization is needed. We build the pieces one by one: the Bellman target turned into a loss, a **replay buffer** to break the correlation between consecutive samples, the Q-network and the training loop. Deep Q-learning learns much faster than the tabular methods, but its training is **unstable**, and we discuss why.

### 3. World Models

All the agents above are **model-free**: to learn that the pole falls, they must drop it many times. Inspired by [Ha & Schmidhuber (2018)](https://worldmodels.github.io), we build a simplified **model-based** agent:

1. **Collect** some real experience $(s_t, a_t, s_{t+1})$.
2. **Train a world model** M that predicts the next state (a regression problem), and check how far its "dreams" drift from reality.
3. **Train a tiny linear controller** C (5 parameters) *entirely inside the dream*, with the cross-entropy method.
4. **Iterate**, refining M with the experience collected by the controller.

Finally, we compare it with Deep Q-learning in terms of **real environment steps**: which agent needs less real experience?

---

## Take-home Exercises (*non-mandatory*)

* Create a .GIF of your best agent (hint: `render_mode="rgb_array"`, `env.render()` and `imageio.mimsave`).
* Add a **target network** to Deep Q-learning (see *Before coding* at the end of the notebook). Does $\gamma = 0.99$ work now?
* World models:
  * Shorten the dream horizon: what happens?
  * **Fool the dream:** stop collecting real data. Compare the dreamed and the real reward.
  * Make the pole longer: how fast does the agent recover?
* Solve a new environment:
  * [`FrozenLake-v1`](https://gymnasium.farama.org/environments/toy_text/frozen_lake/): tabular Q-learning
  * [`CliffWalking-v1`](https://gymnasium.farama.org/environments/toy_text/cliff_walking/): SARSA vs. Q-learning
  * [`MountainCar-v0`](https://gymnasium.farama.org/environments/classic_control/mountain_car/): sparse reward
  * [`Acrobot-v1`](https://gymnasium.farama.org/environments/classic_control/acrobot/): swing up a robot arm
  * [`LunarLander-v3`](https://gymnasium.farama.org/environments/box2d/lunar_lander/): needs `pip install "gymnasium[box2d]"`
* Read [*Playing Atari with Deep Reinforcement Learning*](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf).

---

## References

* R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press 2018 ([free online](http://incompleteideas.net/book/the-book-2nd.html))
* A. G. Barto, R. S. Sutton and C. W. Anderson, *Neuronlike adaptive elements that can solve difficult learning control problems*, IEEE Trans. SMC 1983 (the original Cart Pole)
* V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015 ([paper](https://www.nature.com/articles/nature14236))
* D. Ha and J. Schmidhuber, *World Models*, 2018 ([interactive paper](https://worldmodels.github.io))
* D. Hafner et al., *Mastering diverse control tasks through world models* (DreamerV3), Nature 2025 ([paper](https://www.nature.com/articles/s41586-025-08744-2))
* [Gymnasium documentation](https://gymnasium.farama.org/) and [PyTorch tutorials](https://pytorch.org/tutorials/)
