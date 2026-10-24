---
title:
- Machine Learning
subtitle:
- Laboratory on Reinforcement Learning
aspectratio:
- 43
institute:
- University of Trento
author:
- \href{https://samuelebortolotti.github.io/}{Samuele Bortolotti}
- \href{https://steveazzolin.github.io/}{Steve Azzolin}
date:
- 2026-2027
lang: en
section-titles:
- false
theme:
- Copenhagen
colortheme:
- default
navigation:
- horizontal
logo:
- imgs/unitn.pdf
fontsize:
- 10mm

---

# Set-up on Google Colab

Open `main.ipynb` from the [Google Drive folder](https://drive.google.com/drive/folders/1cYExHEdovdkYxZmiV_hcKUVa4FiLgmUw), or scan the QR code.

![QR code to the Google Drive folder](imgs/qr_rl.pdf){ height=1.5in }

No GPU needed: everything runs on the CPU.

---

# Preliminaries (on your PC)

1. Clone the repository:
   [github.com/steveazzolin/machine-learning-lab26-27](https://github.com/steveazzolin/machine-learning-lab26-27)
2. Install the requirements:

```bash
pip install -r requirements.txt
```

3. Open `notebooks/LAB4_RL/main.ipynb`:

```bash
jupyter-notebook
```

---

# A Quick Refresh: the Setting

![](imgs/rl_loop.pdf){ height=1.3in }

Learn a **policy** $\pi: S \to A$ that maximizes the overall (discounted) reward.

---

# Why Is It Hard?

* **Delayed reward**: a good move now may pay off only much later.

* **Exploration vs. exploitation**: follow what looks good, or try something new?

* **No labels**: the agent learns only from its own experience.

---

# Markov Decision Process (MDP)

* States $S$, actions $A$
* Transition model $p(s' \mid s, a)$
* Reward $R(s)$
* Discount factor $\gamma \in [0, 1]$

---

# Utility of a State

The expected discounted reward, following policy $\pi$ from state $s$:

$$
U^{\pi}(s) = \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^{t} R(S_t) \;\middle|\; S_0 = s\right]
$$

---

# Bellman Equation

$$
U(s) = R(s) + \gamma \max_{a \in A} \sum_{s'} p(s' \mid s, a)\, U(s')
$$

\vspace{1em}

Optimal policy:

$$
\pi^{*}(s) = \arg\max_{a \in A} \sum_{s'} p(s' \mid s, a)\, U(s')
$$

---

# Known vs. Unknown Environment

* **Model known**: solve the Bellman equations
  * value iteration, policy iteration

* **Model unknown**: learn from experience
  * this is **Reinforcement Learning**

---

# Temporal Difference (TD) Learning

Observe $s \to s'$, then move $U(s)$ towards the target $r + \gamma U(s')$:

$$
U(s) \leftarrow U(s) + \alpha \big( \underbrace{r + \gamma U(s')}_{\text{target}} - U(s) \big)
$$

No transition model needed!

---

# From $U(s)$ to $Q(s, a)$

To *act* with $U$, we still need $p(s' \mid s, a)$.

Learn the utility of **actions** instead:

$$
\pi^{*}(s) = \arg\max_{a} Q(s, a)
$$

Explore with **$\epsilon$-greedy**: a random action with probability $\epsilon$.

---

# SARSA (on-policy)

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big( r + \gamma\, {\color{red} Q(s', a')} - Q(s, a) \big)
$$

\vspace{1em}

$a'$ is the action the agent **actually takes** in $s'$ ($\epsilon$-greedy).

---

# Q-learning (off-policy)

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big( r + \gamma\, {\color{red} \max_{a'} Q(s', a')} - Q(s, a) \big)
$$

\vspace{1em}

Uses the **best** action in $s'$, whatever the agent does next.

---

# SARSA vs. Q-learning

* **SARSA** learns the value of the policy it follows, exploration included
  * safer, more conservative

* **Q-learning** learns the value of the greedy policy
  * more flexible, can learn from any experience

---

# Scaling Up: Deep Q-learning

A table $Q(s, a)$ does not scale to large or continuous state spaces.

Use a **neural network** $Q_{\theta}(s, a)$, trained on the TD error:

$$
\mathcal{L}(\theta) = \Big( r + \gamma \max_{a'} Q_{\theta}(s', a') - Q_{\theta}(s, a) \Big)^{2}
$$

---

# Making Deep Q-learning Stable

* **Replay buffer**: store transitions, train on random mini-batches
  * consecutive steps are not i.i.d.

* **Target network**: compute the target with a frozen copy of $\theta$
  * otherwise the target moves at every update

[Mnih et al., Nature 2015](https://www.nature.com/articles/nature14236)

---

# Something More Recent: World Models

Learn a **simulator** of the environment: $(s_t, a_t) \to \hat{s}_{t+1}$

![](imgs/rl_dream.pdf){ width=100% }

Train the policy in the **dream**: far fewer real steps.

---

# World Models in Practice

* [Ha & Schmidhuber, 2018](https://worldmodels.github.io): car racing and Doom, from pixels

* [DreamerV3](https://www.nature.com/articles/s41586-025-08744-2) (Nature, 2025): diamonds in Minecraft, trained in imagination

In the notebook: a tiny world model for Cart Pole.

---

# Today: Cart Pole

![](imgs/cartpole.png){ height=0.85in }

* **Actions**: push left (0) or right (1)
* **State**: cart position, velocity, pole angle, angular velocity
* **Reward**: +1 per step with the pole up (max 500)

---

# Gymnasium in Three Lines

[Gymnasium](https://gymnasium.farama.org/): standard environments for RL.

```python
env = gym.make("CartPole-v1")
s, info = env.reset(seed=42)
s, r, terminated, truncated, info = env.step(a)
```

* `terminated`: the pole fell, or the cart left the track
* `truncated`: time limit reached (500 steps)

---

# Lab Outline

1. **SARSA** and **Q-learning** (discretized states)
2. **Deep Q-learning**
3. A **world model** agent
4. Who needs less **real experience**?

---

# Take-home Exercises (*non-mandatory*)

* Create a .GIF of your best agent.
* Add a **target network** to Deep Q-learning. Does $\gamma = 0.99$ work now?
* Solve a new environment (next slide).
* Read [*Playing Atari with Deep RL*](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf).

---

# Take-home: World Models

* Shorten the dream horizon: what happens?
* **Fool the dream**: stop collecting real data. Dream vs. real reward?
* Make the pole longer: how fast does the agent recover?

---

# Suggested Environments

* [`FrozenLake-v1`](https://gymnasium.farama.org/environments/toy_text/frozen_lake/): tabular Q-learning
* [`CliffWalking-v1`](https://gymnasium.farama.org/environments/toy_text/cliff_walking/): SARSA vs. Q-learning
* [`MountainCar-v0`](https://gymnasium.farama.org/environments/classic_control/mountain_car/): sparse reward
* [`Acrobot-v1`](https://gymnasium.farama.org/environments/classic_control/acrobot/): swing up a robot arm
* [`LunarLander-v3`](https://gymnasium.farama.org/environments/box2d/lunar_lander/): needs `gymnasium[box2d]`
