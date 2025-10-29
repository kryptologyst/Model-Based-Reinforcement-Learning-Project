# Model-Based Reinforcement Learning Project

A comprehensive implementation of Model-Based Reinforcement Learning (MBRL) with state-of-the-art techniques, clean architecture, and interactive visualization.

## Features

- **Modern Architecture**: Residual connections, dropout, layer normalization
- **Uncertainty Estimation**: Optional uncertainty quantification for better planning
- **Multiple Algorithms**: Support for PPO, SAC, TD3, and Rainbow DQN
- **Flexible Environments**: Works with discrete and continuous action spaces
- **Interactive UI**: Streamlit dashboard for training and analysis
- **Comprehensive Logging**: TensorBoard and Weights & Biases integration
- **Checkpoint System**: Save and load training progress
- **Type Hints**: Full type annotation for better code quality
- **Testing**: Unit tests for core components

## 📁 Project Structure

```
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── mbrl_agent.py      # Main MBRL agent
│   │   └── policies.py        # Policy implementations
│   ├── models/
│   │   ├── __init__.py
│   │   └── dynamics_model.py  # Dynamics model with uncertainty
│   ├── utils/
│   │   ├── __init__.py
│   │   └── replay_buffer.py   # Enhanced replay buffer
│   └── envs/                  # Custom environments
├── config/
│   └── default.yaml          # Configuration file
├── notebooks/                # Jupyter notebooks
├── tests/                    # Unit tests
├── logs/                     # Training logs
├── checkpoints/              # Model checkpoints
├── train.py                  # Main training script
├── app.py                    # Streamlit UI
├── requirements.txt          # Dependencies
├── .gitignore               # Git ignore file
└── README.md                # This file
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Model-Based-Reinforcement-Learning-Project.git
   cd Model-Based-Reinforcement-Learning-Project
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Command Line Training

Train a model-based RL agent on CartPole:

```bash
python train.py --env CartPole-v1 --episodes 2000 --device auto
```

### Interactive Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

### Jupyter Notebooks

Explore the project interactively:

```bash
jupyter notebook notebooks/
```

## Usage Examples

### Basic Training

```python
from src.agents.mbrl_agent import MBRLAgent
from src.utils import load_config
import gymnasium as gym

# Load configuration
config = load_config("config/default.yaml")

# Create environment
env = gym.make("CartPole-v1")

# Create agent
agent = MBRLAgent(env, config, device="cpu")

# Train agent
results = agent.train(episodes=2000)

# Evaluate
eval_results = agent.evaluate_policy(agent.model_policy, num_episodes=10)
print(f"Mean reward: {eval_results['mean_reward']:.2f}")
```

### Custom Configuration

```python
config = {
    "environment": {"name": "MountainCar-v0", "max_episode_steps": 200},
    "model": {
        "hidden_dim": 256,
        "num_layers": 4,
        "dropout": 0.2,
        "uncertainty": True
    },
    "training": {
        "learning_rate": 1e-4,
        "batch_size": 128,
        "buffer_size": 20000
    },
    "planning": {
        "horizon": 15,
        "num_rollouts": 200,
        "temperature": 0.5
    }
}
```

### Advanced Features

```python
# Enable prioritized experience replay
config["training"]["prioritized"] = True

# Enable uncertainty estimation
config["model"]["uncertainty"] = True

# Use neural policy with PPO
config["algorithms"]["use_ppo"] = True

# Enable logging
config["logging"]["tensorboard"] = True
config["logging"]["wandb"] = True
```

## 🔧 Configuration

The project uses YAML configuration files. Key parameters:

### Environment Settings
- `name`: Environment name (CartPole-v1, MountainCar-v0, etc.)
- `max_episode_steps`: Maximum steps per episode
- `render_mode`: Rendering mode ("human", "rgb_array", None)

### Model Settings
- `hidden_dim`: Hidden layer dimension
- `num_layers`: Number of hidden layers
- `dropout`: Dropout rate
- `uncertainty`: Enable uncertainty estimation

### Training Settings
- `learning_rate`: Learning rate for optimizer
- `batch_size`: Training batch size
- `buffer_size`: Replay buffer size
- `prioritized`: Enable prioritized experience replay

### Planning Settings
- `horizon`: Planning horizon
- `num_rollouts`: Number of rollouts for planning
- `temperature`: Temperature for action selection

## Supported Environments

| Environment | Type | Description |
|-------------|------|-------------|
| CartPole-v1 | Discrete | Balance a pole on a cart |
| MountainCar-v0 | Discrete | Drive a car up a mountain |
| Acrobot-v1 | Discrete | Swing up an acrobot |
| LunarLander-v2 | Discrete | Land a spacecraft |
| Pendulum-v1 | Continuous | Swing up a pendulum |
| BipedalWalker-v3 | Continuous | Walk with a bipedal robot |

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Monitoring and Logging

### TensorBoard

```bash
tensorboard --logdir logs/
```

### Weights & Biases

Set your W&B API key:

```bash
export WANDB_API_KEY=your_api_key
```

Then enable W&B in your config:

```yaml
logging:
  wandb: true
  wandb_project: "mbrl-project"
```

## Checkpoint System

### Save Checkpoint

```python
agent.save("checkpoints/my_model.pth")
```

### Load Checkpoint

```python
agent.load("checkpoints/my_model.pth")
```

### Resume Training

```bash
python train.py --load-checkpoint checkpoints/my_model.pth --episodes 1000
```

## Advanced Techniques

### Uncertainty Estimation

Enable uncertainty estimation for better planning:

```python
config["model"]["uncertainty"] = True
```

### Prioritized Experience Replay

Improve sample efficiency:

```python
config["training"]["prioritized"] = True
```

### Distributional RL

Use Rainbow DQN for discrete environments:

```python
config["algorithms"]["use_rainbow_dqn"] = True
```

### Continuous Control

Use SAC or TD3 for continuous environments:

```python
config["algorithms"]["use_sac"] = True
config["algorithms"]["use_td3"] = True
```

## Research Background

Model-Based Reinforcement Learning learns a model of the environment dynamics and uses it for planning. Key advantages:

- **Sample Efficiency**: Uses synthetic rollouts to reduce real environment interactions
- **Planning**: Can plan multiple steps ahead using the learned model
- **Uncertainty**: Can estimate prediction uncertainty for robust planning
- **Transfer**: Learned models can transfer to similar environments

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest tests/`
6. Commit your changes: `git commit -am 'Add feature'`
7. Push to the branch: `git push origin feature-name`
8. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI Gym/Gymnasium for the environment interface
- PyTorch for the deep learning framework
- Stable-Baselines3 for RL algorithm implementations
- Streamlit for the interactive dashboard
- The RL research community for foundational work

## Future Work

- [ ] Multi-agent environments
- [ ] Hierarchical RL integration
- [ ] Meta-learning capabilities
- [ ] Real-world robot deployment
- [ ] Advanced visualization tools
- [ ] Distributed training support


# Model-Based-Reinforcement-Learning-Project
