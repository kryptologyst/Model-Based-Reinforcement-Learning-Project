"""Unit tests for the Model-Based Reinforcement Learning project."""

import pytest
import torch
import numpy as np
import gymnasium as gym
from unittest.mock import Mock, patch

from src.models.dynamics_model import DynamicsModel
from src.agents.policies import RandomPolicy, ModelBasedPolicy, NeuralPolicy
from src.utils.replay_buffer import ReplayBuffer
from src.agents.mbrl_agent import MBRLAgent


class TestDynamicsModel:
    """Test cases for DynamicsModel."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = DynamicsModel(state_dim=4, action_dim=1, device="cpu")
        assert model.state_dim == 4
        assert model.action_dim == 1
        assert model.device == "cpu"
    
    def test_forward_pass(self):
        """Test forward pass."""
        model = DynamicsModel(state_dim=4, action_dim=1, device="cpu")
        state = torch.randn(32, 4)
        action = torch.randn(32, 1)
        
        next_state, reward, state_uncertainty, reward_uncertainty = model(state, action)
        
        assert next_state.shape == (32, 4)
        assert reward.shape == (32, 1)
        assert state_uncertainty is None  # Uncertainty disabled by default
        assert reward_uncertainty is None
    
    def test_forward_pass_with_uncertainty(self):
        """Test forward pass with uncertainty estimation."""
        model = DynamicsModel(state_dim=4, action_dim=1, uncertainty=True, device="cpu")
        state = torch.randn(32, 4)
        action = torch.randn(32, 1)
        
        next_state, reward, state_uncertainty, reward_uncertainty = model(state, action)
        
        assert next_state.shape == (32, 4)
        assert reward.shape == (32, 1)
        assert state_uncertainty.shape == (32, 4)
        assert reward_uncertainty.shape == (32, 1)
        assert torch.all(state_uncertainty > 0)  # Uncertainty should be positive
        assert torch.all(reward_uncertainty > 0)
    
    def test_loss_computation(self):
        """Test loss computation."""
        model = DynamicsModel(state_dim=4, action_dim=1, device="cpu")
        
        pred_next_state = torch.randn(32, 4)
        pred_reward = torch.randn(32, 1)
        true_next_state = torch.randn(32, 4)
        true_reward = torch.randn(32, 1)
        
        loss = model.compute_loss(pred_next_state, pred_reward, true_next_state, true_reward)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0  # Loss should be non-negative


class TestReplayBuffer:
    """Test cases for ReplayBuffer."""
    
    def test_buffer_initialization(self):
        """Test buffer initialization."""
        buffer = ReplayBuffer(capacity=1000, device="cpu")
        assert buffer.capacity == 1000
        assert buffer.device == "cpu"
        assert len(buffer) == 0
    
    def test_add_experience(self):
        """Test adding experience."""
        buffer = ReplayBuffer(capacity=1000, device="cpu")
        
        state = np.array([1, 2, 3, 4])
        action = 0
        reward = 1.0
        next_state = np.array([2, 3, 4, 5])
        done = False
        
        buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == 1
    
    def test_sample_experience(self):
        """Test sampling experience."""
        buffer = ReplayBuffer(capacity=1000, device="cpu")
        
        # Add some experiences
        for i in range(100):
            state = np.random.randn(4)
            action = np.random.randint(0, 2)
            reward = np.random.randn()
            next_state = np.random.randn(4)
            done = np.random.choice([True, False])
            
            buffer.add(state, action, reward, next_state, done)
        
        # Sample batch
        states, actions, rewards, next_states, dones, indices, weights = buffer.sample(32)
        
        assert states.shape == (32, 4)
        assert actions.shape == (32, 1)
        assert rewards.shape == (32, 1)
        assert next_states.shape == (32, 4)
        assert dones.shape == (32,)
        assert len(indices) == 32
        assert weights.shape == (32,)


class TestPolicies:
    """Test cases for policies."""
    
    def test_random_policy(self):
        """Test random policy."""
        env = gym.make("CartPole-v1")
        policy = RandomPolicy(env.action_space)
        
        state = np.random.randn(4)
        action = policy.get_action(state)
        
        assert action in [0, 1]  # CartPole has discrete actions
    
    def test_neural_policy_initialization(self):
        """Test neural policy initialization."""
        policy = NeuralPolicy(state_dim=4, action_dim=2, is_discrete=True, device="cpu")
        
        assert policy.state_dim == 4
        assert policy.action_dim == 2
        assert policy.is_discrete == True
    
    def test_neural_policy_action(self):
        """Test neural policy action selection."""
        policy = NeuralPolicy(state_dim=4, action_dim=2, is_discrete=True, device="cpu")
        
        state = torch.randn(4)
        action = policy.get_action(state)
        
        assert action in [0, 1]  # Should be valid action
    
    def test_neural_policy_value(self):
        """Test neural policy value estimation."""
        policy = NeuralPolicy(state_dim=4, action_dim=2, is_discrete=True, device="cpu")
        
        state = torch.randn(4)
        value = policy.get_value(state)
        
        assert isinstance(value, float)


class TestMBRLAgent:
    """Test cases for MBRLAgent."""
    
    @pytest.fixture
    def mock_config(self):
        """Mock configuration."""
        return {
            "environment": {"name": "CartPole-v1", "max_episode_steps": 500},
            "model": {"hidden_dim": 64, "num_layers": 2, "dropout": 0.1},
            "training": {"learning_rate": 1e-3, "batch_size": 32, "buffer_size": 1000},
            "planning": {"horizon": 5, "num_rollouts": 10, "temperature": 1.0},
            "logging": {"log_dir": "logs"}
        }
    
    def test_agent_initialization(self, mock_config):
        """Test agent initialization."""
        env = gym.make("CartPole-v1")
        agent = MBRLAgent(env, mock_config, device="cpu")
        
        assert agent.state_dim == 4  # CartPole state dimension
        assert agent.action_dim == 1  # CartPole action dimension
        assert agent.is_discrete == True
    
    def test_collect_experience(self, mock_config):
        """Test experience collection."""
        env = gym.make("CartPole-v1")
        agent = MBRLAgent(env, mock_config, device="cpu")
        
        rewards = agent.collect_experience(num_episodes=5)
        
        assert len(rewards) == 5
        assert len(agent.replay_buffer) > 0
    
    def test_train_dynamics_model(self, mock_config):
        """Test dynamics model training."""
        env = gym.make("CartPole-v1")
        agent = MBRLAgent(env, mock_config, device="cpu")
        
        # Collect some experience first
        agent.collect_experience(num_episodes=10)
        
        # Train model
        losses = agent.train_dynamics_model(num_epochs=5)
        
        assert len(losses) > 0
        assert all(isinstance(loss, float) for loss in losses)
    
    def test_evaluate_policy(self, mock_config):
        """Test policy evaluation."""
        env = gym.make("CartPole-v1")
        agent = MBRLAgent(env, mock_config, device="cpu")
        
        # Collect some experience and train model
        agent.collect_experience(num_episodes=10)
        agent.train_dynamics_model(num_epochs=5)
        
        # Evaluate policy
        metrics = agent.evaluate_policy(agent.model_policy, num_episodes=3)
        
        assert "mean_reward" in metrics
        assert "std_reward" in metrics
        assert "mean_length" in metrics
        assert "std_length" in metrics


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training(self):
        """Test end-to-end training process."""
        config = {
            "environment": {"name": "CartPole-v1", "max_episode_steps": 200},
            "model": {"hidden_dim": 32, "num_layers": 2, "dropout": 0.1},
            "training": {"learning_rate": 1e-3, "batch_size": 16, "buffer_size": 500},
            "planning": {"horizon": 3, "num_rollouts": 5, "temperature": 1.0},
            "logging": {"log_dir": "logs"}
        }
        
        env = gym.make("CartPole-v1")
        agent = MBRLAgent(env, config, device="cpu")
        
        # Short training run
        results = agent.train(total_episodes=50)
        
        assert "rewards" in results
        assert "losses" in results
        assert len(results["rewards"]) > 0
        assert len(results["losses"]) > 0
        
        env.close()


if __name__ == "__main__":
    pytest.main([__file__])
