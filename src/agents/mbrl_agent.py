"""Main Model-Based Reinforcement Learning agent implementation."""

import torch
import torch.optim as optim
import numpy as np
import gymnasium as gym
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path

from ..models.dynamics_model import DynamicsModel
from ..agents.policies import RandomPolicy, ModelBasedPolicy, NeuralPolicy
from ..utils.replay_buffer import ReplayBuffer
from ..utils import setup_logging, save_checkpoint, load_checkpoint, EarlyStopping


class MBRLAgent:
    """Model-Based Reinforcement Learning Agent.
    
    This agent learns a dynamics model of the environment and uses it for planning
    and policy improvement. It supports both discrete and continuous action spaces
    and includes state-of-the-art techniques like uncertainty estimation and
    prioritized experience replay.
    """
    
    def __init__(
        self,
        env: gym.Env,
        config: Dict[str, Any],
        device: str = "cpu"
    ) -> None:
        """Initialize MBRL agent.
        
        Args:
            env: Gymnasium environment
            config: Configuration dictionary
            device: Device to run on
        """
        self.env = env
        self.config = config
        self.device = device
        
        # Setup logging
        self.logger = setup_logging(config.get("logging", {}).get("log_dir", "logs"))
        
        # Environment properties
        self.state_dim = env.observation_space.shape[0]
        self.is_discrete = hasattr(env.action_space, 'n')
        self.action_dim = env.action_space.n if self.is_discrete else env.action_space.shape[0]
        
        # Initialize components
        self._initialize_models()
        self._initialize_policies()
        self._initialize_buffer()
        
        # Training state
        self.episode_rewards = []
        self.model_losses = []
        self.training_step = 0
        
        self.logger.info(f"Initialized MBRL agent with state_dim={self.state_dim}, action_dim={self.action_dim}")
    
    def _initialize_models(self) -> None:
        """Initialize dynamics model and optimizer."""
        model_config = self.config.get("model", {})
        
        self.dynamics_model = DynamicsModel(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=model_config.get("hidden_dim", 128),
            num_layers=model_config.get("num_layers", 3),
            dropout=model_config.get("dropout", 0.1),
            uncertainty=model_config.get("uncertainty", False),
            device=self.device
        )
        
        self.model_optimizer = optim.Adam(
            self.dynamics_model.parameters(),
            lr=self.config.get("training", {}).get("learning_rate", 1e-3)
        )
        
        self.logger.info(f"Initialized dynamics model: {self.dynamics_model.get_model_info()}")
    
    def _initialize_policies(self) -> None:
        """Initialize exploration and exploitation policies."""
        # Random policy for exploration
        self.exploration_policy = RandomPolicy(self.env.action_space)
        
        # Model-based policy for exploitation
        planning_config = self.config.get("planning", {})
        self.model_policy = ModelBasedPolicy(
            dynamics_model=self.dynamics_model,
            action_space=self.env.action_space,
            horizon=planning_config.get("horizon", 10),
            num_rollouts=planning_config.get("num_rollouts", 100),
            temperature=planning_config.get("temperature", 1.0),
            device=self.device
        )
        
        # Neural policy for advanced algorithms
        if self.config.get("algorithms", {}).get("use_ppo", False):
            self.neural_policy = NeuralPolicy(
                state_dim=self.state_dim,
                action_dim=self.action_dim,
                hidden_dim=self.config.get("model", {}).get("hidden_dim", 128),
                is_discrete=self.is_discrete,
                device=self.device
            )
        else:
            self.neural_policy = None
    
    def _initialize_buffer(self) -> None:
        """Initialize replay buffer."""
        training_config = self.config.get("training", {})
        
        self.replay_buffer = ReplayBuffer(
            capacity=training_config.get("buffer_size", 10000),
            device=self.device,
            prioritized=training_config.get("prioritized", False)
        )
    
    def collect_experience(self, num_episodes: int, policy: Optional[Any] = None) -> List[float]:
        """Collect experience using specified policy.
        
        Args:
            num_episodes: Number of episodes to collect
            policy: Policy to use (default: exploration policy)
            
        Returns:
            List of episode rewards
        """
        if policy is None:
            policy = self.exploration_policy
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            done = False
            step = 0
            max_steps = self.config.get("environment", {}).get("max_episode_steps", 500)
            
            while not done and step < max_steps:
                # Get action from policy
                action = policy.get_action(state)
                
                # Take step in environment
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                # Store experience
                self.replay_buffer.add(state, action, reward, next_state, done)
                
                # Update state and reward
                state = next_state
                episode_reward += reward
                step += 1
            
            episode_rewards.append(episode_reward)
            
            if episode % 100 == 0:
                self.logger.info(f"Episode {episode}: Reward = {episode_reward:.2f}")
        
        return episode_rewards
    
    def train_dynamics_model(self, num_epochs: int) -> List[float]:
        """Train the dynamics model on collected experience.
        
        Args:
            num_epochs: Number of training epochs
            
        Returns:
            List of training losses
        """
        training_config = self.config.get("training", {})
        batch_size = training_config.get("batch_size", 256)
        
        losses = []
        early_stopping = EarlyStopping(patience=10, min_delta=1e-4)
        
        self.dynamics_model.train()
        
        for epoch in range(num_epochs):
            if len(self.replay_buffer) < batch_size:
                continue
            
            # Sample batch
            states, actions, rewards, next_states, dones, indices, weights = self.replay_buffer.sample(batch_size)
            
            # Forward pass
            pred_next_states, pred_rewards, state_uncertainty, reward_uncertainty = self.dynamics_model(states, actions)
            
            # Compute loss
            loss = self.dynamics_model.compute_loss(
                pred_next_states, pred_rewards, next_states, rewards,
                state_uncertainty, reward_uncertainty
            )
            
            # Weighted loss for prioritized experience replay
            if self.replay_buffer.prioritized:
                loss = (loss * weights).mean()
            
            # Backward pass
            self.model_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.dynamics_model.parameters(), max_norm=1.0)
            self.model_optimizer.step()
            
            losses.append(loss.item())
            
            # Update priorities if using PER
            if self.replay_buffer.prioritized:
                priorities = torch.abs(pred_next_states - next_states).mean(dim=1).detach().cpu().numpy()
                self.replay_buffer.update_priorities(indices, priorities)
            
            # Early stopping
            if epoch > 20 and early_stopping(loss.item(), self.dynamics_model):
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
            
            if epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Loss = {loss.item():.6f}")
        
        self.dynamics_model.eval()
        return losses
    
    def evaluate_policy(self, policy: Any, num_episodes: int = 10) -> Dict[str, float]:
        """Evaluate a policy on the environment.
        
        Args:
            policy: Policy to evaluate
            num_episodes: Number of episodes for evaluation
            
        Returns:
            Dictionary of evaluation metrics
        """
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            max_steps = self.config.get("environment", {}).get("max_episode_steps", 500)
            
            while not done and episode_length < max_steps:
                action = policy.get_action(state, deterministic=True)
                state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        return {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "std_length": np.std(episode_lengths)
        }
    
    def train(self, total_episodes: int) -> Dict[str, List[float]]:
        """Main training loop.
        
        Args:
            total_episodes: Total number of episodes to train
            
        Returns:
            Dictionary of training metrics
        """
        training_config = self.config.get("training", {})
        num_real_episodes = training_config.get("num_real_episodes", 1000)
        num_model_epochs = training_config.get("num_model_epochs", 100)
        
        all_rewards = []
        all_losses = []
        
        # Phase 1: Collect initial experience
        self.logger.info("Phase 1: Collecting initial experience...")
        initial_rewards = self.collect_experience(num_real_episodes)
        all_rewards.extend(initial_rewards)
        
        # Phase 2: Train dynamics model
        self.logger.info("Phase 2: Training dynamics model...")
        model_losses = self.train_dynamics_model(num_model_epochs)
        all_losses.extend(model_losses)
        
        # Phase 3: Iterative improvement
        self.logger.info("Phase 3: Iterative improvement...")
        for iteration in range(total_episodes - num_real_episodes):
            # Collect more experience with current best policy
            if iteration % 100 == 0:
                # Use model-based policy
                new_rewards = self.collect_experience(50, self.model_policy)
            else:
                # Use exploration policy
                new_rewards = self.collect_experience(50, self.exploration_policy)
            
            all_rewards.extend(new_rewards)
            
            # Retrain model periodically
            if iteration % 200 == 0 and iteration > 0:
                self.logger.info(f"Retraining model at iteration {iteration}")
                losses = self.train_dynamics_model(num_model_epochs // 2)
                all_losses.extend(losses)
            
            # Evaluate current policy
            if iteration % 50 == 0:
                eval_metrics = self.evaluate_policy(self.model_policy, num_episodes=5)
                self.logger.info(f"Iteration {iteration}: Mean reward = {eval_metrics['mean_reward']:.2f}")
        
        return {
            "rewards": all_rewards,
            "losses": all_losses
        }
    
    def save(self, filepath: str) -> None:
        """Save agent state.
        
        Args:
            filepath: Path to save file
        """
        checkpoint = {
            "dynamics_model": self.dynamics_model.state_dict(),
            "model_optimizer": self.model_optimizer.state_dict(),
            "config": self.config,
            "training_step": self.training_step,
            "episode_rewards": self.episode_rewards,
            "model_losses": self.model_losses
        }
        
        if self.neural_policy is not None:
            checkpoint["neural_policy"] = self.neural_policy.policy_net.state_dict()
            checkpoint["value_net"] = self.neural_policy.value_net.state_dict()
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Saved agent to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load agent state.
        
        Args:
            filepath: Path to load file from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.dynamics_model.load_state_dict(checkpoint["dynamics_model"])
        self.model_optimizer.load_state_dict(checkpoint["model_optimizer"])
        self.training_step = checkpoint.get("training_step", 0)
        self.episode_rewards = checkpoint.get("episode_rewards", [])
        self.model_losses = checkpoint.get("model_losses", [])
        
        if self.neural_policy is not None and "neural_policy" in checkpoint:
            self.neural_policy.policy_net.load_state_dict(checkpoint["neural_policy"])
            self.neural_policy.value_net.load_state_dict(checkpoint["value_net"])
        
        self.logger.info(f"Loaded agent from {filepath}")
