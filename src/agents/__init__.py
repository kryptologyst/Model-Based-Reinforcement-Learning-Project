"""Modern policy implementations for model-based reinforcement learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Union, Dict, Any
from abc import ABC, abstractmethod


class BasePolicy(ABC):
    """Abstract base class for all policies."""
    
    @abstractmethod
    def get_action(self, state: Union[np.ndarray, torch.Tensor], deterministic: bool = False) -> Union[int, np.ndarray]:
        """Get action for given state.
        
        Args:
            state: Current state
            deterministic: Whether to use deterministic action selection
            
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def update(self, *args, **kwargs) -> None:
        """Update policy parameters."""
        pass


class RandomPolicy(BasePolicy):
    """Random policy for exploration."""
    
    def __init__(self, action_space) -> None:
        """Initialize random policy.
        
        Args:
            action_space: Gymnasium action space
        """
        self.action_space = action_space
    
    def get_action(self, state: Union[np.ndarray, torch.Tensor], deterministic: bool = False) -> Union[int, np.ndarray]:
        """Sample random action.
        
        Args:
            state: Current state (ignored for random policy)
            deterministic: Whether to use deterministic action selection (ignored)
            
        Returns:
            Random action
        """
        return self.action_space.sample()
    
    def update(self, *args, **kwargs) -> None:
        """No update needed for random policy."""
        pass


class ModelBasedPolicy(BasePolicy):
    """Policy that uses dynamics model for planning."""
    
    def __init__(
        self,
        dynamics_model: nn.Module,
        action_space,
        horizon: int = 10,
        num_rollouts: int = 100,
        temperature: float = 1.0,
        device: str = "cpu"
    ) -> None:
        """Initialize model-based policy.
        
        Args:
            dynamics_model: Trained dynamics model
            action_space: Gymnasium action space
            horizon: Planning horizon
            num_rollouts: Number of rollouts for planning
            temperature: Temperature for action selection
            device: Device to run on
        """
        self.dynamics_model = dynamics_model
        self.action_space = action_space
        self.horizon = horizon
        self.num_rollouts = num_rollouts
        self.temperature = temperature
        self.device = device
        
        # Check if action space is discrete or continuous
        self.is_discrete = hasattr(action_space, 'n')
        if self.is_discrete:
            self.num_actions = action_space.n
        else:
            self.action_low = torch.FloatTensor(action_space.low).to(device)
            self.action_high = torch.FloatTensor(action_space.high).to(device)
    
    def get_action(self, state: Union[np.ndarray, torch.Tensor], deterministic: bool = False) -> Union[int, np.ndarray]:
        """Get action using model-based planning.
        
        Args:
            state: Current state
            deterministic: Whether to use deterministic action selection
            
        Returns:
            Selected action
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).to(self.device)
        
        if self.is_discrete:
            return self._plan_discrete_action(state, deterministic)
        else:
            return self._plan_continuous_action(state, deterministic)
    
    def _plan_discrete_action(self, state: torch.Tensor, deterministic: bool) -> int:
        """Plan action for discrete action space."""
        state = state.unsqueeze(0)  # Add batch dimension
        
        # Try all possible actions
        action_values = []
        for action in range(self.num_actions):
            action_tensor = torch.FloatTensor([[action]]).to(self.device)
            total_reward = self._rollout(state, action_tensor)
            action_values.append(total_reward)
        
        action_values = torch.FloatTensor(action_values).to(self.device)
        
        if deterministic:
            return torch.argmax(action_values).item()
        else:
            # Softmax action selection
            probs = F.softmax(action_values / self.temperature, dim=0)
            return torch.multinomial(probs, 1).item()
    
    def _plan_continuous_action(self, state: torch.Tensor, deterministic: bool) -> np.ndarray:
        """Plan action for continuous action space."""
        state = state.unsqueeze(0)  # Add batch dimension
        
        best_action = None
        best_value = float('-inf')
        
        # Sample random actions and evaluate them
        for _ in range(self.num_rollouts):
            # Sample random action
            action = torch.rand(self.action_space.shape[0]).to(self.device)
            action = self.action_low + action * (self.action_high - self.action_low)
            action = action.unsqueeze(0)
            
            total_reward = self._rollout(state, action)
            
            if total_reward > best_value:
                best_value = total_reward
                best_action = action
        
        if best_action is None:
            # Fallback to random action
            action = torch.rand(self.action_space.shape[0]).to(self.device)
            action = self.action_low + action * (self.action_high - self.action_low)
            return action.cpu().numpy()
        
        return best_action.squeeze(0).cpu().numpy()
    
    def _rollout(self, state: torch.Tensor, action: torch.Tensor) -> float:
        """Perform rollout using dynamics model.
        
        Args:
            state: Initial state
            action: Initial action
            
        Returns:
            Total discounted reward
        """
        total_reward = 0.0
        current_state = state
        discount = 0.99
        
        for step in range(self.horizon):
            # Predict next state and reward
            next_state, reward, _, _ = self.dynamics_model(current_state, action)
            total_reward += (discount ** step) * reward.item()
            
            # Update state for next step
            current_state = next_state
            
            # Choose next action (random for simplicity)
            if self.is_discrete:
                next_action = torch.randint(0, self.num_actions, (1, 1)).float().to(self.device)
            else:
                next_action = torch.rand(self.action_space.shape[0]).to(self.device)
                next_action = self.action_low + next_action * (self.action_high - self.action_low)
                next_action = next_action.unsqueeze(0)
            
            action = next_action
        
        return total_reward
    
    def update(self, *args, **kwargs) -> None:
        """Update policy (no parameters to update for this policy)."""
        pass


class NeuralPolicy(BasePolicy):
    """Neural network-based policy."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        is_discrete: bool = True,
        device: str = "cpu"
    ) -> None:
        """Initialize neural policy.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
            is_discrete: Whether action space is discrete
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.is_discrete = is_discrete
        self.device = device
        
        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        ).to(device)
        
        # Value network (for actor-critic methods)
        self.value_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(device)
        
        self.optimizer = torch.optim.Adam(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=3e-4
        )
    
    def get_action(self, state: Union[np.ndarray, torch.Tensor], deterministic: bool = False) -> Union[int, np.ndarray]:
        """Get action from policy network.
        
        Args:
            state: Current state
            deterministic: Whether to use deterministic action selection
            
        Returns:
            Selected action
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).to(self.device)
        
        state = state.unsqueeze(0) if state.dim() == 1 else state
        
        with torch.no_grad():
            logits = self.policy_net(state)
            
            if self.is_discrete:
                if deterministic:
                    return torch.argmax(logits, dim=1).item()
                else:
                    probs = F.softmax(logits, dim=1)
                    return torch.multinomial(probs, 1).item()
            else:
                if deterministic:
                    return logits.squeeze(0).cpu().numpy()
                else:
                    # Add noise for exploration
                    noise = torch.randn_like(logits) * 0.1
                    return (logits + noise).squeeze(0).cpu().numpy()
    
    def get_value(self, state: Union[np.ndarray, torch.Tensor]) -> float:
        """Get state value.
        
        Args:
            state: Current state
            
        Returns:
            State value
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).to(self.device)
        
        state = state.unsqueeze(0) if state.dim() == 1 else state
        
        with torch.no_grad():
            value = self.value_net(state)
            return value.item()
    
    def update(self, states: torch.Tensor, actions: torch.Tensor, advantages: torch.Tensor, returns: torch.Tensor) -> Dict[str, float]:
        """Update policy using PPO-style update.
        
        Args:
            states: Batch of states
            actions: Batch of actions
            advantages: Batch of advantages
            returns: Batch of returns
            
        Returns:
            Dictionary of loss values
        """
        # Compute policy loss
        logits = self.policy_net(states)
        if self.is_discrete:
            log_probs = F.log_softmax(logits, dim=1)
            action_log_probs = log_probs.gather(1, actions.long())
        else:
            # For continuous actions, assume Gaussian policy
            mean = logits
            std = torch.ones_like(mean) * 0.1
            dist = torch.distributions.Normal(mean, std)
            action_log_probs = dist.log_prob(actions).sum(dim=1, keepdim=True)
        
        policy_loss = -(action_log_probs * advantages).mean()
        
        # Compute value loss
        values = self.value_net(states)
        value_loss = F.mse_loss(values, returns)
        
        # Total loss
        total_loss = policy_loss + 0.5 * value_loss
        
        # Update
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "total_loss": total_loss.item()
        }
