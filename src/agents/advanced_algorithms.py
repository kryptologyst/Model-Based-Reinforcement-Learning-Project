"""Advanced reinforcement learning algorithms for model-based RL."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import random
from collections import deque


class RainbowDQN(nn.Module):
    """Rainbow DQN implementation with distributional RL and prioritized experience replay."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        num_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        device: str = "cpu"
    ) -> None:
        """Initialize Rainbow DQN.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
            num_atoms: Number of atoms for distributional RL
            v_min: Minimum value for value distribution
            v_max: Maximum value for value distribution
            device: Device to run on
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.device = device
        
        # Value distribution support
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        self.z = torch.linspace(v_min, v_max, num_atoms).to(device)
        
        # Dueling network architecture
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_atoms)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * num_atoms)
        )
        
        # Noisy layers for exploration
        self.noisy_layers = nn.ModuleList([
            NoisyLinear(hidden_dim, hidden_dim),
            NoisyLinear(hidden_dim, hidden_dim)
        ])
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through Rainbow DQN.
        
        Args:
            state: Input state tensor
            
        Returns:
            Q-value distribution for each action
        """
        features = self.feature_layer(state)
        
        # Apply noisy layers
        for noisy_layer in self.noisy_layers:
            features = noisy_layer(features)
        
        # Value stream
        value = self.value_stream(features)
        
        # Advantage stream
        advantage = self.advantage_stream(features)
        advantage = advantage.view(-1, self.action_dim, self.num_atoms)
        
        # Combine value and advantage
        q_dist = value.unsqueeze(1) + advantage - advantage.mean(dim=1, keepdim=True)
        
        return F.softmax(q_dist, dim=2)
    
    def get_action(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        """Get action using epsilon-greedy or noisy exploration.
        
        Args:
            state: Current state
            epsilon: Epsilon for epsilon-greedy (ignored if using noisy layers)
            
        Returns:
            Selected action
        """
        with torch.no_grad():
            q_dist = self.forward(state)
            q_values = torch.sum(q_dist * self.z, dim=2)
            return torch.argmax(q_values, dim=1).item()
    
    def compute_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        target_net: 'RainbowDQN',
        gamma: float = 0.99
    ) -> torch.Tensor:
        """Compute distributional TD loss.
        
        Args:
            states: Current states
            actions: Actions taken
            rewards: Rewards received
            next_states: Next states
            dones: Done flags
            target_net: Target network
            gamma: Discount factor
            
        Returns:
            Distributional TD loss
        """
        batch_size = states.size(0)
        
        # Current Q-distribution
        current_q_dist = self.forward(states)
        current_q_dist = current_q_dist[range(batch_size), actions]
        
        # Target Q-distribution
        with torch.no_grad():
            next_q_dist = target_net.forward(next_states)
            next_q_values = torch.sum(next_q_dist * self.z, dim=2)
            next_actions = torch.argmax(next_q_values, dim=1)
            next_q_dist = next_q_dist[range(batch_size), next_actions]
            
            # Project target distribution
            target_z = rewards.unsqueeze(1) + gamma * self.z.unsqueeze(0) * (1 - dones.unsqueeze(1))
            target_z = torch.clamp(target_z, self.v_min, self.v_max)
            
            # Compute projection
            b = (target_z - self.v_min) / self.delta_z
            l, u = torch.floor(b).long(), torch.ceil(b).long()
            
            target_dist = torch.zeros_like(next_q_dist)
            target_dist.scatter_add_(1, l, next_q_dist * (u.float() - b))
            target_dist.scatter_add_(1, u, next_q_dist * (b - l.float()))
        
        # Compute KL divergence loss
        loss = -torch.sum(target_dist * torch.log(current_q_dist + 1e-8), dim=1)
        return loss.mean()


class NoisyLinear(nn.Module):
    """Noisy linear layer for exploration."""
    
    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5) -> None:
        """Initialize noisy linear layer.
        
        Args:
            in_features: Input features
            out_features: Output features
            std_init: Initial standard deviation
        """
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        
        # Weight parameters
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        
        # Bias parameters
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        
        # Noise buffers
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self) -> None:
        """Reset parameters."""
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
    
    def reset_noise(self) -> None:
        """Reset noise."""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def _scale_noise(self, size: int) -> torch.Tensor:
        """Scale noise."""
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(input, weight, bias)


class SACAgent:
    """Soft Actor-Critic agent for continuous control."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        device: str = "cpu"
    ) -> None:
        """Initialize SAC agent.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
            lr: Learning rate
            gamma: Discount factor
            tau: Soft update parameter
            alpha: Entropy coefficient
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.device = device
        
        # Networks
        self.actor = SACActor(state_dim, action_dim, hidden_dim).to(device)
        self.critic1 = SACCritic(state_dim, action_dim, hidden_dim).to(device)
        self.critic2 = SACCritic(state_dim, action_dim, hidden_dim).to(device)
        
        # Target networks
        self.target_critic1 = SACCritic(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic2 = SACCritic(state_dim, action_dim, hidden_dim).to(device)
        
        # Copy parameters to target networks
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr)
        
        # Entropy coefficient (learnable)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Get action from actor.
        
        Args:
            state: Current state
            deterministic: Whether to use deterministic action
            
        Returns:
            Selected action
        """
        with torch.no_grad():
            if deterministic:
                _, _, action = self.actor(state)
            else:
                action, _, _ = self.actor(state)
        return action
    
    def update(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor
    ) -> Dict[str, float]:
        """Update SAC networks.
        
        Args:
            states: Current states
            actions: Actions taken
            rewards: Rewards received
            next_states: Next states
            dones: Done flags
            
        Returns:
            Dictionary of loss values
        """
        batch_size = states.size(0)
        
        # Update critics
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor(next_states)
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            target_q = rewards + self.gamma * (1 - dones) * target_q
        
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Update actor
        new_actions, log_probs, _ = self.actor(states)
        q1_new = self.critic1(states, new_actions)
        q2_new = self.critic2(states, new_actions)
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = (self.alpha * log_probs - q_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update entropy coefficient
        alpha_loss = -(self.log_alpha * (log_probs + 1.0).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        self.alpha = self.log_alpha.exp()
        
        # Soft update target networks
        self._soft_update(self.target_critic1, self.critic1)
        self._soft_update(self.target_critic2, self.critic2)
        
        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item()
        }
    
    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        """Soft update target network."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)


class SACActor(nn.Module):
    """SAC Actor network."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        """Initialize SAC actor.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # mean and log_std
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            state: Input state
            
        Returns:
            Tuple of (action, log_prob, mean)
        """
        output = self.network(state)
        mean, log_std = output.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)
        
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        
        x_t = normal.rsample()  # Reparameterization trick
        action = torch.tanh(x_t)
        
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        return action, log_prob, mean


class SACCritic(nn.Module):
    """SAC Critic network."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        """Initialize SAC critic.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            state: Input state
            action: Input action
            
        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=-1)
        return self.network(x)


class TD3Agent:
    """Twin Delayed Deep Deterministic Policy Gradient agent."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_freq: int = 2,
        device: str = "cpu"
    ) -> None:
        """Initialize TD3 agent.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
            lr: Learning rate
            gamma: Discount factor
            tau: Soft update parameter
            policy_noise: Policy noise
            noise_clip: Noise clipping
            policy_freq: Policy update frequency
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.device = device
        
        # Networks
        self.actor = TD3Actor(state_dim, action_dim, hidden_dim).to(device)
        self.critic1 = TD3Critic(state_dim, action_dim, hidden_dim).to(device)
        self.critic2 = TD3Critic(state_dim, action_dim, hidden_dim).to(device)
        
        # Target networks
        self.target_actor = TD3Actor(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic1 = TD3Critic(state_dim, action_dim, hidden_dim).to(device)
        self.target_critic2 = TD3Critic(state_dim, action_dim, hidden_dim).to(device)
        
        # Copy parameters to target networks
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr)
        
        self.total_it = 0
    
    def get_action(self, state: torch.Tensor, add_noise: bool = False) -> torch.Tensor:
        """Get action from actor.
        
        Args:
            state: Current state
            add_noise: Whether to add noise for exploration
            
        Returns:
            Selected action
        """
        with torch.no_grad():
            action = self.actor(state)
            if add_noise:
                noise = torch.randn_like(action) * 0.1
                action = torch.clamp(action + noise, -1, 1)
        return action
    
    def update(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor
    ) -> Dict[str, float]:
        """Update TD3 networks.
        
        Args:
            states: Current states
            actions: Actions taken
            rewards: Rewards received
            next_states: Next states
            dones: Done flags
            
        Returns:
            Dictionary of loss values
        """
        self.total_it += 1
        
        # Update critics
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_actions = (self.target_actor(next_states) + noise).clamp(-1, 1)
            
            target_q1 = self.target_critic1(next_states, next_actions)
            target_q2 = self.target_critic2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + self.gamma * (1 - dones) * target_q
        
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Update actor (delayed)
        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic1(states, self.actor(states)).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # Soft update target networks
            self._soft_update(self.target_actor, self.actor)
            self._soft_update(self.target_critic1, self.critic1)
            self._soft_update(self.target_critic2, self.critic2)
            
            return {
                "critic1_loss": critic1_loss.item(),
                "critic2_loss": critic2_loss.item(),
                "actor_loss": actor_loss.item()
            }
        
        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "actor_loss": 0.0
        }
    
    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        """Soft update target network."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)


class TD3Actor(nn.Module):
    """TD3 Actor network."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        """Initialize TD3 actor.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            state: Input state
            
        Returns:
            Action
        """
        return self.network(state)


class TD3Critic(nn.Module):
    """TD3 Critic network."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        """Initialize TD3 critic.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            state: Input state
            action: Input action
            
        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=-1)
        return self.network(x)
