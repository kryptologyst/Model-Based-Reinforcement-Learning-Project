"""Modern replay buffer implementation with type hints and enhanced functionality."""

import random
from collections import deque
from typing import Tuple, List, Optional, Union
import torch
import numpy as np


class ReplayBuffer:
    """Enhanced replay buffer for storing and sampling experience tuples.
    
    This implementation supports both discrete and continuous action spaces,
    includes prioritized experience replay capabilities, and provides efficient
    sampling methods.
    """
    
    def __init__(
        self,
        capacity: int = 10000,
        device: str = "cpu",
        prioritized: bool = False,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001
    ) -> None:
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            device: Device to store tensors on
            prioritized: Whether to use prioritized experience replay
            alpha: Prioritization exponent
            beta: Importance sampling exponent
            beta_increment: Beta increment per sampling
        """
        self.capacity = capacity
        self.device = device
        self.prioritized = prioritized
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        # Storage buffers
        self.states = deque(maxlen=capacity)
        self.actions = deque(maxlen=capacity)
        self.rewards = deque(maxlen=capacity)
        self.next_states = deque(maxlen=capacity)
        self.dones = deque(maxlen=capacity)
        
        # For prioritized experience replay
        if prioritized:
            self.priorities = deque(maxlen=capacity)
            self.max_priority = 1.0
    
    def add(
        self,
        state: Union[np.ndarray, torch.Tensor],
        action: Union[int, float, np.ndarray, torch.Tensor],
        reward: Union[float, np.ndarray, torch.Tensor],
        next_state: Union[np.ndarray, torch.Tensor],
        done: bool = False,
        priority: Optional[float] = None
    ) -> None:
        """Add experience to buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
            priority: Priority for PER (if None, uses max priority)
        """
        # Convert to numpy arrays for storage
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
        if isinstance(reward, torch.Tensor):
            reward = reward.cpu().numpy()
        if isinstance(next_state, torch.Tensor):
            next_state = next_state.cpu().numpy()
            
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        
        if self.prioritized:
            if priority is None:
                priority = self.max_priority
            self.priorities.append(priority)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if len(self.states) < batch_size:
            raise ValueError(f"Not enough experiences in buffer. Have {len(self.states)}, need {batch_size}")
        
        if self.prioritized:
            return self._prioritized_sample(batch_size)
        else:
            return self._uniform_sample(batch_size)
    
    def _uniform_sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Uniform random sampling."""
        indices = random.sample(range(len(self.states)), batch_size)
        
        states = torch.FloatTensor([self.states[i] for i in indices]).to(self.device)
        actions = torch.FloatTensor([self.actions[i] for i in indices]).to(self.device)
        rewards = torch.FloatTensor([self.rewards[i] for i in indices]).to(self.device)
        next_states = torch.FloatTensor([self.next_states[i] for i in indices]).to(self.device)
        dones = torch.BoolTensor([self.dones[i] for i in indices]).to(self.device)
        
        # Ensure actions have correct shape
        if actions.dim() == 1:
            actions = actions.unsqueeze(1)
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(1)
            
        return states, actions, rewards, next_states, dones, indices, torch.ones(batch_size).to(self.device)
    
    def _prioritized_sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Prioritized experience replay sampling."""
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on probabilities
        indices = np.random.choice(len(self.states), batch_size, p=probabilities)
        
        # Calculate importance sampling weights
        weights = (len(self.states) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize weights
        
        # Update beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        states = torch.FloatTensor([self.states[i] for i in indices]).to(self.device)
        actions = torch.FloatTensor([self.actions[i] for i in indices]).to(self.device)
        rewards = torch.FloatTensor([self.rewards[i] for i in indices]).to(self.device)
        next_states = torch.FloatTensor([self.next_states[i] for i in indices]).to(self.device)
        dones = torch.BoolTensor([self.dones[i] for i in indices]).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Ensure actions have correct shape
        if actions.dim() == 1:
            actions = actions.unsqueeze(1)
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(1)
            
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices: List[int], priorities: List[float]) -> None:
        """Update priorities for sampled experiences.
        
        Args:
            indices: Indices of experiences to update
            priorities: New priority values
        """
        if not self.prioritized:
            return
            
        for idx, priority in zip(indices, priorities):
            if idx < len(self.priorities):
                self.priorities[idx] = priority
                self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return len(self.states)
    
    def is_full(self) -> bool:
        """Check if buffer is at capacity."""
        return len(self.states) == self.capacity
    
    def clear(self) -> None:
        """Clear all stored experiences."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()
        if self.prioritized:
            self.priorities.clear()
            self.max_priority = 1.0
