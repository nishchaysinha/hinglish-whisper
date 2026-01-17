"""Utility functions for training setup."""

import random
from typing import Dict, List, Any

import numpy as np
import torch


def set_seed(seed: int):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_first_existing_key(d: Dict[str, Any], keys: List[str]) -> str:
    """
    Find the first key that exists in the dictionary from a list of candidates.
    
    Args:
        d: Dictionary to search
        keys: List of candidate keys to look for
        
    Returns:
        The first key from the list that exists in the dictionary
        
    Raises:
        KeyError: If none of the candidate keys are found
    """
    for k in keys:
        if k in d:
            return k
    raise KeyError(f"None of keys found: {keys}. Available keys={list(d.keys())}")
