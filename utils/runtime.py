import hashlib
import os
import random

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch


def select_device(gpu):
    """Select a GPU within the devices made visible by the host or scheduler."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    count = torch.cuda.device_count()
    if not 0 <= gpu < count:
        raise ValueError(f"GPU={gpu} is unavailable. Select a visible GPU from 0 to {count - 1}.")
    torch.cuda.set_device(gpu)
    return torch.device("cuda", gpu)


def set_random_seed(seed):
    """Prefer deterministic execution and seed every runtime RNG."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_data_worker(worker_id):
    """Seed Python and NumPy from the deterministic PyTorch worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def state_dict_digest(module):
    """Return a compact content hash for explicit offline diagnostics."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]
