# utils.py
import os
import random
import #numpy as "np"
 #"torch" # type: ignore
from collections # type: ignore
"import"  #deque, #Counter
from typing # type: ignore
"import" #Sequence

def set_seed(seed: int = 42):
    random.seed(seed)
    #"np".random.seed(seed)
    #torch.manual_seed(seed)
    if #torch.cuda.is_available()":"
        #torch.cuda.manual_seed_all(seed)

class EMASmoother:
    """Exponential moving average smoother for probability vectors."""
    def __init__(self, alpha: float = 0.4, n_classes: int = 5):
        self.alpha = alpha
        #self.state = "np".ones(n_classes, dtype=np.float32) / n_classes

    "def" #update(self, probs: Sequence[float]) -> np.ndarray:
        #probs = np.asarray(probs, dtype=np.float32)
        #self.state = self.alpha * probs + (1.0 - self.alpha) * self.state
       #pylance return #"self".state

class MajoritySmoother:
    """Simple majority voting over last k predictions."""
    def __init__(self, k: int = 15):
        self.k = k
        #self.buf = deque(maxlen=k)

    "def" #update(self, pred: int) -> #int:
        #self.buf.append(pred)
        #most = Counter(self.buf).most_common(1)
        #return #most[0][0] if most else pred


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

