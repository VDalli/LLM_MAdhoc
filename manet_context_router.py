"""Reference implementation of the context-aware routing layer (Section IV)."""
import json, re, time, queue, threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

PRIORITY = {"critical": 1.0, "high": 0.75, "normal": 0.4, "low": 0.1}  # p_class lookup
DEFAULT = "normal"
PROMPT = ('Classify the priority of this MANET message as critical, high, normal or low. '
          'Reply with JSON only: {{"priority": "<class>", "confidence": <0..1>}}. Message: {msg}')


class LLMUnavailableError(Exception):
    pass


class NoRouteError(Exception):
    pass


class LLMBackend:
    """Invocation interface: wrap a local quantized model or a remote API."""
    def generate(self, prompt: str, timeout_s: float) -> str:
        raise NotImplementedError


def rule_classifier(text: str) -> Tuple[str, float]:
    """Fast path: constant-time keyword rules (also the rule-engine baseline)."""
    t = text.lower()
    if any(k in t for k in ("injur", "medical", "fire", "trapped", "sos")):
        return "critical", 0.6
    if any(k in t for k in ("urgent", "evacuat", "flood")):
        return "high", 0.5
    return DEFAULT, 0.3


def parse_llm_output(raw: str) -> Tuple[str, float]:
    """Algorithm 1: extract and validate (class, confidence); raise ValueError if invalid."""
    m = re.search(r"\{.*?\}", raw, re.S)
    if m is None:
        raise ValueError("no JSON object in LLM output")
    obj = json.loads(m.group(0))
    cls = str(obj["priority"]).strip().lower()
    if cls not in PRIORITY:
        raise ValueError("unknown priority class: " + cls)
    return cls, min(max(float(obj["confidence"]), 0.0), 1.0)


@dataclass
class Neighbor:
    node_id: str
    link_quality: float   # L(n) in [0,1], from the routing protocol
    battery: float        # E(n) in [0,1], residual energy
    dist_to_gw: float     # distance (or hop count) from n to the gateway
    last_seen: float = 0.0


class Topology:
    """Neighbour table refreshed by beacons; entries expire after ttl seconds."""
    def __init__(self, ttl=3.0, d_max=10.0, clock=time.monotonic):
        self.ttl, self.d_max, self.clock = ttl, d_max, clock
        self.table: Dict[str, Neighbor] = {}
        self.lock = threading.Lock()

    def on_beacon(self, nb: Neighbor) -> None:
        nb.last_seen = self.clock()
        with self.lock:
            self.table[nb.node_id] = nb

    def candidates(self) -> List[Neighbor]:
        now = self.clock()
        with self.lock:
            for k in [k for k, v in self.table.items() if now - v.last_seen > self.ttl]:
                del self.table[k]
            return list(self.table.values())


class ContextRouter:
    def __init__(self, topo, llm, alpha=1.0, beta=1.0, gamma=0.5, theta_d=0.75,
                 cache_ttl=30.0, timeout_s=2.0, max_fail=3, cooldown=10.0, clock=time.monotonic):
        self.topo, self.llm, self.clock = topo, llm, clock
        self.alpha, self.beta, self.gamma, self.theta_d = alpha, beta, gamma, theta_d
        self.cache_ttl, self.timeout_s = cache_ttl, timeout_s
        self.max_fail, self.cooldown, self.fails, self.down_until = max_fail, cooldown, 0, 0.0
        self.cache: Dict[tuple, Tuple[str, float, float]] = {}
        self.jobs: "queue.Queue" = queue.Queue(maxsize=64)
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):                      # slow path: never blocks routing
        while True:
            key, text = self.jobs.get()
            if self.clock() < self.down_until:
                continue                    # circuit open: skip LLM calls
            try:
                raw = self.llm.generate(PROMPT.format(msg=text), self.timeout_s)
                cls, conf = parse_llm_output(raw)
                self.cache[key] = (cls, conf, self.clock() + self.cache_ttl)
                self.fails = 0
            except (LLMUnavailableError, TimeoutError, ValueError, KeyError) as exc:
                self.fails += 1             # ValueError also covers JSONDecodeError
                if self.fails >= self.max_fail:
                    self.down_until, self.fails = self.clock() + self.cooldown, 0

    def priority(self, key, text) -> float:
        hit = self.cache.get(key)
        if hit and hit[2] > self.clock():
            cls, conf = hit[0], hit[1]      # cached LLM judgement (predictive cache)
        else:
            cls, conf = rule_classifier(text)       # fast path, available immediately
            try:
                self.jobs.put_nowait((key, text))   # request LLM refinement asynchronously
            except queue.Full:
                pass
        return conf * PRIORITY[cls] + (1 - conf) * PRIORITY[DEFAULT]   # (3)

    def weights(self, p, cands):
        bbar = sum(c.battery for c in cands) / len(cands)
        raw = (self.alpha * p, self.gamma, self.beta * (1 - bbar))      # (5)
        s = sum(raw) or 1.0
        return tuple(r / s for r in raw)                                # (6)

    def route(self, msg_type, src_role, text) -> Tuple[str, Optional[str]]:
        """Algorithm 2: returns (primary next hop, backup next hop or None)."""
        cands = self.topo.candidates()
        if not cands:
            raise NoRouteError("no live neighbours")
        try:
            p = self.priority((msg_type, src_role), text)
            w1, w2, w3 = self.weights(p, cands)
        except Exception:                   # any semantic-layer fault: metric-only routing
            p, w1, w2, w3 = 0.0, 0.0, 0.5, 0.5
        def score(n):                       # (1), (2), (4)
            r = 1 - min(n.dist_to_gw / self.topo.d_max, 1.0)
            return w1 * p * r + w2 * n.link_quality + w3 * n.battery
        ranked = sorted(cands, key=score, reverse=True)
        backup = ranked[1].node_id if p >= self.theta_d and len(ranked) > 1 else None  # (9)
        return ranked[0].node_id, backup
