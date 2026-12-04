import time, json
from manet_context_router import *

class Mock(LLMBackend):
    def __init__(s, delay=0.2, out=None, fail=False): s.delay, s.out, s.fail = delay, out, fail
    def generate(s, prompt, timeout_s):
        time.sleep(s.delay)
        if s.fail: raise LLMUnavailableError("down")
        return s.out or 'Sure! {"priority": "critical", "confidence": 0.95}'

def build(llm):
    t = Topology(ttl=3.0, d_max=10.0)
    t.on_beacon(Neighbor("near_gw_lowbat", 0.6, 0.2, 1.0))
    t.on_beacon(Neighbor("far_highbat", 0.7, 0.9, 8.0))
    t.on_beacon(Neighbor("mid", 0.5, 0.5, 5.0))
    return t, ContextRouter(t, llm)

# 1. parser
assert parse_llm_output('xx {"priority":"High","confidence":1.7} yy') == ("high", 1.0)
for bad in ['no json', '{"priority":"zzz","confidence":.5}', '{"priority":"low"}', '{"priority": low}']:
    try: parse_llm_output(bad); raise SystemExit("should fail: "+bad)
    except (ValueError, KeyError): pass

# 2. fast path is immediate, LLM refinement arrives asynchronously, then cache is used
t, r = build(Mock(delay=0.3))
t0 = time.perf_counter(); first = r.route("alert", "responder", "man injured, medical help"); dt = time.perf_counter()-t0
assert dt < 0.05, dt                      # routing never waits for the LLM
time.sleep(0.6)
assert ("alert","responder") in r.cache
second = r.route("alert", "responder", "man injured, medical help")
print("first", first, "second", second, "route latency ms", round(dt*1000,2))
routine = r.route("status", "sensor", "temp ok")
print("routine", routine)
assert routine[1] is None                  # no dual dispatch for routine traffic
assert second[1] is not None               # dual dispatch for critical traffic

# 3. failing LLM: circuit breaker opens, routing keeps working
t, r = build(Mock(delay=0.01, fail=True))
for i in range(6):
    r.route("m%d"%i, "x", "hello"); time.sleep(0.05)
assert r.down_until > 0
print("breaker open, route:", r.route("z", "x", "hello"))

# 4. malformed output counts as failure, no crash
t, r = build(Mock(delay=0.01, out="I think it is urgent"))
r.route("q","x","hello"); time.sleep(0.1); assert r.fails >= 1

# 5. beacon expiry and empty topology
t = Topology(ttl=0.1); t.on_beacon(Neighbor("a",1,1,1)); time.sleep(0.2)
r = ContextRouter(t, Mock())
try: r.route("a","b","c"); raise SystemExit("expected NoRouteError")
except NoRouteError: pass
print("ALL TESTS PASSED")
