import numpy as np

from core.gym_wrapper import SimVecEnv


def test_cut_off_retries_are_marked_for_bootstrapping():
    env = SimVecEnv(16, retry_share=0.5)
    env.reset()
    cut = whole = 0
    for _ in range(2500):
        _, _, dones, infos = env.step(env.sim.scripted_actions())
        for i in np.flatnonzero(dones):
            result = infos[i]["result"]
            assert infos[i]["TimeLimit.truncated"] == (result["outcome"] == "running")
            cut += result["outcome"] == "running"
            whole += result["retry"] is None
    assert cut > 10
    assert whole > 10
