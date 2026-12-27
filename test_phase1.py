import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from phase1.env import Invaders, shape_reward, vector, STRUCTURED_SIZE
from phase1.episodes import replay, run
from phase1.settings import SEEDS, Config


class PhaseOne(unittest.TestCase):
    def test_spaces(self):
        for obs in ("O1", "O2", "O3"):
            env = Invaders(Config(observation=obs))
            try:
                check_env(env, skip_render_check=True)
                state, info = env.reset(seed=5100021)
                self.assertEqual(env.codes, (0, 1, 4, 3, 12, 11))
                self.assertTrue(env.observation_space.contains(state))
                if obs == "O1":
                    np.testing.assert_allclose(state, env.ale.getRAM()/255)
                elif obs == "O2":
                    self.assertEqual(state.shape, (STRUCTURED_SIZE,))
                    self.assertEqual(state[4:40].sum(), 36)
                    self.assertEqual(state[46:262].sum(), 168)
                else:
                    self.assertEqual((state.shape, info), ((4, 84, 84), {}))
                    after, _, _, _, info = env.step(4)
                    np.testing.assert_array_equal(state[1:], after[:-1])
                    self.assertEqual(info, {})
            finally:
                env.close()

    def test_video_pool_and_skip(self):
        from agent import game
        env = Invaders(Config(observation="O3"), render_mode="rgb_array")
        raw = game(10, skip=1)
        env.reset(seed=10)
        for _ in range(50):
            for j in range(4):
                raw.act(11)
                if j == 2:
                    prev = raw.getScreenRGB().copy()
            env.step(5)
            np.testing.assert_array_equal(env.render(), np.maximum(prev, raw.getScreenRGB()))
        env.close()

    def test_life_rewards_and_game_over(self):
        env = Invaders(Config(actions="A1", reward="R2"))
        env.reset(seed=30000000)
        self.assertEqual(env.codes, (1, 12, 11))
        self.assertEqual(shape_reward(Config(reward="R1"), 30, 0), 1)
        total = losses = 0
        while not env.done:
            _, reward, term, trunc, info = env.step(0)
            total += reward
            losses += info["life_lost"]
            if info["life_lost"] and info["lives"]:
                self.assertFalse(term or trunc)
        self.assertEqual((term, trunc, info["reason"]), (True, False, "game_over"))
        self.assertEqual(losses, 3)
        self.assertEqual((env.score, total), (285, 135))
        env.close()

    def test_clear_and_entry(self):
        env = Invaders()
        env.reset(seed=5100021)
        events = []
        for action in json.loads(Path("trial/showcase.json").read_text())["actions"]:
            _, _, term, trunc, info = env.step(env.codes.index(action))
            self.assertFalse(term or trunc)
            if info["stage_clear"] or info["stage_entered"]:
                events.append((info["stage"], info["stage_clear"]))
        self.assertEqual(events, [(1, True), (2, False), (2, True), (3, False), (3, True)])
        self.assertEqual((env.kills, env.score, env.lives), (108, 1890, 3))
        env.close()

    def test_trace_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.json"
            row = run("B2", 120, Config(max_steps=120), path=p)
            self.assertEqual(row["reason"], "time_limit")
            self.assertEqual(replay(p, capture=lambda frame: None)["score"], row["score"])
            trace = json.loads(p.read_text())
            trace["scores"][9] += 1
            p.write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError, "step 10"):
                replay(p)

    def test_seed_split(self):
        splits = sorted(SEEDS.values(), key=lambda r: r.start)
        self.assertTrue(all(x.stop <= y.start for x, y in zip(splits, splits[1:])))
        self.assertEqual((len(SEEDS["S"]), len(SEEDS["L"])), (100, 30))

    def test_parallel_timeout(self):
        env = vector(2, Config(max_steps=2))
        try:
            obs, _ = env.reset(seed=[11000000, 11000001])
            self.assertEqual(obs.shape, (2, 128))
            env.step([0, 3])
            _, _, terms, truncs, info = env.step([1, 4])
            self.assertTrue(truncs.all() and not terms.any())
            self.assertEqual(info["final_info"]["reason"].tolist(), ["time_limit"]*2)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
