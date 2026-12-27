"""Integration checks for the new agent and the packaged measurements."""
import json
from pathlib import Path
import unittest
import numpy as np
from agent import ACTIONS, game
from benchmark import play, MODEL
from pilot import observe, Pilot


class TestPilot(unittest.TestCase):
    def test_showcase_actions(self):
        saved = json.loads(Path('trial/showcase.json').read_text())
        run = play(saved['seed'],trace=True)
        self.assertEqual(run,saved)
        self.assertEqual(run['kills'],108)
        self.assertEqual([m['lives'] for m in run['milestones']], [3]*3)
        self.assertEqual(set(run['actions']),set(ACTIONS))

    def test_following_wave(self):
        env = game(5100021)
        net = Pilot(MODEL)
        for _ in range(2000):
            ram = env.getRAM().tolist()
            if ram[25] == 3 and ram[17] == 36:
                return
            env.act(net.act(ram))
        self.fail("Fourth wave did not start")

    def test_no_overlapping_seeds(self):
        args = json.loads(Path('flight/training.json').read_text())['args']
        training = set(range(args['seed'],args['seed']+args['games']))
        old, current = [json.loads(Path(f'trial/{name}.json').read_text())
                        for name in ('original','pilot')]
        seeds = [r['seed'] for r in current['rows']]
        self.assertEqual(seeds,[r['seed'] for r in old['rows']])
        self.assertEqual(len(set(seeds)),64)
        self.assertFalse(training.intersection(seeds))
        for report in [old,current]:
            for wave, count in enumerate(report['summary']['completed'],1):
                self.assertEqual(sum(r['clears']>=wave for r in report['rows']),count)

    def test_inference(self):
        net = Pilot(MODEL)
        self.assertEqual(net.w.shape,(4,16))
        self.assertEqual(net.v.shape,(16,3))
        env = game(6000011)
        for _ in range(100):
            ram = env.getRAM().tolist()
            self.assertTrue(np.isfinite(observe(ram)).all())
            move = net.act(ram)
            self.assertIn(move,ACTIONS)
            self.assertTrue(np.isfinite(net.h).all())
            env.act(move)


if __name__ == '__main__':
    unittest.main()
