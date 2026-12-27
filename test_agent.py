"""Short functional checks using the published controller, not just the saved controls."""
import unittest
import json
from pathlib import Path
import numpy as np
from agent import ACTIONS, Policy, game, play, N

class TestController(unittest.TestCase):
    def setUp(self):
        self.weights=np.load('results/policy.npy')
        self.demo=json.loads(Path('results/demo.json').read_text())

    def test_reference(self):
        self.assertEqual(self.weights.shape,(N,))
        self.assertTrue(np.all(np.isfinite(self.weights)))
        run=play(self.weights,self.demo['seed'],1700,trace=True)
        self.assertEqual(run,self.demo)
        self.assertTrue(run['clear'])
        self.assertEqual(run['kills'],36)
        self.assertEqual(set(run['actions']),set(ACTIONS))

    def test_wave_transition(self):
        env=game(self.demo['seed'],skip=1)
        net=Policy(self.weights)
        self.assertEqual(int(env.getRAM()[17]),36)
        for move in self.demo['actions']:
            self.assertEqual(net.act(env.getRAM().tolist()),move)
            for _ in range(4):
                env.act(move)
        self.assertEqual(int(env.getRAM()[17]),0)
        self.assertFalse(any(env.getRAM()[18:24]))
        for _ in range(240):
            env.act(1)
            ram=env.getRAM()
            if ram[25]==1 and ram[17]==36:
                break
        else:
            self.fail('Next wave did not appear')

    def test_split(self):
        tr=[json.loads(line) for line in Path('training/history.jsonl').read_text().splitlines()]
        train={r['seed'] for g in tr for r in g['runs']}
        val=json.loads(Path('results/validation.json').read_text())
        valid={r['seed'] for g in val['results'].values() for r in g['rows']}
        test=json.loads(Path('results/test.json').read_text())
        seeds={r['seed'] for r in test['NN']['rows']}
        for g in test.values():
            self.assertEqual(seeds,{r['seed'] for r in g['rows']})
        self.assertFalse(train & valid or train & seeds or valid & seeds)
        self.assertTrue(np.array_equal(np.load(f"training/g{val['selected']:03}.npy"),self.weights))

if __name__=='__main__':
    unittest.main()
