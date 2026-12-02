"""Regression checks for the structured-code experiment interfaces."""
import unittest

import numpy as np

from algorithms.registry import ALGORITHMS, create_policy
from data import load_problem
from storage import make_online_storage_model


class RegistryInterfaceTests(unittest.TestCase):
    def test_experiment_options_reach_every_policy_and_agent(self):
        problem = load_problem(6)
        storage = make_online_storage_model(problem, 0.25)
        for name in ALGORITHMS:
            with self.subTest(name=name):
                policy = create_policy(
                    name,
                    mode="online",
                    seed=7,
                    noise_sigma=0.07,
                    vsocb_oracle="approx",
                    ombsc_confidence_scale=0.25,
                )
                self.assertEqual(policy.noise_sigma, 0.07)
                agent = policy.make_agent(problem, storage, 20, 0.05)
                self.assertEqual(agent.noise_sigma, 0.07)

    def test_ombsc_confidence_scale_is_preserved(self):
        problem = load_problem(6)
        storage = make_online_storage_model(problem, 0.25)
        policy = create_policy("OMBSC", ombsc_confidence_scale=0.25)
        agent = policy.make_agent(problem, storage, 20, 0.05)
        self.assertEqual(policy.confidence_scale, 0.25)
        self.assertEqual(agent.confidence_scale, 0.25)

    def test_vsocb_oracle_modes_and_usage_are_available(self):
        problem = load_problem(6)
        sizes = np.ones(problem.m)
        candidates = set(range(problem.m))
        for mode in ("exact", "approx", "auto"):
            with self.subTest(mode=mode):
                policy = create_policy("VSOCB-Semantic", vsocb_oracle=mode)
                selected = policy.select_cache(
                    problem.p,
                    problem.cost,
                    problem.dist,
                    sizes,
                    2.0,
                    candidates,
                )
                self.assertLessEqual(len(selected), 2)
                self.assertEqual(sum(policy.oracle_usage.values()), 1)


if __name__ == "__main__":
    unittest.main()
