import math
import unittest

import torch

from smdp_agents.ppo import RolloutBuffer
from smdp_agents.average_rates import (NormalizedExponentialMovingTimeRate,
                                  WeightedHarmonicRate)
from smdp_agents.deep_smart import (
    APO, CumulativeHarmonicDeepSMART, WeightedHarmonicDeepSMART,
    CumulativeWeightedHarmonicDeepSMART, DiscreteRsmartDeepSMART,
    ExperimentalCumulativeWeightedHarmonicDeepSMART,
    ExperimentalWeightedHarmonicDeepSMART, HarmonicDeepSMART,
    RsmartDeepSMART, SmartDeepSMART, SmoothedSmartDeepSMART, duration_profile)

OBS, ACT, T, B = 4, 2, 12, 3


def rollout(agent, obs_dim=OBS, n=T, b=B, tau=2.0, seed=0):
    """A synthetic [T, B] rollout; returns the buffer and the bootstrap value."""
    g = torch.Generator().manual_seed(seed)
    buf = RolloutBuffer()
    for _ in range(n):
        o = torch.randn(b, obs_dim, generator=g)
        a, v, lp = agent.act(o)
        buf.add(o, a, torch.randn(b, generator=g), torch.zeros(b),
                torch.zeros(b), v, lp, time=torch.full((b,), float(tau)))
    return buf, torch.zeros(b)


def stacked(time=None, term=None):
    """The fields of a stacked [T, B] rollout that advantage shaping reads."""
    return {"obs": torch.randn(T, B, OBS), "rew": torch.zeros(T, B),
            "time": torch.full((T, B), 2.0) if time is None else time,
            "term": torch.zeros(T, B) if term is None else term}


class DeepSMARTTests(unittest.TestCase):

    def test_every_variant_updates(self):
        for cls in (APO, RsmartDeepSMART, SmartDeepSMART, HarmonicDeepSMART,
                    WeightedHarmonicDeepSMART, CumulativeHarmonicDeepSMART,
                    CumulativeWeightedHarmonicDeepSMART,
                    ExperimentalWeightedHarmonicDeepSMART,
                    ExperimentalCumulativeWeightedHarmonicDeepSMART,
                    SmoothedSmartDeepSMART):
            agent = cls(OBS, ACT, seed=0)
            buf, bv = rollout(agent)
            stats = agent.update(buf, bv)
            self.assertTrue(math.isfinite(stats["loss"]), cls.__name__)
            self.assertIn("realised_pressure", stats)

    def test_pressure_is_off_during_warmup_then_calibrated(self):
        agent = RsmartDeepSMART(OBS, ACT, seed=0, entropy_pressure=0.05,
                            entropy_warmup_iters=3, pressure_track=False,
                            pressure_boost=False)
        valid = torch.ones(T, B)
        batch = stacked()
        scales = [1.0, 3.0, 2.0]                 # median is 2.0
        for s in scales[:-1]:
            agent.shape_advantage(torch.randn(T, B, generator=torch.Generator().manual_seed(1)) * s, valid, batch)
            self.assertEqual(agent.entropy_loss_coeff, 0.0, "bonus is off during warmup")
        agent.shape_advantage(torch.randn(T, B) * scales[-1], valid, batch)
        self.assertIsNotNone(agent._adv_std_frozen)
        self.assertAlmostEqual(agent.entropy_loss_coeff,
                               0.05 * agent._adv_std_frozen, places=9)

    def test_tracking_holds_the_ratio_as_the_scale_moves(self):
        agent = RsmartDeepSMART(OBS, ACT, seed=0, entropy_pressure=0.05,
                            entropy_warmup_iters=1, pressure_track=True,
                            pressure_track_steps=1.0,   # one iteration = full memory
                            pressure_boost=False)
        valid = torch.ones(T, B)
        batch = stacked()
        base = torch.randn(T, B, generator=torch.Generator().manual_seed(2))
        agent.shape_advantage(base * 10.0, valid, batch)     # freeze at a large scale
        frozen = agent._adv_std_frozen
        agent.shape_advantage(base * 40.0, valid, batch)     # scale grows 4x
        self.assertAlmostEqual(agent.realised_pressure, 0.05, places=6)
        self.assertGreater(agent.entropy_loss_coeff, 0.05 * frozen)

    def test_tracked_coefficient_never_falls_below_the_frozen_floor(self):
        agent = RsmartDeepSMART(OBS, ACT, seed=0, entropy_pressure=0.05,
                            entropy_warmup_iters=1, pressure_track=True,
                            pressure_track_steps=1.0, pressure_boost=False)
        valid = torch.ones(T, B)
        batch = stacked()
        base = torch.randn(T, B, generator=torch.Generator().manual_seed(3))
        agent.shape_advantage(base * 10.0, valid, batch)
        floor = 0.05 * agent._adv_std_frozen
        for _ in range(5):                                   # scale collapses
            agent.shape_advantage(base * 0.01, valid, batch)
        self.assertGreaterEqual(agent.entropy_loss_coeff, floor - 1e-12)

    def test_boost_engages_only_when_the_scale_starves(self):
        # One iteration consumes T*B*tau = 72 environment steps. The time
        # constant must span SEVERAL iterations, or the tracked scale jumps
        # instantly and its running peak never records the healthy level --
        # starvation is relative to that peak, so it could never trigger.
        kw = dict(entropy_pressure=0.05, entropy_warmup_iters=1,
                  pressure_track=True, pressure_track_steps=720.0,
                  pressure_boost=True, boost_efold_steps=720.0)
        valid = torch.ones(T, B)
        batch = stacked()
        base = torch.randn(T, B, generator=torch.Generator().manual_seed(4))

        healthy = RsmartDeepSMART(OBS, ACT, seed=0, **kw)
        for _ in range(40):
            healthy.shape_advantage(base * 10.0, valid, batch)
        self.assertAlmostEqual(healthy.boost, 1.0, places=9)

        starved = RsmartDeepSMART(OBS, ACT, seed=0, **kw)
        for _ in range(20):                       # establish a healthy peak
            starved.shape_advantage(base * 10.0, valid, batch)
        self.assertAlmostEqual(starved.boost, 1.0, places=9)
        for _ in range(40):                       # then the scale collapses
            starved.shape_advantage(base * 0.01, valid, batch)
        self.assertGreater(starved.boost, 1.0)
        self.assertLessEqual(starved.boost, starved.boost_max + 1e-9)

    def test_apo_ignores_the_holding_time(self):
        apo, rsmart = APO(OBS, ACT, seed=0), RsmartDeepSMART(OBS, ACT, seed=0)
        r, t = torch.full((T, B), 1.0), torch.full((T, B), 5.0)
        apo.rho = rsmart.rho = 0.3
        self.assertTrue(torch.allclose(apo.rate_residual(r, t), r - 0.3 * 1.0))
        self.assertTrue(torch.allclose(rsmart.rate_residual(r, t), r - 0.3 * 5.0))

    def test_discrete_variant_runs_and_evaluates_by_argmax(self):
        n_actions = 5
        agent = DiscreteRsmartDeepSMART(OBS, n_actions, seed=0)
        self.assertTrue(agent.discrete)
        buf, bv = rollout(agent)
        stats = agent.update(buf, bv)
        self.assertTrue(math.isfinite(stats["loss"]))
        obs = torch.randn(7, OBS)
        a = agent.eval_act(obs)
        self.assertEqual(tuple(a.shape), (7,))
        self.assertTrue(((a >= 0) & (a < n_actions)).all())
        self.assertTrue(torch.equal(a.long(), agent.net(obs)[0].argmax(-1)))

    def test_continuous_default_is_gaussian(self):
        self.assertFalse(RsmartDeepSMART(OBS, ACT, seed=0).discrete)


class ADriftCenteringTests(unittest.TestCase):
    """The rate error is removed along the duration profile, not as a constant."""

    LAM = 0.9

    def setUp(self):
        g = torch.Generator().manual_seed(5)
        self.time = torch.randint(1, 6, (T, B), generator=g).float()
        self.term = torch.zeros(T, B)
        self.term[4, 1] = 1.0
        self.valid = torch.ones(T, B)
        self.adv = torch.randn(T, B, generator=g)
        self.profile = duration_profile(self.time, 1.0 - self.term,
                                        torch.full((T, B), self.LAM))

    def agent(self, cls=RsmartDeepSMART):
        return cls(OBS, ACT, seed=0, gae_lambda=self.LAM)

    def test_constant_durations_reduce_to_mean_centering(self):
        adv = self.adv + 7.0
        out = self.agent().shape_advantage(adv, self.valid, stacked())
        self.assertTrue(torch.allclose(out, adv - adv.mean(), atol=1e-5))

    def test_a_rate_error_of_any_size_cancels(self):
        batch = stacked(self.time, self.term)
        agent = self.agent()
        exact = agent.shape_advantage(self.adv, self.valid, batch)
        scale = agent.adv_std
        for eps in (0.5, -3.0, 5.0):
            with self.subTest(eps=eps):
                biased = self.adv + eps * self.profile
                out = agent.shape_advantage(biased, self.valid, batch)
                self.assertTrue(torch.allclose(out, exact, atol=1e-3))
                # ...and the scale the entropy pressure reads is as free of it
                self.assertAlmostEqual(agent.adv_std, scale, places=3)
                # subtracting the mean instead would leave the error in
                self.assertFalse(torch.allclose(biased - biased.mean(),
                                                self.adv - self.adv.mean(), atol=0.1))

    def test_the_centred_advantage_sums_to_zero_over_the_valid_entries(self):
        valid = self.valid.clone()
        valid[2, 0] = valid[9, 2] = 0.0
        out = self.agent().shape_advantage(self.adv + 3.0, valid,
                                           stacked(self.time, self.term))
        self.assertAlmostEqual(float(out[valid > 0].sum()), 0.0, places=3)

    def test_the_scale_is_read_from_the_centred_advantage(self):
        agent = self.agent()
        biased = self.adv + 2.0 * self.profile
        out = agent.shape_advantage(biased, self.valid, stacked(self.time, self.term))
        self.assertAlmostEqual(agent.adv_std, float(out.std()), places=5)
        self.assertGreater(float(biased.std()), 2.0 * agent.adv_std)

    def test_apo_centres_on_the_mean_whatever_the_durations(self):
        adv = self.adv + 7.0
        out = self.agent(APO).shape_advantage(adv, self.valid, stacked(self.time))
        self.assertTrue(torch.allclose(out, adv - adv.mean(), atol=1e-5))

    def test_profile_is_constant_when_the_holding_time_is(self):
        profile = duration_profile(torch.full((T, B), 2.0), torch.ones(T, B),
                                   torch.full((T, B), self.LAM))
        self.assertTrue(torch.allclose(profile,
                                       torch.full((T, B), 2.0 / (1.0 - self.LAM)),
                                       rtol=1e-5))

    def test_profile_stops_at_a_termination(self):
        self.assertAlmostEqual(float(self.profile[4, 1]), float(self.time[4, 1]))
        self.assertAlmostEqual(
            float(self.profile[3, 1]),
            float(self.time[3, 1] + self.LAM * self.time[4, 1]), places=5)

    def test_profile_stops_at_the_rollout_edge_when_it_cannot_converge(self):
        profile = duration_profile(self.time, torch.ones(T, B), torch.ones(T, B))
        self.assertTrue(torch.equal(profile[-1], self.time[-1]))
        self.assertTrue(torch.allclose(profile[0], self.time.sum(0)))


class RateEstimatorTests(unittest.TestCase):
    """Each variant feeds the batch to its estimator the way that estimator needs."""

    def test_rho_reduction_per_variant(self):
        reward = torch.tensor([[2.0, -1.0], [4.0, 1.0]])
        duration = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        value = torch.tensor([[3.0, 1.0], [2.0, 2.0]])

        smart = SmartDeepSMART(1, 1, hidden=(2,), rho_lr=0.5)
        smart.update_rho(reward, value, duration)
        self.assertAlmostEqual(smart.rho, 6.0 / 6.0)      # sum r / sum tau
        self.assertEqual(smart.value_bias, 2.0)

        rsmart = RsmartDeepSMART(1, 1, hidden=(2,), rho_lr=0.5)
        rsmart.update_rho(reward, value, duration)
        self.assertAlmostEqual(rsmart.rho,
                               reward.mean().item() / duration.mean().item())

        harmonic = HarmonicDeepSMART(1, 1, hidden=(2,), rho_lr=0.5)
        harmonic.update_rho(reward, value, duration)
        self.assertTrue(math.isfinite(harmonic.rho))

    def test_apo_rate_ignores_duration(self):
        reward = torch.tensor([[2.0, -1.0], [4.0, 1.0]])
        duration = torch.tensor([[7.0, 7.0], [7.0, 7.0]])
        apo = APO(1, 1, hidden=(2,), rho_lr=0.5)
        apo.update_rho(reward, torch.zeros(2, 2), duration)
        self.assertAlmostEqual(apo.rho, reward.mean().item())   # tau == 1


class SmoothedSmartDeepSMARTTests(unittest.TestCase):
    """The deep SmoothedSMART reuses the tabular time-decayed estimator."""

    def build(self):
        return SmoothedSmartDeepSMART(2, 1, hidden=(4,), seed=0, rho_lr=0.2)

    def test_it_is_an_average_reward_variant_fed_per_transition(self):
        agent = self.build()
        self.assertTrue(agent.longrun)
        self.assertEqual(agent.discount, 1.0)
        self.assertEqual(agent.rho_reduce, "none")

    def test_rho_is_the_tabular_time_decayed_estimator(self):
        agent = self.build()
        self.assertIsInstance(agent.time_rate, NormalizedExponentialMovingTimeRate)
        self.assertAlmostEqual(agent.lambda_, -math.log(1 - 0.2))
        reference = NormalizedExponentialMovingTimeRate(0.2)
        for reward, duration in ((4.0, 2.0), (1.0, 0.5), (9.0, 3.0)):
            agent.calc_new_rho(reward, duration, None, None)
            self.assertAlmostEqual(agent.rho, reference.update(reward, duration))

    def test_update_rho_walks_the_batch_transition_by_transition(self):
        agent = self.build()
        reward = torch.tensor([[2.0, 6.0], [4.0, 1.0]])
        duration = torch.tensor([[1.0, 3.0], [2.0, 0.5]])
        agent.update_rho(reward, torch.zeros(2, 2), duration)
        reference = NormalizedExponentialMovingTimeRate(0.2)
        for r, t in zip(reward.reshape(-1).tolist(), duration.reshape(-1).tolist()):
            reference.update(r, t)
        self.assertAlmostEqual(agent.rho, reference.rho)

    def test_it_keeps_the_plain_rate_residual(self):
        agent = self.build()
        agent.rho = 2.0
        residual = agent.rate_residual(torch.tensor([6.0]), torch.tensor([2.0]))
        self.assertAlmostEqual(residual.item(), 2.0)       # 6 - 2*2, unscaled


class ToggleTests(unittest.TestCase):
    """Both changes DeepSMART adds can be switched off independently."""

    def setUp(self):
        self.adv = torch.randn(T, B, generator=torch.Generator().manual_seed(9)) + 4.0
        self.valid = torch.ones(T, B)
        self.batch = stacked()

    def test_a_centering_off_leaves_the_offset(self):
        agent = RsmartDeepSMART(OBS, ACT, seed=0, a_centering=False)
        out = agent.shape_advantage(self.adv.clone(), self.valid, self.batch)
        self.assertGreater(abs(float(out.mean())), 1.0)

    def test_calibrated_pressure_off_keeps_a_fixed_coefficient(self):
        agent = RsmartDeepSMART(OBS, ACT, seed=0, calibrated_pressure=False,
                            entropy_loss_coeff=0.01, entropy_warmup_iters=1)
        for _ in range(3):
            agent.shape_advantage(self.adv.clone(), self.valid, self.batch)
        self.assertEqual(agent.entropy_loss_coeff, 0.01)

    def test_zero_pressure_is_rejected_rather_than_silently_disabling(self):
        with self.assertRaises(ValueError):
            RsmartDeepSMART(OBS, ACT, entropy_pressure=0.0)


class AbsRhoScaledDeepSMARTTests(unittest.TestCase):
    """The |rho| scaling has to reach the GAE residual, not set_target."""

    def build(self):
        return ExperimentalWeightedHarmonicDeepSMART(2, 1, hidden=(4,), seed=0,
                                                 rho_lr=0.3)

    def test_the_residual_is_divided_by_the_magnitude_of_rho(self):
        agent, plain = self.build(), HarmonicDeepSMART(2, 1, hidden=(4,), seed=0)
        reward, duration = torch.tensor([6.0]), torch.tensor([2.0])
        for rho in (2.0, -2.0):
            with self.subTest(rho=rho):
                agent.rho = plain.rho = rho
                self.assertAlmostEqual(agent.rate_residual(reward, duration).item(),
                                       (6.0 - rho * 2.0) / abs(rho))
                self.assertAlmostEqual(plain.rate_residual(reward, duration).item(),
                                       6.0 - rho * 2.0)

    def test_a_zero_rho_falls_back_instead_of_dividing(self):
        agent = self.build()
        self.assertEqual(agent.rho, 0.0)
        self.assertAlmostEqual(
            agent.rate_residual(torch.tensor([6.0]), torch.tensor([2.0])).item(), 6.0)

    def test_the_scaling_reaches_gae_rather_than_being_ignored(self):
        """DeepSMART defines rate_residual and precedes AbsRhoScaledTarget in the MRO,
        so inheriting the mixin alone would silently apply no scaling. This is the
        test that catches that."""
        agent, plain = self.build(), HarmonicDeepSMART(2, 1, hidden=(4,), seed=0)
        args = (torch.tensor([[4.0]]), torch.zeros(1, 1), torch.ones(1, 1),
                torch.tensor([0.0]), torch.tensor([[2.0]]))
        for a in (agent, plain):
            a.discount, a.gae_lambda, a.rho = 1.0, 1.0, 2.0
        self.assertAlmostEqual(agent._gae(*args)[0].item(), 0.0)    # (4 - 4)/2
        self.assertAlmostEqual(plain._gae(*args)[0].item(), 0.0)
        for a in (agent, plain):
            a.rho = 0.5
        self.assertAlmostEqual(agent._gae(*args)[0].item(), 6.0)    # (4 - 1)/0.5
        self.assertAlmostEqual(plain._gae(*args)[0].item(), 3.0)    # 4 - 1

    def test_rho_is_the_reward_weighted_harmonic_estimator(self):
        agent = self.build()
        self.assertIsInstance(agent.hma, WeightedHarmonicRate)
        self.assertEqual(agent.rho_reduce, "none")
        reference = WeightedHarmonicRate(0.3)
        for reward, duration in ((4.0, 2.0), (-1.0, 1.0), (3.0, 2.0)):
            agent.calc_new_rho(reward, duration, None, None)
            self.assertAlmostEqual(agent.rho,
                                   reference.update(reward, duration, reward))


if __name__ == "__main__":
    unittest.main()
