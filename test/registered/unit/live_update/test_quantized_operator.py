"""CPU checks for the input contract and pre-launch refusal paths."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.live_update.cuda_graph import driver, quantized
from sglang.srt.live_update.cuda_graph.quantized_domain import (
    InputDomain,
    Routing,
    TensorDomain,
)
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.region_record import _frozen_region_site
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestInputDomain(CustomTestCase):
    def test_routing(self):
        for tokens, experts, k, block in ((1, 8, 2, 32), (16, 4, 4, 8), (71, 3, 2, 16)):
            route = Routing(tokens, experts, k, block)
            weights, ids, blocks, count = route.sample("cpu", 5)
            self.assertEqual(count.item(), route.padded)
            self.assertEqual(ids.numel(), count.item())
            self.assertEqual(blocks.numel() * block, count.item())
            self.assertTrue((weights > 0).all())
            torch.testing.assert_close(weights.sum(dim=1), torch.ones(tokens))
            valid = tokens * k
            assignments = {}
            for i, slot in enumerate(ids.tolist()):
                if slot != valid:
                    expert = blocks[i // block].item()
                    self.assertEqual(expert, (slot + 5) % experts)
                    self.assertNotIn(slot, assignments)
                    assignments[slot] = expert
            self.assertEqual(sorted(assignments), list(range(valid)))
            for token in range(tokens):
                self.assertEqual(len({assignments[token * k + j] for j in range(k)}), k)

    def test_private_finite_inputs(self):
        for dtype in (torch.int8, torch.float8_e4m3fn):
            domain = InputDomain(
                (
                    TensorDomain((17, 32), torch.bfloat16),
                    TensorDomain((4, 16, 32), dtype, "quantized"),
                    TensorDomain((4, 16), torch.float32, "scale", scale_for=1),
                    TensorDomain((17,), torch.int32, "index", 7),
                ),
                Routing(17, 4, 2, 16),
            )
            rng = torch.random.get_rng_state()
            args = domain.sample("cpu", 1)
            other = domain.sample("cpu", 8)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertEqual(
                tuple((tuple(t.shape), t.dtype) for t in args), domain.layout()
            )
            self.assertTrue(all(t.is_contiguous() for t in args))
            for a, b in zip(args, other, strict=True):
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
            self.assertFalse(torch.equal(args[1].float(), other[1].float()))
            self.assertTrue((args[1].float().abs() <= 15).all())
            self.assertTrue((args[2] > 0).all() and torch.isfinite(args[2]).all())
            self.assertTrue(((0 <= args[3]) & (args[3] < 7)).all())

    def test_reject_unsupported_or_inconsistent_domains(self):
        for values in ((0, 3, 2, 16), (1, 2, 3, 16), (1, 3, 2, 0), (2**30, 2, 2, 32)):
            with self.assertRaises(ValueError):
                Routing(*values)
        for args in (
            ((4,), torch.int8),
            ((4,), torch.int32, "index"),
            ((4,), torch.int32, "index", 0),
            ((4,), torch.int32, "index", 2**31),
            ((4,), torch.float32, "scale"),
            ((4,), torch.float16, "quantized"),
            ((0,), torch.bfloat16),
        ):
            with self.assertRaises(ValueError):
                TensorDomain(*args)
        q = TensorDomain((3, 16), torch.int8, "quantized")
        scale = TensorDomain((3,), torch.float32, "scale", scale_for=0)
        for inputs in (
            (),
            (q,),
            (q, q, scale),
            (q, scale, scale),
            (q, replace(scale, shape=(2,))),
            (q, replace(scale, scale_for=2)),
        ):
            with self.assertRaises(ValueError):
                InputDomain(inputs)
        with self.assertRaisesRegex(ValueError, "routing"):
            InputDomain((q, scale), Routing(3, 4, 2, 16))


class TestDomainCoverage(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.graph = object()
        self.domain = InputDomain((TensorDomain((4,), torch.int32, "index", 32),))
        self.site = _frozen_region_site(
            "local",
            (1,),
            (TensorMeta(256, (4,), (1,), torch.int32, 0),),
            (TensorMeta(512, (4,), (1,), torch.float32, 0),),
        )
        self.entry = SimpleNamespace(
            graph=lambda: self.graph,
            template=42,
            sites=[self.site],
            record_errors={},
            stale="",
        )
        self.kernels = self.enterContext(patch.object(driver, "kernel_nodes"))
        self.kernels.return_value = [SimpleNamespace(node=1, name="kernel")]

    def inventory(self, *domains):
        return quantized._inventory("local", [self.entry], {self.graph: domains}, 0)

    def test_multiplicity_and_ambiguity(self):
        self.entry.sites.append(replace(self.site, nodes=(2,)))
        self.kernels.return_value.append(SimpleNamespace(node=2, name="kernel"))
        with self.assertRaises(GraphUpdateRefused):
            self.inventory(self.domain)
        signatures, unique = self.inventory(self.domain, self.domain)
        self.assertEqual(len(signatures), 2)
        self.assertEqual(len(unique), 1)
        other = InputDomain((replace(self.domain.inputs[0], limit=8),))
        with self.assertRaisesRegex(GraphUpdateRefused, "ambiguous"):
            self.inventory(self.domain, other)

    def test_unrecorded_launch_or_missing_graph(self):
        with self.assertRaises(GraphUpdateRefused):
            quantized._inventory("local", [], {self.graph: (self.domain,)}, 0)
        with self.assertRaises(GraphUpdateRefused):
            quantized._inventory("local", [self.entry], {}, 0)
        self.kernels.return_value.append(SimpleNamespace(node=2, name="kernel"))
        with self.assertRaisesRegex(GraphUpdateRefused, "unrecorded"):
            self.inventory(self.domain)

    def test_reject_stale_boundary(self):
        for site in (
            replace(self.site, nodes=(2,)),
            replace(self.site, region_signature="stale"),
            replace(self.site, args=(replace(self.site.args[0], device_index=1),)),
            replace(self.site, args=(replace(self.site.args[0], stride=(2,)),)),
        ):
            self.entry.sites = [site]
            with self.assertRaises(GraphUpdateRefused):
                self.inventory(self.domain)
        self.entry.sites = [self.site]
        self.entry.record_errors["local"] = "missed capture"
        with self.assertRaises(GraphUpdateRefused):
            self.inventory(self.domain)

    def test_unknown_locality_rejected_before_probe(self):
        with self.assertRaises(GraphUpdateRefused):
            quantized.prepare_domain_operator(
                "local",
                self.fail,
                self.fail,
                None,
                {},
                communication=KernelCommunication.UNKNOWN,
            )

    def test_poison_and_input_isolation(self):
        # Only the CUDA metadata check is substituted. Exercise the eager
        # canary with real CPU storage and a previously unwritten zero.
        sample = (torch.arange(8, dtype=torch.float32),)

        def partial(x, *, out):
            out[0][1:].copy_(-x[1:])

        def mutating(x, *, out):
            out[0].copy_(x.neg_())

        with patch.object(quantized, "region_site", return_value=self.site):
            for candidate in (partial, mutating):
                with self.assertRaisesRegex(GraphUpdateRefused, "eager out"):
                    quantized._warm(
                        "local",
                        torch.neg,
                        candidate,
                        sample,
                        self.site.region_signature,
                    )
                torch.testing.assert_close(
                    sample[0], torch.arange(8, dtype=torch.float32)
                )


if __name__ == "__main__":
    unittest.main()
