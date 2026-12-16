import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from amfl import AMFLClassifier, AMFLConfig, AMFLForecaster


class RecordingLTC(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, inputs, state):
        self.calls.append((inputs.clone(), state.clone()))
        observed = inputs[:, :1]
        return state + torch.cat((observed, -0.5 * observed), dim=-1) + inputs[:, 1:]


class PaperAlignmentTests(unittest.TestCase):
    def test_refinement_matches_equations_for_shared_feedback_and_local_memory(self):
        config = AMFLConfig(
            hidden_size=2,
            memory_slots=2,
            refinement_steps=2,
            beta_im=2.0,
            novelty_threshold=0.5,
            im_update_rate=0.2,
            feedback_rate=0.4,
            gate_threshold=0.25,
            correction_clip=0.7,
        )
        model = AMFLClassifier(1, 2, config).eval()
        model.ltc = RecordingLTC()
        original_slots = torch.tensor([[1.0, 0.25], [-0.25, 1.0]])
        x = torch.tensor([[[0.25], [0.5]], [[0.75], [0.25]], [[0.5], [0.25]]])
        novelty = torch.tensor([1.0, 0.0])
        with torch.no_grad(), patch.object(model, "_novelty", return_value=novelty), patch.object(
            model, "_retrieve", wraps=model._retrieve
        ) as retrieval:
            model.stm.copy_(original_slots)
            output = model(x)

        calls = model.ltc.calls
        steps, batch_size, _ = x.shape
        self.assertEqual(len(calls), config.refinement_steps * steps)
        self.assertEqual(retrieval.call_count, config.refinement_steps + 1)
        zero_state = torch.zeros(batch_size, config.hidden_size)
        expected_z = torch.cat((x.sum(dim=0), -0.5 * x.sum(dim=0)), dim=-1)
        initial_slots = original_slots.expand(batch_size, -1, -1)

        query, slots, beta = retrieval.call_args_list[0].args
        torch.testing.assert_close(query, expected_z)
        torch.testing.assert_close(slots, initial_slots)
        self.assertFalse(slots.requires_grad)
        self.assertEqual(beta, config.beta_im)

        z_unit = expected_z / (expected_z.norm(dim=-1, keepdim=True) + config.eps)
        slots_unit = original_slots / (original_slots.norm(dim=-1, keepdim=True) + config.eps)
        weights = (config.beta_im * (z_unit @ slots_unit.T)).softmax(dim=-1)
        read = weights @ original_slots
        correction = F.layer_norm(read - expected_z, (config.hidden_size,))
        correction = correction * (config.correction_clip / correction.norm(dim=-1, keepdim=True).clamp_min(
            config.correction_clip
        ))
        gate = config.feedback_rate * torch.sigmoid(config.gate_sharpness * (novelty - config.gate_threshold))
        feedback = gate[:, None] * correction * (novelty >= config.novelty_threshold)[:, None]

        for timestep in range(steps):
            torch.testing.assert_close(calls[timestep][0][:, 1:], zero_state)
            torch.testing.assert_close(calls[steps + timestep][0][:, 1:], feedback)
            torch.testing.assert_close(calls[steps + timestep][0][:, :1], x[timestep])
        torch.testing.assert_close(calls[0][1], zero_state)
        torch.testing.assert_close(calls[steps][1], zero_state)

        expected_slots = initial_slots.clone()
        projection = original_slots @ expected_z[0]
        expected_slots[0] += config.im_update_rate * weights[0, :, None] * (
            expected_z[0] - projection[:, None] * original_slots
        )
        torch.testing.assert_close(retrieval.call_args_list[1].args[1], expected_slots)

        final_z, final_slots, final_beta = retrieval.call_args_list[-1].args
        self.assertEqual(final_beta, config.beta_stm)
        torch.testing.assert_close(final_z, expected_z + steps * feedback)
        torch.testing.assert_close(final_slots, initial_slots)
        torch.testing.assert_close(model.stm, original_slots)
        final_unit = final_z / (final_z.norm(dim=-1, keepdim=True) + config.eps)
        final_read = (config.beta_stm * (final_unit @ slots_unit.T)).softmax(dim=-1) @ original_slots
        torch.testing.assert_close(output, model.head(torch.cat((final_z, final_read, final_read - final_z), dim=-1)))

    def test_classifier_entropy_and_forecaster_novelty(self):
        config = AMFLConfig(hidden_size=2)
        classifier = AMFLClassifier(1, 2, config)
        forecaster = AMFLForecaster(1, 2, 1, config)
        z = torch.tensor([[1.0, 2.0]])
        probabilities = classifier.novelty_probe(z).softmax(dim=-1)
        torch.testing.assert_close(classifier._novelty(z, z), -(probabilities * probabilities.log()).sum(dim=-1))
        torch.testing.assert_close(forecaster._novelty(z, z), torch.tensor([0.0]))
        torch.testing.assert_close(forecaster._novelty(z, torch.zeros_like(z)), torch.tensor([1.0]))

    def test_shapes_gradients_and_sequence_local_state(self):
        torch.manual_seed(8)
        config = AMFLConfig(hidden_size=8, memory_slots=4, refinement_steps=4)
        x = torch.randn(5, 3, 2)
        classifier = AMFLClassifier(2, 3, config)
        forecaster = AMFLForecaster(2, 4, 2, config)
        logits, probe_logits = classifier(x, return_auxiliary=True)
        forecasts = forecaster(x)
        self.assertEqual(logits.shape, (3, 3))
        self.assertEqual(probe_logits.shape, (3, 3))
        self.assertEqual(forecasts.shape, (3, 4, 2))

        for model, prediction in ((classifier, logits + probe_logits), (forecaster, forecasts)):
            prediction.square().mean().backward()
            self.assertTrue(torch.isfinite(model.stm.grad).all())
            self.assertGreater(model.stm.grad.abs().max().item(), 0)
            self.assertGreater(model.ltc.sens_W.grad.abs().max().item(), 0)
            with torch.inference_mode():
                model.eval()
                batch_output = model(x)
                model(torch.zeros_like(x))
                torch.testing.assert_close(batch_output, model(x))
                torch.testing.assert_close(batch_output[0:1], model(x[:, :1]))


if __name__ == "__main__":
    unittest.main()
