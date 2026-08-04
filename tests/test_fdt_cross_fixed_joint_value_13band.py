import pytest
import torch

from modules.model.ACA_Net_FdtCrossFixedJointValue_13Band import build_model


def test_fixed_memory_13band_identity_and_shapes():
    model = build_model(feat_channels=8, encoder_depth=1, return_details=True)
    sar = torch.randn(2, 2, 31, 33)
    cloudy = torch.randn(2, 13, 31, 33)
    output = model(sar, cloudy)

    assert output["prediction"].shape == cloudy.shape
    assert output["residual1"].shape == cloudy.shape
    assert output["residual2"].shape == cloudy.shape
    assert output["joint_value1"].data_ptr() == output["joint_value2"].data_ptr()
    torch.testing.assert_close(output["prediction"], cloudy)


def test_model_rejects_non_13band_input():
    model = build_model(feat_channels=8, encoder_depth=1)
    with pytest.raises(ValueError, match="expected SAR/HSI channels 2/13"):
        model(torch.randn(1, 2, 16, 16), torch.randn(1, 6, 16, 16))


def test_two_steps_reach_fixed_value_and_both_stages():
    model = build_model(feat_channels=8, encoder_depth=1, return_details=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(2):
        sar = torch.randn(1, 2, 16, 16)
        cloudy = torch.randn(1, 13, 16, 16)
        target = torch.randn_like(cloudy)
        optimizer.zero_grad()
        loss = (model(sar, cloudy) - target).abs().mean()
        loss.backward()
        optimizer.step()

    for parameter in (
        model.fixed_joint_value.net[0].weight,
        model.stage1_restorer.cross_attention.query.weight,
        model.stage1_restorer.value_down[0].weight,
        model.stage2_restorer.cross_attention.query.weight,
        model.stage2_restorer.value_down[0].weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
