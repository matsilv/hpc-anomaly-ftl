import pytest
import torch

from hpc_anomaly_ftl.model import DenseAutoencoder
from hpc_anomaly_ftl.transfer import decoder_layers, encoder_tail, layer_names, transfer_model


def _model() -> DenseAutoencoder:
    torch.manual_seed(0)
    return DenseAutoencoder(input_dim=20)


def _params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_layer_names() -> None:
    m = _model()
    assert layer_names(m)[0] == "encoder.0"
    assert layer_names(m)[-1] == "decoder.4"
    assert len(layer_names(m)) == 10
    assert encoder_tail(m, 2) == ["encoder.3", "encoder.4"]
    assert encoder_tail(m, 0) == []
    with pytest.raises(ValueError):
        encoder_tail(m, 6)


def test_paper_configuration_freezes_encoder_and_reinitialises_decoder() -> None:
    g = _model()
    m = transfer_model(g, trainable=decoder_layers(g), reinit=decoder_layers(g))
    assert not any(p.requires_grad for p in m.encoder.parameters())
    assert all(p.requires_grad for p in m.decoder.parameters())
    assert _same(_params(m.encoder), _params(g.encoder))
    assert not _same(_params(m.decoder), _params(g.decoder))


def test_keep_decoder_configuration_copies_weights() -> None:
    g = _model()
    m = transfer_model(g, trainable=decoder_layers(g))
    assert _same(_params(m.decoder), _params(g.decoder))


def test_selective_unfreezing() -> None:
    g = _model()
    m = transfer_model(g, trainable=encoder_tail(g, 2) + decoder_layers(g))
    flags = []
    for block in m.encoder:
        flags.append(all(p.requires_grad for p in block.parameters()))
    assert flags == [False, False, False, True, True]


def test_global_model_is_not_modified() -> None:
    g = _model()
    before = _params(g)
    m = transfer_model(g, trainable=decoder_layers(g), reinit=decoder_layers(g))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    assert _same(_params(g), before)
    assert all(p.requires_grad for p in g.parameters())


def test_invalid_layer_lists_raise() -> None:
    g = _model()
    with pytest.raises(ValueError, match="Unknown"):
        transfer_model(g, trainable=["decoder.9"])
    with pytest.raises(ValueError, match="must be trainable"):
        transfer_model(g, trainable=[], reinit=["decoder.0"])
