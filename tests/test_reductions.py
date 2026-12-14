import numpy as np
import torch

from lung_colon_hybrid.reductions import ConvAutoencoder, fit_pca


def test_pca_is_fitted_on_training_rows_only():
    rng = np.random.default_rng(0)
    train, test = rng.normal(size=(50, 6)), rng.normal(loc=10, size=(20, 6))
    pca = fit_pca(train, 0.95, 0)
    np.testing.assert_allclose(pca.mean_, train.mean(0))
    pca.transform(test)
    np.testing.assert_allclose(pca.mean_, train.mean(0))


def test_autoencoder_checkpoint_round_trip(tmp_path):
    model = ConvAutoencoder(latent=8, size=32).eval()
    x = torch.rand(2, 3, 32, 32)
    assert model(x).shape == x.shape
    torch.save(model.state_dict(), tmp_path / "ae.pt")
    other = ConvAutoencoder(latent=8, size=32).eval()
    other.load_state_dict(torch.load(tmp_path / "ae.pt", weights_only=True))
    assert torch.equal(model.encoder(x), other.encoder(x))
