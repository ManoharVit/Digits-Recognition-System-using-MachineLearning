import hashlib

import numpy as np

from digitlab.data import loader


def test_load_checksum_verified_fixture(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "fixture.npz"
    np.savez_compressed(
        archive,
        x_train=np.zeros((60000, 28, 28), dtype=np.uint8),
        y_train=np.arange(60000, dtype=np.int64) % 10,
        x_test=np.zeros((10000, 28, 28), dtype=np.uint8),
        y_test=np.arange(10000, dtype=np.int64) % 10,
    )
    monkeypatch.setattr(loader, "MNIST_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    dataset = loader.load_mnist(archive)
    assert dataset.train_images.shape == (60000, 28, 28)
    assert dataset.test_images.shape == (10000, 28, 28)
    assert not dataset.train_images.flags.writeable
