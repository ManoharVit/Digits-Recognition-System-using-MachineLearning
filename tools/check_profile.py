"""Verify actual imports and small runtime operations in isolated dependency profiles."""

import argparse
import importlib
import importlib.metadata
import importlib.util
import platform


def check(profile: str) -> None:
    modules = {
        "classical": ["numpy", "sklearn", "matplotlib"],
        "training": ["numpy", "tensorflow", "keras", "matplotlib"],
        "inference": ["numpy", "ai_edge_litert.interpreter", "cv2", "PIL"],
        "web": ["fastapi", "uvicorn", "pydantic", "python_multipart"],
    }
    groups = ["inference", "web"] if profile == "runtime" else [profile]
    print(f"Python: {platform.python_version()}, platform: {platform.platform()}")
    for group in groups:
        for name in modules[group]:
            module = importlib.import_module(name)
            print(f"Imported {name}: {getattr(module, '__version__', 'available')}")
    if "classical" in groups:
        neighbors = importlib.import_module("sklearn.neighbors")
        model = neighbors.KNeighborsClassifier(n_neighbors=1)
        model.fit([[0.0], [1.0]], [0, 1])
        assert model.predict([[1.0]]).tolist() == [1]
    if "training" in groups:
        tf = importlib.import_module("tensorflow")
        keras = importlib.import_module("keras")
        assert int(tf.reduce_sum(tf.constant([1, 2])).numpy()) == 3
        model = keras.Sequential([keras.layers.Input((1,)), keras.layers.Dense(1)])
        assert tuple(model(tf.constant([[1.0]])).shape) == (1, 1)
    if "inference" in groups:
        assert importlib.util.find_spec("tensorflow") is None
        assert importlib.util.find_spec("keras") is None
        interpreter = importlib.import_module("ai_edge_litert.interpreter")
        assert callable(interpreter.Interpreter)
        np = importlib.import_module("numpy")
        cv2 = importlib.import_module("cv2")
        assert cv2.cvtColor(np.zeros((2, 2, 3), dtype=np.uint8), cv2.COLOR_BGR2GRAY).shape == (
            2,
            2,
        )
    if "web" in groups:
        fastapi = importlib.import_module("fastapi")
        app = fastapi.FastAPI()
        assert app.openapi()["openapi"]
    print(f"Profile {profile}: PASS")
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"]):
        print(f"{dist.metadata['Name']}=={dist.version}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile", choices=["classical", "training", "inference", "web", "runtime"]
    )
    check(parser.parse_args().profile)


if __name__ == "__main__":
    main()
