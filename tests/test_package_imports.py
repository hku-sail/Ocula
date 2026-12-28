"""Public package exports and import isolation in a fresh interpreter."""

import subprocess
import sys
from importlib import import_module

import pytest

import ocula


@pytest.mark.parametrize(
    ("entry", "forbidden"),
    [
        ("ocula.models.geometry", "ocula.data"),
        ("ocula.data.source_clock", "ocula.models"),
        ("ocula.training.predictor", "ocula.runtime"),
        ("ocula.models.qwen3", "ocula.robotics"),
        ("ocula.robotics.contracts", "ocula_vla"),
    ],
)
def test_layer_imports(entry, forbidden):
    probe = """
import sys
from importlib import import_module

import_module(sys.argv[1])
for name in (sys.argv[2], "scripts", "ocula.pipeline", "ocula_vla", "integrations"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-B", "-c", probe, entry, forbidden], check=True)


def test_package_exports():
    assert set(ocula.__all__) <= set(dir(ocula))
    for name in ocula.__all__:
        value = getattr(ocula, name)
        assert value is getattr(import_module(value.__module__), name)


@pytest.mark.parametrize(
    "entry",
    [
        "ocula_vla.model.loading",
        "ocula_vla.policy",
        "integrations.robotwin.server",
        "integrations.robotwin.launcher",
    ],
)
def test_vla_integration_boundaries(entry):
    probe = """
from importlib import import_module
import sys

module=sys.argv[1]
import_module(module)
forbidden={"starVLA","sapien","RoboTwin","ocula.pipeline","scripts","integrations.robotwin.task"}
if module.startswith("ocula_vla"):
    forbidden.add("integrations")
assert not forbidden.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", probe, entry], check=True)
