# Installation and execution

Run commands from the repository root and use fresh output directories.

## Core workflows

Python 3.10 or later is sufficient to recompute the recorded tables and run the
abstract CPU demonstration. Both use the standard library and require no model
credentials or simulation assets.

```bash
python scripts/preflight.py
python evaluation/reproduce_tables.py --output-dir outputs/reproduced_tables
python scripts/run_multi_agent_mission.py \
  --scenario split_after_crossing --controller rule --seed 0 \
  --output outputs/offline_demo
```

The demonstration writes `record.json`, `metrics.json`, `events.jsonl`,
`episode_config.json`, and `replay.html`. Open the HTML file locally. Its
roadmap actions illustrate coordination; physical episodes use Isaac. See
[RESULTS.md](RESULTS.md) for the recorded tables and metric definitions.

The full core test suite also exercises the agent-context and shared-environment
modules, which use NumPy. Install this lightweight dependency before running
those checks:

```bash
python -m pip install -r requirements/core.txt
python -m unittest discover -s tests -v
```

## Isaac environment

Physical simulation uses Python 3.11, Isaac Sim 5.1.0, and Isaac Lab release
2.3.0, with PyTorch 2.7.0 and torchvision 0.22.0 built for the installed CUDA
environment. These follow the original project's installation specification.
The inspected runtime used Python 3.11.15, `isaacsim` distribution 5.1.0.0, and
`isaaclab` distribution 0.47.2. Isaac Lab's release and Python-distribution
versions are separate identifiers.

Install Isaac Sim and Isaac Lab in a dedicated environment using their upstream
instructions, activate that environment, then install the runtime extras:

```bash
python -m pip install -r requirements/isaac-extras.txt
```

The extras record inspected dependencies, including NumPy, Pillow, ONNX Runtime,
HTTPX, OpenCV, Transformers, and video support. They also include Hugging Face
Hub for detector preparation and Matplotlib for exploration figures. This is
a reconstruction aid; Isaac, Omniverse, USD, and PhysX come from the Isaac
installation.

No editable installation or Gym-task registration is required. The live runner
adds the repository root and `source/ddt_lab/` to its import path. The included
source provides runtime configurations, actuator settings, and adapters.

## Robot assets and policies

Obtain authorized copies of the URDF/STL files and three ONNX policies listed
in [ASSETS.md](ASSETS.md), then import them:

```bash
python scripts/import_assets.py \
  --robots-root /path/to/authorized/robots \
  --policies-root /path/to/authorized/policies
```

The importer verifies the recorded hashes before copying to runtime locations.
The public repository retains asset metadata; model files are supplied
separately because redistribution licenses were not provided.
`VEMAC_ROBOT_ROOT` and `VEMAC_POLICY_ROOT` can instead select existing external
trees. Preserve URDF bytes and mesh paths for the capability fingerprints.

## Local semantic detector

The semantic room mission requires a local Grounding DINO checkpoint. Download
the pinned revision explicitly:

```bash
python scripts/prepare_semantic_detector.py \
  --output assets/models/grounding-dino-tiny
python scripts/preflight.py --simulation
```

The model is `IDEA-Research/grounding-dino-tiny`, revision
`a2bb814dd30d776dcf7e30523b00659f4f141c71`. Preparation verifies checkpoint
SHA256 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`.
The download needs internet access; subsequent detector construction uses local
files only. The room scenario selects detector device `cuda:0`, so an NVIDIA
GPU is required even when PhysX uses `--device cpu`.

Default preflight checks the core repository. `--simulation` additionally
checks robot and policy files, simulator dependencies, and the local detector.
It starts no simulator and sends no model requests.

## New mission episodes

Use the launcher in [README.md](../README.md) to inspect a complete command
before starting an episode. The room protocol requires
`configs/capability_catalogue.json`, its task instruction, and scenario. The
catalogue's measured point samples admit the commissioned stair skill.

Language-controlled runs need the selected provider credential through an
environment variable or local assignment file following `.env.example`.
Provider profiles retain the recorded model identifiers; `--model` selects a
different model for a fresh episode. The formal protocol uses
`--model-error-policy hold`, a shared 120-request ceiling, and no automatic
rule takeover. A rule-controlled simulation is a separate baseline.

## Paired exploration

Exploration uses no language-model calls. Prepare scenarios before starting
Isaac:

```bash
python scripts/run_exploration_comparison.py \
  --cases 0 1 2 --duration 120 --wall-limit 900 --gpu 0 \
  --output outputs/exploration_prepared
```

Add `--run` to launch both deployed morphologies for each condition in the
activated Isaac environment. `DDT_ISAAC_PYTHON` and `DDT_ISAAC_ENV` can select
another installed Isaac interpreter and environment. The experiment loads its
frontier runtime from `experiments/paired_exploration/`.

The runner accepts `--start-pose X Y YAW` and `--seed` for additional paired
conditions and records deployment perturbations. The original additional six
conditions allowed 1800 wall-clock seconds per episode with the same
120-second simulation budget. See [PAIRED_EXPLORATION.md](PAIRED_EXPLORATION.md)
for the protocol and [RESULTS.md](RESULTS.md) for all ten recorded conditions.
New runs can differ because mission seeds do not make PhysX rendering,
dynamics, or remote model sampling deterministic.
