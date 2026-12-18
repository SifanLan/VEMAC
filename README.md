# VEMAC: Flexible-Topology Multi-Agent Collaboration

Research implementation of **VEMAC: A Flexible-Topology Multi-Agent
Collaboration Framework for Reconfigurable Embodied Systems**.

VEMAC couples physical reconfiguration with agent organization. A persistent
Main agent coordinates tasks; A/B or AB workers become active after physical
configuration confirmation. Shared environment records and structured task
handover preserve progress across split–merge cycles.

This repository provides the implementation, configurations, and recorded data
for nine mission trials and ten paired exploration conditions. Result-table
reproduction and an abstract coordination demonstration use the Python standard
library. New physical episodes require Isaac, authorized robot and policy
assets, and a local detector model.

## Start here

```bash
git clone https://github.com/SifanLan/VEMAC.git
cd VEMAC
python -m evaluation.reproduce_tables --output-dir results
```

| Goal | Command | Requirements |
| --- | --- | --- |
| Recompute recorded result tables | `python -m evaluation.reproduce_tables --output-dir results` | Python 3.10+; standard library |
| Run an abstract coordination example | `python scripts/run_multi_agent_mission.py --scenario split_after_crossing --controller rule --seed 0 --output outputs/offline_demo` | Python 3.10+; no API or GPU |
| Check core repository files | `python scripts/preflight.py` | Python 3.10+; no network |
| Prepare a paper-protocol mission command | `python scripts/run_paper_mission.py --provider gpt --seed 0` | Python 3.10+; prepare only |
| Execute that mission | Add `--run` to the preceding command | Isaac, imported assets, local detector, provider credential |
| Prepare paired exploration | `python scripts/run_paired_exploration.py --condition 1 --output outputs/pair_01` | Prepare only; `--run` requires the simulation environment and assets |

Run commands from the repository root and use fresh output directories. The
abstract example illustrates the coordination interface with roadmap kinematics.
The paper's physical mission uses the Isaac entry point.

## Result reproduction

```bash
python -m evaluation.reproduce_tables --output-dir results
python -m pip install -r requirements/core.txt
python -m unittest discover -s tests -v
```

The evaluator reads the bundled measurements and emits CSV and JSON tables. It
reproduces the 71.24% versus 83.92% mean coverage comparison and the nine-run
mission table, including completion, timing, and inference accounting. See
[metric definitions and expected values](docs/RESULTS.md).

The agent-context and shared-environment checks additionally use NumPy through
`requirements/core.txt`. They make no model calls and require no simulator.

## Physical simulation

Follow [the installation guide](docs/INSTALLATION.md) for the Python 3.11,
Isaac Sim 5.1, and Isaac Lab 2.3.0 environment. Supply the robot URDF/STL files
and three locomotion ONNX networks from authorized local copies; their hashes
and source locations are retained in the repository. See
[asset requirements and import instructions](docs/ASSETS.md).

```bash
python scripts/import_assets.py \
  --robots-root /path/to/authorized/robots \
  --policies-root /path/to/authorized/policies
python scripts/prepare_semantic_detector.py --output assets/models/grounding-dino-tiny
python scripts/preflight.py --simulation
```

Detector preparation downloads the pinned external model. Default preflight
checks the core repository; `--simulation` also requires simulation assets and
dependencies. Preflight starts no simulator or model request.

Credentials are supplied through environment variables or a local assignment
file following `.env.example`. The launcher reads literal values without shell
evaluation, never prints them, and forwards only the selected provider's key.

```bash
# Inspect the command before execution.
python scripts/run_paper_mission.py --provider gpt --seed 0 --output outputs/gpt_seed0

# Execute a fresh physical episode with model calls.
python scripts/run_paper_mission.py --provider gpt --seed 0 --output outputs/gpt_seed0 \
  --env-file .env --run
```

Provider profiles retain the recorded model identifiers. Availability and model
sampling depend on the provider service. Use `--model` to record a different
selection for a fresh episode. The protocol shares a 120-request budget across
Main and workers, with no rule takeover in model episodes. Controller execution
continues between model decisions.

For the original nine-run order, use seeds 0, 1, and 2 with provider orders
`gpt,qwen,deepseek`, `qwen,deepseek,gpt`, and `deepseek,gpt,qwen`, respectively.
The continuous scene uses common-frame poses, declared support-height
references, and a surveyed stair skill. Reconfiguration checks measured docking
and separation before mapping the confirmed configuration between articulation
assets. These settings are retained in the protocol and source.

## Repository map

| Directory | Contents |
| --- | --- |
| `mission_sim/` | Mission framework, prompts, task handover, shared environment, perception, planning, skill admission, execution, and evaluation |
| `source/ddt_lab/` | Runtime robot configurations, policy adapters, and robot asset manifest |
| `assets/policies/` | Policy identities, source locations, and interfaces; imported ONNX files remain local |
| `configs/`, `scenarios/` | Mission protocol, capability evidence, scenes, instructions, and paired conditions |
| `experiments/paired_exploration/` | Frontier runtime for the paired deployment experiment |
| `evaluation/`, `data/` | Table evaluator and all nine mission / ten paired records |
| `scripts/`, `tests/` | Launchers, asset preparation, checks, and network-free tests |
| `docs/`, `provenance/` | Architecture, experiment instructions, source identities, and digests |

See [the module guide](docs/ARCHITECTURE.md) for the implementation's connection
to the paper's organization, grounding, prompt, protocol, and evaluation modules.

## License and release materials

The first-party code license is pending maintainer selection. Third-party
source retains its file-level notices; see
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). No redistribution license was
supplied for the robot model files or policy weights, so those files are
excluded from this public repository. Their manifests verify authorized local
copies. See [publication and release notes](docs/PUBLICATION.md) for release
metadata and optional demonstration videos.
