# Simulation assets and provenance

The public repository provides simulation code and asset manifests. Supply the
three locomotion ONNX networks and robot URDF/STL files from authorized local
copies: no explicit redistribution license for these files was supplied with
the inspected material. Recorded result reproduction and the abstract CPU
demonstration do not require them.

## Import authorized copies

Prepare roots containing these original relative paths:

```text
robots/
  d1/urdf/robot.urdf
  d1h/meshes/...
  d1h_front/urdf/robot.urdf
  d1h_front/meshes/...
  d1h_rear/urdf/robot.urdf
  d1h_rear/meshes/...
policies/
  d1h/flat.onnx
  d1/flat_lab.onnx
  d1/stair_np3o.onnx
```

From the repository root, run:

```bash
python scripts/import_assets.py \
  --robots-root /path/to/authorized/robots \
  --policies-root /path/to/authorized/policies
```

The importer validates the stored sizes and SHA256 digests before copying into
`source/ddt_lab/data/robots/` and `assets/policies/`. Preserve the original URDF
bytes and mesh layout. Hash validation establishes file identity; permission to
use or redistribute each file comes from its rights holder.

For existing external asset trees, `VEMAC_ROBOT_ROOT` and `VEMAC_POLICY_ROOT`
select roots without relocating them. Each accepts an absolute path or a path
relative to the launch directory. Overrides apply throughout the runtime
adapter catalog, including policy switching. The capability evidence requires
the recorded asset identities. After preparing the environment and detector in
[INSTALLATION.md](INSTALLATION.md), run `python scripts/preflight.py --simulation`.

## Locomotion policies

[The policy manifest](../assets/policies/manifest.json) records exact sizes,
SHA256 digests, source-relative locations, and network interfaces.

| Profile | Path relative to policy root | Bytes | Input shapes | Output |
| --- | --- | ---: | --- | --- |
| D1h `flat` (A/B) | `d1h/flat.onnx` | 2,142,502 | `[1,33]`, `[1,10,33]` | `[1,8]` |
| D1 `flat_lab` (AB) | `d1/flat_lab.onnx` | 1,024,945 | `[1,57]`, `[1,10,57]` | `[1,16]` |
| D1 `stair_np3o` (AB) | `d1/stair_np3o.onnx` | 1,024,378 | `[1,57]`, `[1,10,57]` | `[1,16]` |

The first two policies were supplied under
`ddt_ros2_control/controller/rl_controller/config/`. The stair policy came from
an installed-controller export at
`opt/d1_ros2/share/rl_controller/config/d1/stair_np3o.onnx`. The supplied
controller README identifies `DDTRobot/ddt_ros2_control` as its repository;
that source reference does not establish identical bytes in other versions.
The manifest retains the source locations without bundling the export.

All three recorded policies are self-contained float32 PyTorch ONNX exports
without external tensor files. During asset inspection, each loaded on CPU
ONNX Runtime and returned finite outputs for zero-valued inputs. This verifies
the interface, not robot task performance. Other historical profiles retained
in the source require additional externally supplied policies.

## Robot models

[The robot manifest](../source/ddt_lab/data/robots/MANIFEST.json) records the 36
required URDF/STL files, totaling 62,817,544 bytes, from the supplied DDT robot
asset tree. The front and rear models were derived from corresponding subtrees
of the full D1 URDF, resetting each base-joint translation to zero.

The full D1 URDF references `../../d1h/meshes/`; each split URDF references its
own `../meshes/` directory. Keep these references and duplicate mesh trees
intact to retain the recorded capability fingerprints.

| Actor | URDF relative to robot root | Capability asset SHA256 |
| --- | --- | --- |
| A | `d1h_front/urdf/robot.urdf` | `4b1b2be6464d6d6eb62e0dafc82d3ce06360df4388d1d8bfa9c367c7eadf182b` |
| B | `d1h_rear/urdf/robot.urdf` | `1d52122a4a864e11fbd6a7e2d4288700ca964d59e1975ba7b98d8a686ca1dd3c` |
| AB | `d1/urdf/robot.urdf` | `e2d50bb0b7179309285190b73906f7ea83e8932c52e96d9f77cf62b1ec719031` |

These digests cover URDF bytes and referenced mesh names and bytes using
`mission_sim.skill_capabilities.robot_asset_fingerprint`. Import options,
control settings, and collision shapes have separate evidence identities.
Isaac Lab generates USD importer caches locally from the URDF files.

The optional `canonical` rear geometry requires an external
`b1_description/urdf/ddt_b1.urdf` and its meshes. The documented protocols use
the front/rear geometry above. Training assets, TITA and B1 meshes, unrelated
policies, and generated USD caches are outside the asset manifest.

## Notices and external dependencies

Runtime morphology code and robot configurations retain their supplied Isaac
Lab BSD-3-Clause headers. `source/ddt_lab/ddt_lab/assets/ddt_actuators.py` retains its supplied
copyright and Apache-2.0 identifier. The supplied license texts are in
[THIRD_PARTY_NOTICES.txt](../THIRD_PARTY_NOTICES.txt). These source notices do
not assign a license to the robot models or policy weights.

Isaac Sim, Isaac Lab, ONNX Runtime, Torch, and Grounding DINO are external
dependencies subject to their upstream terms. Detector weights are downloaded
explicitly by `scripts/prepare_semantic_detector.py`; importing the runtime
library performs no download. See [INSTALLATION.md](INSTALLATION.md) for the
pinned detector and environment requirements.
