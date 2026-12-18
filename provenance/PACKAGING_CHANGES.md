# Review-artifact assembly

The 78 continuous-mission `mission_sim` modules and the physical runner are
byte-identical to the recorded continuous experiment implementation. Their
SHA256 digests are listed in `source_versions.json`.

The paired exploration benchmark adds two archived modules and loads its own
archived frontier runtime explicitly in the comparison subprocess. Its frontier
runtime exposes the deployment-direction switch used by that experiment. The
continuous experiment retains its original module unchanged.

Packaging changes are confined to portable launch/dependency locations, a
lightweight `ddt_lab` library initializer, the detector download destination,
selected runtime robot configuration definitions, and new review instructions,
preparation launchers, evaluator and integrity manifests. The continuous scene
changes its local detector directory; its physical geometry, sensor settings,
mission thresholds and task goals remain the recorded values.

The full sampled capability catalogue retains its content and identities.
Workstation path references are replaced with relative asset/source identifiers;
embedded source observations and numeric outcomes remain unchanged. Data field
selection is documented in `data/provenance.json`.

Robot source bytes, three policy files, control identities and recorded sampled
asset fingerprints are preserved. Generated USD caches, credentials, workstation
configuration, developer notes and large raw experiment recordings are excluded.
Videos and the supplementary paper PDF are separate submission files.

## Public source distribution

The public repository retains source code, evaluation data and asset identity
manifests. The separately supplied robot URDF/mesh files and locomotion network
weights are not part of the public Git history. A local importer validates
authorized copies against their recorded identities. Core checks run without
these external simulation dependencies. File-level third-party source notices
remain in place. First-party licensing is awaiting the maintainers' selection.
