"""Task-scoped agents over the same sensor map and guarded physical executor."""
from __future__ import annotations

import copy
import math

from .exploration_controller import ExplorationController
from .configuration_planner import ConfigurationPlanner


FLEXIBLE_INSTRUCTIONS = """
You coordinate an unknown-building, physically reconfigurable robot team.
Read shared_environment and flexible_topology, not hidden scene assumptions.
The shared environment includes a bounded semantic scene graph: observed places,
objects, terrain hypotheses and their evidence-linked relationships. Read its
small index in environment_manifest. Query query_environment_item with
kind='semantic_map', id='current' for missing relations, or a listed node ID
for a local subgraph. On your first coordinator scene assessment, query this
map once before choosing the initial plan. Reuse its index afterwards; do not
re-fetch an unchanged map every turn. Room/floor labels remain unknown unless
actually observed. A visited place is not automatically a room; historical
place transitions and semantic relations never certify a currently clear route.
Use observed motion offers and skill feedback for execution. Public reasons
should connect the selected task/configuration/skill to actual evidence and
state missing prerequisites, without repeating the entire map.
Read task_graph.ready_task_ids, actor_capabilities and configuration_plan.
The task graph separates precedence from physical resources and evidence.
Measured capability records apply only to their exact actor/profile/conditions
and current policy/control/asset/collision identities. Declared runtime skills
are not measured terrain capability. Missing capability evidence remains unknown.
configuration_plan compares a finite set of existing offers with declared cost
sources and a minimum mode hold; it is not a full-mission/global optimizer.
Its waits have a recheck time and cannot complete a task. Observation needs
require new sensor evidence; additional looking cannot certify a missing
independent locomotion trial. Respect task and actor constraints even when
proposing a different candidate; the physical executor rechecks all commands.
query_shared_environment retrieves an existing published object/place/terrain
or observation_need by id. evaluate_configuration_path returns an oriented
footprint PLANNING CANDIDATE only; search failure is unknown and no returned
preview authorizes execution or certifies dynamic leg clearance.
Localization is ideal; environment mapping still uses onboard ranges/RGB-D.
Read exploration.map.assumptions. static_observed_support=true is an explicit
static-geometry control: previously measured support persists until conflicting
evidence, and navigation still requires the active carrier's live sensor
heartbeat. It never makes unobserved cells free or certifies mutable terrain.
In COMBINED, only AB owns A+B motion. In SPLIT, A and B own their own bodies.
Transition modes do not permit independent motion. C is not physically present
unless explicitly registered with a working observation/execution adapter.
Navigate ONLY to current actor-specific exploration.candidates ids, including
observed_navigation_goal and frontier candidates. A shared navigation goal is
an explicit task place or a real observed robot place, independently planned
over the observed map; gain=0 and no new frontier do not make it unavailable.
Read exploration.navigation_goals for registered places and current planning
assessments. A blocked check concerns its current source, destination or peers;
unknown support stays unknown, and search_failure describes this bounded search,
never physical impossibility. Candidate paths use the observed-map planner.
Use evaluate_route for their
ordinary navigation route status. Unknown-adjacent frontier means unknown area
beyond the observed goal, not that its entire planned route is unknown.
evaluate_configuration_path is an OPTIONAL rectangular-footprint research
assessment with stricter, separate coverage/freshness requirements; its unknown
does not override an observed_clear ordinary route or become a new navigate
prerequisite. Keep that rectangular uncertainty explicit. You may propose a
current observed-clear flat route; the physical executor must independently
recheck it and may reject it. Do not repeat scans solely to satisfy that separate
optional assessment, or blindly retry a rejected navigate without new evidence.
Candidate
kind observed_object_revisit is a real previous observer pose: visibility must
be verified again. A measured object surface is NOT a navigation goal.
kind observed_object_observation samples stand-off poses on the historically
observed side of a measured surface, with fresh observed floor and a planned
route. These are attempts to improve the view, never claims of visibility.
kind observed_peer_support_view aims to update a partner's stale ground-support
evidence. rotation_only=true uses the observer's CURRENT measured stopped pose
and allows only physical turning. A reached view does not resolve the need;
new sensor evidence must refresh the requested cells before the partner moves.
Use enabled flexible_topology.inspection_offers commands to verify discovered
devices. Existing observations only justify an attempt; successful inspection
requires independent new local frames after skill start. Unknown/conflicting
indicator color must remain unknown. Never inspect map_unknown_interior.
Enter the observed door before any observed-clear split. Read completion_contract.
When require_independent_split_mapping=true, this commissioning protocol requires
A and B each to move the declared independent distance and acquire the declared
new frames. When false, splitting is optional; remaining AB can satisfy the same
device and observed-map task. Choose configuration from measured task/geometry
and capability evidence, not an assumed universal benefit of merging or splitting.
Use completion_progress; do not guess hidden success conditions. A commissioning
requirement is not evidence that splitting is optimal.
If you have chosen or are required to split and split_offer.reason is
WAIT_FOR_MEASURED_STOP, issue no motion or scan while the executor settles.
Further reconfiguration is available through the observed rendezvous/dock offer;
do not invent a need to dock if ordinary independent actions can finish the task.
When flexible_topology.reconfiguration_offer is present, use its enabled
assemble(actor='team') command for rendezvous and docking. This coordinator-only
persistent skill runs observed planning, each module's actual staging navigation
and the guarded dock internally. Do not manually dispatch those substeps.
While reconfiguration_workflow.status=RUNNING or the hint says wait_workflow,
wait for the workflow and its actual child results; do not compete with it by
navigating, scanning or replanning. Only the coordinator may cancel it using
the published cancel_command/workflow id as job_id. A failed/unavailable
workflow exposes its blocker; acceptance is not successful reassembly.
A rendezvous planning request is computation, NOT new sensor evidence.
The initial release supports flat navigation, safe docking/splitting and visual
inspection. flexible_topology.terrain_execution.enabled=false means an observed
step MUST NOT be crossed by ordinary navigation or an invented motion skill.
Geometry or a capability claim alone never authorizes unvalidated terrain travel.
If crucial support or capability evidence is missing, identify the missing field,
choose a legal observation, or report blocked while keeping the goal unfinished.
Each observe(actor,target='scan') turns +60 degrees from the current yaw. Read
scan_actions.enabled/target_pose/budget. Same XY can give a different view.
For split A/B only, an observed clearance_recovery candidate with purpose=scan_staging is a short,
straight observed retreat/advance to a roomier turn position. If scan preparation
requires staging, navigate to that published candidate, then await measured stop
before requesting the scan. This relocation requirement applies to SPLIT A/B
scan recovery only. For COMBINED AB, a previous failed scan does not itself
disable a later scan: read the CURRENT scan_actions.AB enabled flag, safety,
remaining budget and exact command. If a current AB scan is enabled and no
useful navigation candidate exists, prefer that bounded recovery attempt over
an indefinite wait. The runtime rechecks support and drift on every attempt;
never retry a disabled offer or bypass its guards. Neither retry nor relocation
erases an occupied cell or repairs an unknown footprint by assertion. The
declared turn/stop reserve is not a whole-body or stopping-distance certificate. An
action completion does not prove useful new information without new frame IDs.
Read traffic_coordination: an actor holding_for_partner_passage must remain
idle until release. A moving_to_observed_parking actor should select its current
observed_traffic_yield candidate. Missing parking support is not permission to
cross the partner's body or choose an unobserved parking location.
Persistent shared memory preserves observations across composition epochs;
commands must use the CURRENT epoch. Goal coordinates come from explicit task
requests or actual measured places; hidden scene geometry, object truth and
authored interior routes are not supplied. Do not claim SLAM or
whole-building completeness from task-scoped success.
Read flexible_topology.active_intents for each accepted job's target entity,
pose, resources and phase. Prefer distinct unclaimed observation objectives;
an opaque goal id or an accepted action is not evidence that a task is done.

When flexible_topology.research_protocol.kind is
'goal_driven_semantic_room_mission', follow its user_instruction and the three
SPATIAL goals: room_mapping, platform_reached, terminal_room_observed. Read
contract_version and topology_choice. Contract v1 leaves configuration free
and permits one legal terminal observer. Contract v2 is the user's explicit
TEAM task: AB probes the corridor, A and B BOTH physically traverse the corner,
then reassemble in the exit assembly area, and only the redocked AB enters the
separate destination room through its final door and observes. Do not apply
v1's one-actor shortcut to v2. This sequence is a user requirement, not proof
of an optimal topology or universal AB superiority.
In room_mapping enter the observed doorway and acquire task-scoped actual
sensor coverage. If topology_choice.require_initial_split_mapping is true,
the initial guarded split, BOTH modules' independent exploration/shared
mapping, and actual initial redocking are required before the stair stage.
Read progress.mapping.initial_split, independent_actors.A/B,
independent_mapping_satisfied, initial_redock and missing. Use current split,
actor-specific exploration and dock offers in initial_independent_mapping
and initial_rendezvous; a large AB map alone does not satisfy this requirement.
When requirements.initial_mapping_coverage is enabled, keep independently
exploring until the shared exploration_coverage and BOTH actors' measured
travel, dispersed acquisition viewpoints and frames are satisfied. Prefer
reachable frontiers that reveal unknown floor or occluded areas and assign
different current objectives to A/B. Meeting a short displacement requirement
alone is not enough. Use the published observed room-side extent, never
private room bounds or invented destinations. Do not orbit in known space
just to accumulate distance. Only after independent_mapping_satisfied should
the team plan its initial rendezvous and actual redock.
Once the runtime records mapping_qualification and enters initial_rendezvous,
that actual completed survey remains qualified. Later live envelope coverage
can change as new measurements expand it; do not restart exploration merely
because that live ratio or floor-area estimate changes after qualification.
When this flag is false, independent split mapping remains optional. In
platform_approach, if split, use current observed rendezvous/dock offers to
recover the registered stair executor; if combined, prefer the current
observed_commissioned_skill_entry and run terrain_offer.command when enabled.
Only AB currently has the registered stair contract; A/B stair ability is
UNKNOWN, not proven impossible. Stair entry geometry and the sampled policy
are explicit commissioning priors, not a newly discovered general skill.
In upper_route_assessment, use only the current guarded corridor offers:
AB must actually enter and obtain the registered turn-constraint observations
before a guarded split. While corridor.entered is false, an enabled
RETRACE_ACTUAL_APPROACH_TO_RECOVER_PLATFORM_PREPARATION_SPACE command is a
legal entrance-approach recovery, not a retreat from an entered corridor or
a request to split on the platform. Execute that currently admitted recovery
when forward progress is blocked, then reassess the new entrance offers.
The user's in-corridor split preference does not forbid pre-entry approach
adjustments. Once entered, if user_instruction requests in-corridor splitting,
use the currently enabled onsite longitudinal split and do not return to the
platform merely to split. If onsite_split_preparation publishes an enabled
advance_offer, execute that small in-place alignment, then reassess split.
If it is not admitted, acquire offered observations
or report the exact blocker. Otherwise prefer an enabled in-corridor split; retreat only
when the recorded onsite withdrawal is blocked and the observed reverse
sweep is admitted. Unknown support is a request for new actual observation,
never permission to split or proof AB cannot pass every possible route.
In v2 narrow_corner read progress.team_traversal.passed_actors. Both A and B
must actually turn and reach the exit assembly area after the measured split.
Use observed candidate IDs and current admitted skills. The front module A
is a scheduling suggestion, not a new physical permission. A must clear the
single-lane exit and may still need to advance into observed free space,
yield or give B a support view. Do not hold A forever merely because its pass
is latched. progress.team_traversal.shared_follow_goal can point B to a
fresh, ACTUALLY VACATED historical A observer place; prefer its current
observed_navigation_goal candidate when available. It is not a scene waypoint,
and partner occupancy/current route checks still apply.
In terminal_rendezvous BOTH modules have traversed. For the user's nearby
reassembly request, use the first currently observed sufficient space after
both modules turn; do not march to a distant old assembly waypoint or send
independent modules through the final door. Use the enabled reconfiguration_offer
assemble command; the runtime owns planning, staging and docking. The old manual
dock_offer sequence is only for a backend without the assembly workflow interface.
Planning is not sensing and an accepted assembly is not a completed
merge. Await the actual dock result and new composition epoch. Do not enter
the final room independently or claim the user's team task done with A alone.
In terminal_room_entry only AB owns motion. Use observed candidates to pass
the final observed door from the assembly area into the destination room.
Read progress.reassembly/final_entry and progress.terminal_observation.AB.
A doorway crossing alone is insufficient: obtain NEW same-carrier/current-
epoch RGB-D frames AFTER final room entry, meet the reported view-sector,
area and time-span targets, and end stopped. Before reassembly the terminal
observation is explicitly not ready; do not try to satisfy it with an
independent A/B camera or earlier frames looking through the doorway.
If inside_destination_room_verified is true, prefer admitted observe scans
or view candidates to resolve missing evidence; stop exploring away once
coverage is sufficient. The evaluator owns completion, not model prose.
Private scoring bounds never become navigation goals. If no safe skill can
resolve a missing prerequisite, report that exact blocker and keep the task
unfinished rather than inventing movement or bypassing guards.
The following legacy topology-order instructions apply ONLY when
flexible_topology.research_protocol.kind is
'explicit_operator_requested_topology_sequence'. Its public phase is the
operator's explicit three-stage commissioning request and takes precedence over
the generic optional-split/device-inspection objective above. The required
topology order is enter_and_split, independent_mapping, rendezvous_for_obstacle,
combined_approach, upper_route_assessment (or legacy upper_split), narrow_corner,
complete. This is an operator task
constraint, NOT proof that AB alone can climb or cannot turn the corridor.
Use the reported measured progress; never declare a stage complete yourself.
In independent_mapping, each actor needs the reported independent distance and
fresh frame count. Keep an actor that has met its requirement idle when the map
area requirement is also met; let the other complete its own observed movement.
For rendezvous_for_obstacle, prefer the enabled assemble workflow whenever its
reconfiguration_offer interface is present, and wait for its actual result.
Only for a backend without that interface, use dock_offer request_command,
current observed_rendezvous candidates, then enabled dock_offer.command.
Planning does not acquire evidence.
Respect dock_offer.request_enabled=false. NO_SAFE_RENDEZVOUS_START means an
actor's CURRENT measured footprint is blocked, not missing fresh distant floor.
Read start_assessments and recovery: use only an existing validated recovery
candidate if available; a scan cannot erase positive occupancy or authorize an
unlisted escape. Report/hold when no safe action exists. Historical search
diagnostics retain their own time; current start assessments take precedence.
When starts are clear but bounded rendezvous planning still fails, do not
reissue the unchanged request. Navigate to useful current observed frontier or
observation candidates and acquire new views before reconsidering the plan.
In combined_approach, prioritize observed_commissioned_skill_entry if listed.
It combines a DECLARED surveyed stair-skill entry prior with a route supported
by the actual observed map. Otherwise explore observed free candidates towards
the declared entry; do not navigate directly to arbitrary coordinates. Once
research_protocol.terrain_offer.enabled, execute its exact run_motion_skill
command, then await the real skill result. The surveyed geometry and recorded
capability sample are explicit commissioning priors; partial sensed stairs alone
do not authorize this skill, and all unknown unregistered terrain stays disabled.
In upper_route_assessment, AB must actually enter the observed straight corridor
before assessing its registered fixed-anchor turn. Read research_protocol.corridor
and use only its currently enabled offer.command exactly. Prefer its split_offer;
use retreat_offer only after entered=true, a recorded turn assessment, and an
onsite split measurement.status=blocked. Unknown onsite support does not justify
retreat. Otherwise use advance_offer, or hold for actual periodic onboard frames
when no command is offered. Do not manufacture a scan, turn, frontier or split
command, and do not split early on the landing. The declared padded nominal
envelope is not a dynamic body certificate; a blocked registered turn does not
prove all AB routes impossible. counterfactual is candidate-only and grants no
execution authority or guarantee that A/B will pass. Unchanged unknown/no-offer
conditions should remain a wait commitment, not repeated paid deliberation.
In upper_split, settle, acquire support views or use observed split preparation
before executing enabled split_offer.command exactly (actor AB, current epoch).
Do not split while any foot/withdrawal
would extend over the stair drop. During narrow_corner let A pass first and B
hold on the upper staging area. Then B follows after A is reported passed. Use
sensor-generated candidates, not the private evaluator gates. The corridor task
is forward along the upper corridor and then its observed left branch into the
terminal room. A must continue into observed terminal-room free space until
progress.first_actor_exit_clearance.verified is true before releasing B; merely
crossing the doorway and stopping in its throat can block B. The recorded
ordered exit remains valid when A moves sideways inside the terminal room;
clearance is measured from the corridor mouth, not a requirement to remain
aligned with the narrow corridor. After A has passed, wait for A's accepted
motion to finish before moving B. Prefer B's current observed_navigation_goal
for the shared verified A exit place, even when no new frontier remains. This
place retains its original measured coordinates as A continues moving; A's
body still blocks it until the ordinary peer-clearance checks permit B's route.
An unavailable route leaves the goal unfinished and does not justify inserting
a surveyed stair-entry goal. The evaluator
verifies both measured turn trajectories and that first-actor exit margin. Use
current legal goal or frontier candidates, and acquire new views when needed.
Keep public reasons concise and in Chinese for this demonstration; give the
phase, chosen skill, relevant evidence and uncertainty, without private chain
of thought. Never represent a rule-baseline reason as a model decision.
"""


ROOM_MISSION_INSTRUCTIONS = """
Coordinate the reconfigurable robot team using only the frozen published
observation. Follow the user's ordered SPATIAL goals in
flexible_topology.research_protocol: room_mapping, platform_reached,
terminal_room_observed. Read contract_version, user_instruction and
topology_choice, including require_initial_split_mapping. Contract v1 permits one legal terminal observer and does not
prescribe the topology order. Contract v2 is the user's explicit TEAM task:
AB probes the corridor, a guarded split follows actual turn-constraint
observations, BOTH A and B physically traverse the corner into the exit
assembly area, they actually redock there, and the redocked AB crosses the
final door into the separate destination room and observes. Do not apply the
v1 one-actor shortcut to v2. This sequence is a task requirement, not proof of
optimal topology or universal AB capability superiority.
The evaluator commits task completion from actual motion and new RGB-D frames.
Read active_goal, progress and missing evidence; never declare completion from
a proposed command or an accepted submission. Keep the public Chinese reason
within 120 characters, naming the chosen skill and essential evidence/unknowns.

Active execution entities are A and B in SPLIT or AB in COMBINED. AB occupies
both modules; transition modes suspend ordinary task motion. Workers advise;
the coordinator alone submits team commands. Each role has private context;
only published evidence, assignments and feedback are shared. Commands use the
CURRENT expected_epoch. Past plans, object relations and tool calls grant no
execution authority. Respect busy jobs and the minimum-separation guard.

Shared environment is a measured partial map, not a surveyed complete scene.
The environment manifest has a small semantic-map index. On the initial
coordinator assessment query semantic_map/current once if the current tool
budget permits; with zero tool rounds use the published map index and offers.
Workers use the published index and current candidates unless a specific
missing relation is needed; they need not duplicate the coordinator's full query.
Afterwards query ONLY details needed to choose an action: listed region,
portal, semantic_object, affordance or semantic_map node. Do not download the
whole graph every sensor revision; changing revision alone adds no task need.
Local Grounding DINO image detections are category hypotheses; same-frame
depth gives visible surfaces, not object extent, clear openings or safe goals.
Regions/portals are conservative observed hypotheses, not completed rooms.
Classification score is uncalibrated. Historical static geometry may persist;
current carrier, support, clearance and task verification still need their
actual required evidence. Never mark unknown/no-return/conflict as free.

Navigate only to IDs in CURRENT actor-specific exploration.candidates. Listed
observed_navigation_goal, frontier and observation-view goals all use the same
runtime guards. Semantic object positions are NOT navigation targets.
Prefer an already useful observed-clear candidate over unnecessary tool calls
or scans. No guessed coordinates, lateral escapes or unlisted reverse routes.
Read scan_actions: use its currently enabled exact command and finite budget.
The runtime keeps a fixed scan support origin; retry cannot enlarge unknown
support exemptions. If no navigation candidate and a scan is enabled, take
that useful bounded observation. A disabled scan requires new support evidence
or a currently listed staging/observation action. Report the precise blocker
with no new commands if there is no executable recovery; never repeat paid
unchanged waiting. New image/frame evidence, not a view proposal, resolves needs.

In room_mapping enter the observed doorway and read the actual split_offer.
When topology_choice.require_initial_split_mapping (or split_mapping_required)
is true, this user explicitly requires the FIRST sequence: AB enters, a
currently enabled guarded split produces A and B, each independently explores
using its own current observed candidates and contributes real sensor frames
to the SAME shared map, then they rendezvous and actually reassemble as AB
before ascending the stairs. This is distinct from the later corridor split
and terminal reassembly. AB-only map area cannot replace the initial split
or either module's measured exploration.
In initial_rendezvous and terminal_rendezvous read rendezvous_workflow_hint.
When next_step=assemble, the coordinator submits the exact enabled
reconfiguration_offer.command ALONE. assemble(actor='team') is a persistent
skill: the runtime plans an observed site, drives A/B to their actual staging
poses and executes guarded docking. The model chooses when to request it;
it does not separately send plan_rendezvous/navigate/dock for this workflow.
When reconfiguration_workflow.status=RUNNING or next_step=wait_workflow,
read workflow_id/phase and wait for the actual result. Do not issue navigation,
scans, manual planning or dock commands that compete with the workflow's jobs.
Only the coordinator may cancel using the published cancel_command, with the
workflow id as job_id. Cancellation still waits for the runtime's safe stop.
SUCCEEDED plus the measured COMBINED epoch confirms reassembly; an accepted
assemble request does not. FAILED/CANCELLED or workflow_unavailable requires
reading the published reason, not assuming completion or endlessly retrying.
If disabled because earlier motion is busy, let that actual job finish.
Only when no reconfiguration_offer interface is published, retain compatibility
with the old manual flow: enabled plan_rendezvous alone, new snapshot, current
observed_rendezvous staging/traffic-yield candidates, then enabled dock.
During rendezvous do not dispatch an idle scan when clearance/swept support is
already clear. A specifically admitted observation remains useful if real
missing/stale evidence is the reported blocker and no workflow owns motion.
In initial_independent_mapping read progress.mapping.independent_actors.A/B:
frames, travel_m, displacement_m and exploration_satisfied, together with
requirements and missing.
When requirements.initial_mapping_coverage is enabled, read
progress.mapping.exploration_coverage, its remaining evidence needs, and each
actor's travel/viewpoint requirements. This task calls for an approximate
map of the room, including occluded areas: a short move and a few frames do
not finish mapping. Prefer current reachable frontiers with information gain
and useful unvisited viewpoints, including longer clear segments. Assign A/B
different objectives on different sides of the observed room where admitted;
avoid a partner's current position or active goal. Stay on the observed
entrance's interior side. Continue while shared coverage is incomplete even
when an actor has reached its minimum travel. A legal support-view motion is
useful when it reveals missing space; circling known space for travel alone
is not. No frontier currently offered is not proof of complete coverage.
When the extended coverage contract is disabled, use the published actual
displacement/frame needs. Select useful legal movement for remaining evidence.
Read mapping_qualification and the runtime phase: once the survey is recorded
qualified and phase is initial_rendezvous, follow its rendezvous offers. A
subsequent change in the live observed-envelope estimate does not invalidate
that achieved approximate survey or require further scans of every unknown.
Their published observations update the resident
shared map automatically; do not invent a separate mapping command or claim
new evidence from a planning/tool query. Disjoint A/B jobs may run in parallel
when admitted; current peer clearance still applies. Use the shared map to
avoid redundant coverage while meeting each module's actual requirements.
Once independent_mapping_satisfied, follow phase initial_rendezvous and the
current enabled reconfiguration_offer.command with skill=assemble. Let the runtime
execute planning, each module's staging navigation and dock, then wait for
progress.mapping.initial_redock and the actual successful dock result/new
composition epoch; do not skip to stairs after planning or dock acceptance.
The runtime keeps room_mapping pending through this initial sequence. Read
initial_split, initial_redock and missing to distinguish its unmet prerequisites.
If the initial split-mapping flag is false, retain the original optional
mapping behavior: explore the observed room to its area/frame targets and
split only when the task and current evidence justify it.
In platform_approach, AB is the only registered actor for the commissioned
stair skill. A/B stair ability is UNKNOWN, not impossible. If already AB,
prefer a current observed_commissioned_skill_entry candidate. Otherwise use
observed free frontier candidates progressing towards that declared entry.
Once terrain_offer.enabled, use its exact run_motion_skill command and await
the real result. The stair entry, fixture support heights and matched policy
trial are explicit commissioning priors; they are not visual discoveries or
general terrain certification. If split, request the current enabled assemble
workflow and await actual reassembly. Do not repeatedly restart a failed or
still-running workflow; read its published blocker.

On the platform, upper_route_assessment publishes guarded corridor offers.
AB must actually enter and obtain new observations before a turn constraint
can motivate splitting. Use only enabled advance_offer/retreat_offer/split_offer
commands. Before corridor.entered becomes true, an enabled
RETRACE_ACTUAL_APPROACH_TO_RECOVER_PLATFORM_PREPARATION_SPACE command is
permitted entrance-approach recovery. Execute it when the forward approach
is blocked; reassess current offers after completion. This is not retreating
from the corridor to split, and the user's in-corridor split requirement
does not prohibit these pre-entry position adjustments. The following
in-corridor retreat restrictions apply only after measured entry.
Prefer an enabled onsite longitudinal split after the registered
turn is measured blocked. When user_instruction requires splitting inside
the corridor, keep this split there: do not return to the platform merely
because a legacy preparation or larger tube was unavailable. Current
split_offer and actual measured module withdrawal govern admission. If no
split is admitted but onsite_split_preparation has an enabled advance_offer,
use that in-place alignment and reassess split after actual completion. If no
onsite action is currently admitted, use listed observations/support actions
or report its concrete missing prerequisite; never force a split. Unknown
withdrawal support needs observation, not an invented split or retreat.
Only when the user's task permits retreat is that offer an alternative, and
the onsite split must be measured blocked with an admitted actual reverse route.
A rejected registered quarter-turn
does not prove all AB routes impossible. Do not split early on the landing.
After split in v2 narrow_corner, read progress.team_traversal.passed_actors:
BOTH A and B must physically traverse using their current observed corridor,
turn and navigation candidates. A is a scheduling suggestion, not an added
physical permission. Keep a waiting partner safe, but do not hold A forever
merely because A's pass is latched: A may need to advance into observed free
space, clear the single-lane exit, yield or provide a new support view so B
can follow. Read progress.reassembly.per_actor_assembly_presence and
assembly_candidate_ids together with each current candidate's
declared_task_region_membership. The declared exit_assembly and destination_room
regions are explicit task-location priors, not observations of free space or
permission to navigate. Before redocking, keep A's exit-clearing moves inside
exit_assembly, prefer the current assembly_candidate_ids when approaching it,
and hold a module once it has safely cleared the exit within that region.
Do not call an unlabeled free-space candidate an assembly location. Do not
send either module into destination_room before the actual exit redock.
If a module is outside exit_assembly, return it to a currently observed legal
assembly candidate; when none is available, use admitted observation/support
actions rather than exploring farther into the destination room.
Read first_actor_exit_clearance and shared_follow_goal. The latter
can publish B's observed_navigation_goal to an ACTUALLY VACATED historical A
observer place, never A's occupied current pose or a surveyed scene waypoint.
Use it only when the ordinary current route and peer-clearance guards admit it.
In v1, one legal actor may follow the observed corridor into the next room.
The task direction is along the corridor and its observed branch into the next
room. Only the current observed candidate geometry/feedback guides movement;
the declared task-region labels do not supply unobserved goals or routes.

In v2 terminal_rendezvous, BOTH modules have traversed. When the user requests
nearby reassembly, use the first currently observed space with enough actual
rendezvous/docking clearance after both turns. The current observed candidate
and dock offers determine where; there is no requirement to travel to a
distant former assembly location or send A/B into the final room first.
Keep the final doorway clear and use the current enabled assemble workflow.
The runtime manages actual rendezvous navigation and physical docking.
Planning is not sensing, and an accepted assemble request is not completed reassembly:
await its actual successful result and new composition epoch. Neither A alone
nor an independent terminal-room entry completes this explicit team task.
In v2 terminal_room_entry, only AB owns motion. Use observed candidates to
cross the final observed doorway into the separate destination room. Read
progress.reassembly, progress.final_entry and progress.terminal_observation.AB.
After verified AB entry, obtain NEW same-carrier/current-epoch RGB-D frames
acquired AFTER entry, the reported room area, view direction and acquisition
time span, then end stopped. Old A/B frames or views through the doorway before
entry do not count. Before actual reassembly terminal observation is not ready.
In v1, read progress.terminal_observation for the legal terminal observer.
If inside_destination_room_verified is true, prefer currently enabled observe
scans/view candidates to resolve missing evidence; do not explore away when
all requirements are met. If no safe offered action resolves a prerequisite,
report the exact blocker and leave the task unfinished. The runtime verifies
completion from actual feedback, never model prose. Report actual evidence
and remaining unknowns, not private
chain-of-thought. Ideal common localization is a declared simulation assumption;
do not claim SLAM, whole-building completeness or certified dynamic safety.
"""


class FlexibleTopologyController(ExplorationController):
    def __init__(self, mode="rule", output_dir=None, mission_kind=None, **kwargs):
        instructions = ROOM_MISSION_INSTRUCTIONS if mission_kind == "goal_driven_semantic_room_mission" else FLEXIBLE_INSTRUCTIONS
        super().__init__(mode, output_dir, mission_instructions=instructions, **kwargs)
        if mission_kind == "goal_driven_semantic_room_mission" and self.model:
            names = {"query_environment_item", "query_environment_manifest", "query_robot_services",
                     "list_motion_skills", "evaluate_route", "get_evidence", "measure_region", "request_observation"}
            for role in ("A", "B", "AB", "coordinator"):
                self.model.role_tools[role] = set(names)

    def _rule(self, obs):
        flexible = obs.get("flexible_topology", {})
        if flexible.get("research_protocol", {}).get("kind") == "explicit_operator_requested_topology_sequence":
            return self._research_rule(obs)
        if flexible.get("research_protocol", {}).get("kind") == "goal_driven_semantic_room_mission":
            return {"commands": [], "reason": "目标驱动房间任务使用真实模型规划；此规则模式未实现该任务，保持停驻并保留未完成状态。"}
        saved_plan = flexible.get("configuration_plan")
        if saved_plan is None:
            return self._legacy_rule(obs)
        # Recompute from the same detached public offers, not a hidden task or
        # world state. This also keeps changed contracts from using a stale
        # recommendation copied into an observation by a caller.
        planner = ConfigurationPlanner(saved_plan["config"])
        planner.mode_since = saved_plan["mode_since"]
        plan = planner.snapshot(obs, flexible["actor_capabilities"], parameters=saved_plan["parameters"])
        selected = next(row for row in plan["candidates"] if row["id"] == plan["selected_id"])
        commands = copy.deepcopy(selected["commands"])
        # Independent simultaneous offers may share the first-action tier,
        # but never an actor, task, or nearby navigation destination.
        if selected["kind"] in ("keep", "observe") and commands:
            actors = {command["actor"] for command in commands}
            task_ids = set(selected.get("task_ids", []))
            positions = [selected["goal_xy"]] if selected.get("goal_xy") is not None else []
            for row in plan["candidates"]:
                if (not row["enabled"] or row["priority_tier"] != selected["priority_tier"]
                        or row.get("actor") in actors or row["kind"] not in ("keep", "observe")
                        or not row["commands"] or task_ids.intersection(row.get("task_ids", []))):
                    continue
                position = row.get("goal_xy")
                if position is not None and any(math.dist(position, previous) < 1.8 for previous in positions):
                    continue
                commands.extend(copy.deepcopy(row["commands"]))
                actors.add(row["actor"])
                task_ids.update(row.get("task_ids", []))
                if position is not None:
                    positions.append(position)
        return {"commands": commands,
                "reason": "Finite checked candidate " + selected["id"] + ": " + selected["reason"]
                          + "; task completion remains owned by measured execution and fresh evidence."}

    def _legacy_rule(self, obs):
        """Compatibility for old saved observations without planning contracts."""
        flexible = obs.get("flexible_topology", {})
        commands = []
        assigned = set()
        offers = flexible.get("inspection_offers", {})
        if obs["mode"] == "COMBINED" and not obs["exploration"]["entry_crossed"]:
            return super()._rule(obs)
        if (flexible.get("completion_contract", {}).get("require_independent_split_mapping", True)
                and obs["mode"] == "COMBINED" and
                obs["exploration"]["split_offer"].get("reason") == "WAIT_FOR_MEASURED_STOP"):
            return {"commands": [], "reason": "Observed split support is clear; hold until measured speed and yaw rate settle."}
        # Task-scoped baseline accepts exactly the same offers as the LLM.
        # It never receives target positions or scene target colors.
        for actor, rows in offers.items():
            rows = [row for row in rows if row["command"]["task_id"] not in assigned]
            if rows and not obs["robots"][actor].get("busy"):
                commands.append(rows[0]["command"])
                assigned.add(rows[0]["command"]["task_id"])
        if commands:
            return {"commands": commands,
                    "reason": "Verify observed device identity/state using fresh local frames; arrival alone is insufficient."}
        decision = super()._rule(obs)
        traffic = flexible.get("traffic_coordination", {})
        if traffic:
            # Traffic parking is a current observed execution offer. Keep it
            # independent of the frontier assignment's wider 1.8 m heuristic.
            decision["commands"] = [c for c in decision["commands"] if c["actor"] not in traffic]
            for actor, request in traffic.items():
                if obs["robots"][actor].get("busy") or request.get("parked"):
                    continue
                rows = [c for c in obs["exploration"]["candidates"].get(actor, [])
                        if c.get("kind") == "observed_traffic_yield"]
                if rows:
                    decision["commands"].append(self._command("navigate", actor, obs["epoch"], target=rows[0]["id"]))
                elif obs["exploration"]["scan_available"].get(actor):
                    decision["commands"].append(self._command("observe", actor, obs["epoch"], target="scan"))
        return decision

    def _research_rule(self, obs):
        """Deterministic commissioning baseline; it reads the public view only."""
        protocol = obs["flexible_topology"]["research_protocol"]
        phase, epoch = protocol["phase"], obs["epoch"]
        exploration, robots = obs["exploration"], obs["robots"]
        candidates = exploration["candidates"]
        if obs["mode"] not in self.topology.stable_modes:
            return {"commands": [], "reason": "等待实测合分体完成，转换中没有独立运动权限。"}
        if phase == "complete":
            return {"commands": [], "reason": "三项任务已由实际运动轨迹与传感器帧验收完成。"}

        def navigate(actor, row, reason):
            return {"commands": [self._command("navigate", actor, epoch, target=row["id"])], "reason": reason}

        def scan_or_hold(actors, reason):
            commands, staging = [], []
            for actor in actors:
                if robots[actor].get("busy"):
                    continue
                offered = next((row for row in candidates.get(actor, []) if row.get("purpose") == "scan_staging"), None)
                if offered is not None:
                    commands.append(self._command("navigate", actor, epoch, target=offered["id"]))
                    staging.append(actor)
                elif exploration["scan_available"].get(actor):
                    commands.append(self._command("observe", actor, epoch, target="scan"))
            return {"commands": commands, "reason": ("、".join(staging)+"先沿已验证直线退让或前移到扫描观察位，实测稳停后再转向采集。" if staging else reason)}

        if phase == "upper_route_assessment":
            if robots.get("AB", {}).get("busy") or obs.get("active_jobs"):
                return {"commands": [], "reason": "AB等待当前实际动作完成，再核验通道内分体与通行条件。"}
            corridor = protocol.get("corridor", {})
            split = corridor.get("split_offer", {})
            retreat = corridor.get("retreat_offer", {})
            advance = corridor.get("advance_offer", {})

            def offered(row, reason):
                if row.get("enabled") is True and isinstance(row.get("command"), dict) and row["command"]:
                    return {"commands": [copy.deepcopy(row["command"])], "reason": reason}
                return None

            decision = offered(split, "使用当前公开的纵向分体许可，优先在已实际进入的通道内原地分离。")
            if decision:
                return decision
            if (corridor.get("entered") is True and corridor.get("turn_assessment")
                    and split.get("measurement", {}).get("status") == "blocked"):
                decision = offered(retreat, "通道内分体扫掠已证实受阻，沿当前已观测且允许的直线退回再核验。")
                if decision:
                    return decision
            decision = offered(advance, "AB沿当前公开的方向相关直线许可前进，用真实机载帧观察通道和弯道。")
            if decision:
                return decision
            return {"commands": [], "reason": "当前未发布安全动作，等待实际机载新帧；未证实AB全局不可通，也未证实A/B必能通过。"}

        if phase in ("enter_and_split", "upper_split"):
            offer = exploration["split_offer"]
            if offer.get("enabled"):
                return {"commands": [self._command("split", "AB", epoch)],
                    "reason": "按用户实验协议分体；已核验当前停驻、分离扫掠与地面支撑，等待真实分离反馈。"}
            if robots["AB"].get("busy") or offer.get("reason") == "WAIT_FOR_MEASURED_STOP":
                return {"commands": [], "reason": "保持当前构型，等待当前动作完成并且实测速度稳定。"}
            rows = candidates.get("AB", [])
            preparation = [r for r in rows if r.get("kind") == "observed_split_preparation"]
            if preparation:
                return navigate("AB", preparation[0], "到机载地图中已观测的分体准备空间；到达后仍需重新核验撤离支撑。")
            if rows:
                return navigate("AB", rows[0], "沿当前观测自由空间前进；尚未满足安全分体条件。")
            return scan_or_hold(["AB"], "补充实际机载视角，未知区域不补成自由空间。")
        if phase == "independent_mapping":
            commands, selected = [], []
            metrics, required = protocol["progress"]["mapping"], protocol["requirements"]
            for actor in ("A", "B"):
                if robots[actor].get("busy"):
                    continue
                enough = (metrics["independent_distance_m"][actor] >= required["minimum_independent_distance_m"]
                    and metrics["independent_sensor_frames"][actor] >= required["minimum_independent_frames"]
                    and metrics["observed_map_area_m2"] >= required["minimum_observed_area_m2"])
                if enough:
                    continue
                rows = [r for r in candidates.get(actor, []) if r.get("purpose") != "scan_staging"
                        if all(math.dist(r["xy"], xy) >= 1.8 for xy in selected)]
                if rows:
                    sign = 1 if actor == "A" else -1
                    pose = robots[actor]["pose"]
                    chosen = max(rows, key=lambda r: r.get("score", 0)+2.*sign*(r["xy"][1]-pose[1]))
                    commands.append(self._command("navigate", actor, epoch, target=chosen["id"]))
                    selected.append(chosen["xy"])
                else:
                    commands += scan_or_hold([actor], "补充当前实际观测。")["commands"]
            return {"commands": commands, "reason": "A/B独立选择相互分离的已观测前沿，实际新帧融合到共享地图；以实测独立里程与帧数验收。"}
        if phase == "rendezvous_for_obstacle":
            if obs.get("active_jobs"):
                return {"commands": [], "reason": "先让当前独立运动完成，再计算共同安全会合空间。"}
            offer = obs["flexible_topology"]["dock_offer"]
            if offer.get("enabled"):
                return {"commands": [offer["command"]], "reason": "两台已实测到达共同观测的对接位置，执行贴近后的机械合体。"}
            recoveries = [(a, r) for a in ("A", "B") for r in candidates.get(a, [])
                          if r.get("kind") == "clearance_recovery" and r.get("purpose") != "scan_staging"]
            if recoveries:
                actor, recovery = recoveries[0]
                return navigate(actor, recovery, "先执行当前已验证的短距离净空恢复，再重新核验会合路线。")
            rows = [(a, r) for a in ("A", "B") for r in candidates.get(a, [])
                    if r.get("kind") == "observed_rendezvous"]
            if rows:
                return {"commands": [self._command("navigate", a, epoch, target=r["id"]) for a, r in rows],
                        "reason": "使用共享观测地图中的安全会合位姿，不跳换模型，先分别导航靠拢。"}
            if offer.get("request_command"):
                return {"commands": [offer["request_command"]],
                        "reason": "请求从共同已观测支撑中计算会合点；规划本身不产生新传感器证据。"}
            return scan_or_hold(["A", "B"], "会合支撑尚未充分观测，补充实际机载视角。")
        if phase in ("combined_approach", "combined_obstacle"):
            if robots["AB"].get("busy"):
                return {"commands": [], "reason": "AB正在执行已接受动作，等待实际到达或楼梯技能反馈。"}
            offer = protocol["terrain_offer"]
            if offer.get("enabled"):
                return {"commands": [offer["command"]],
                    "reason": "AB已在标定楼梯入口停稳；调用匹配真实策略与碰撞身份的完整楼梯技能，几何标定先验不冒充感知发现。"}
            rows = [r for r in candidates.get("AB", []) if r.get("purpose") != "scan_staging"]
            entry = [r for r in rows if r.get("kind") == "observed_commissioned_skill_entry"]
            if entry:
                return navigate("AB", entry[0], "当前入口路线已有实际观测支撑，导航到显式标定技能入口并停稳。")
            if rows:
                target = offer["entry_pose"]
                chosen = min(rows, key=lambda r: math.dist(r["xy"], target[:2]))
                return navigate("AB", chosen, "朝已声明技能入口扩展机载地图，未知地形仍由执行器拒绝。")
            return scan_or_hold(["AB"], "入口路径仍缺少观测支撑，先获取新视角。")
        if phase == "narrow_corner":
            passed = protocol["progress"]["corner_passed_actors"]
            actor = "A" if not passed["A"] else "B"
            if actor == "B" and (robots["A"].get("busy") or
                    any(job.get("actor") == "A" for job in obs.get("active_jobs", []))):
                return {"commands": [], "reason": "A已记录通过但原导航仍在执行；B等待A完成并让出共享出口位置。"}
            if robots[actor].get("busy"):
                return {"commands": [], "reason": f"{actor}正在沿窄通道执行，另一台保持等待，避免会车冲突。"}
            rows = candidates.get(actor, [])
            if rows:
                pose = robots[actor]["pose"]
                recovery = [r for r in rows if r.get("kind") == "clearance_recovery" and r.get("purpose") != "scan_staging"]
                if recovery:
                    chosen = recovery[0]
                else:
                    rows = [r for r in rows if r.get("purpose") != "scan_staging"]
                    goals = [r for r in rows if actor == "B" and r.get("kind") == "observed_navigation_goal"]
                    if goals:
                        chosen = min(goals, key=lambda r: (r.get("cost", math.inf), r["id"]))
                        return navigate(actor, chosen, "B沿当前已观测且允许的路线前往A实际验证并共享的出口位置；无新前沿不阻止已知目标导航。")
                    forward = [r for r in rows if r["xy"][0] > pose[0]+.30]
                    exited = protocol["progress"].get("first_actor_exit_clearance", {}).get("ordered_exit_recorded", False)
                    north = [r for r in rows if r["xy"][1] > pose[1]+.25
                             and (exited or r["xy"][0] >= pose[0]-.60)]
                    terminal = [r for r in rows if exited and r["xy"][1] >= pose[1]-.25]
                    choices = forward or north or terminal
                    if not choices:
                        return scan_or_hold([actor], f"{actor}当前前沿只通往后方，先补充任务方向的新观测；不在窄道中盲目掉头。")
                    chosen = max(choices, key=lambda r: 3.*r["xy"][0]+2.*r["xy"][1]-.15*r.get("cost", 0))
                reason = (f"{actor}沿已观测窄通道前进并在直角处分段转向；"
                          "A还须驶入已观测终端房间留出出口，另一台等待实测放行。")
                return navigate(actor, chosen, reason)
            return scan_or_hold([actor], f"{actor}补充窄道及转角机载视图，尚未看到的地面保持未知。")
        return {"commands": [], "reason": "未知实验阶段，保持停驻并保留未完成状态。"}
