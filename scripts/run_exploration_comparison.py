#!/usr/bin/env python3
"""Paired, fixed-budget morphology exploration in the real Isaac runtime.

No API calls. Scene truth is used only by the private coverage evaluator.
The deployment configurations are supplied; split/dock action costs are not
part of this experiment. Ordinary motion and observed-map guards stay active.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def scenario_for(mode, case, duration, *, deployment_pose=None, seed=None,
                 start_condition=None):
    scene = json.loads((ROOT/'scenarios/isaac/exploration_entry_standard.json').read_text())
    x, y, yaw = (deployment_pose if deployment_pose is not None else
                 [(1.8, 0., 0.), (1.8, -.25, .08), (1.8, .25, -.08)][case])
    scene.update(name=f'exploration_comparison_{mode.lower()}_case{case}',
        description='Same indoor exploration field; fixed deployed morphology and time budget.',
        initial_mode=mode,
        task_intent='从当前部署位置探索未知室内，根据机载观测选择可达前沿，融合两套传感器的地图；保持当前构型。')
    scene['spawn_poses'] = {'AB': [x, y, yaw],
        'A': [x+.65*math.cos(yaw), y+.65*math.sin(yaw), yaw],
        'B': [x-.65*math.cos(yaw), y-.65*math.sin(yaw), yaw]}
    scene['graph']['nodes']['deployment'].update(xy=[x,y], yaw=yaw)
    scene['parameters'].update(split_speed=.25, combined_speed=.25)
    scene['exploration'].update(deployment_direction_bias=False, deployment_heading_rad=yaw,
        maximum_episode_seconds=duration, static_observed_support=True)
    scene['perception'].update(sample_period=1., static_observed_support=True)
    scene['camera_eye'], scene['camera_target'] = [6., -8., 22.], [6., 0., 0.]
    scene['overview_focal_length'] = 30.
    scene['evaluation']['bounds_xy'] = [.1, -4.9, 11.9, 4.9]
    scene['exploration_benchmark'] = {'mode': mode, 'case_id': f'case{case}',
        'duration_s': duration, 'deployment_pose': [x,y,yaw],
        'roi_bounds_xy': [.1,-4.9,11.9,4.9], 'sensor_count': 2,
        'speed_limit_m_s': .25, 'controller': 'common_observed_frontier_allocator',
        'initialization': 'already_deployed_inside_room_empty_map',
        'reconfiguration_time_included': False,
        'split_center_offset_m': .65,
        'inference_requests': 0,
        'scope': 'morphology_and_parallel_exploration_not_language_agent_ablation'}
    if seed is not None:
        scene['exploration_benchmark']['seed'] = seed
    if start_condition is not None:
        scene['exploration_benchmark']['start_condition'] = copy.deepcopy(start_condition)
    return scene


def child_environment(gpu):
    environment = os.environ.copy()
    isaac = Path(environment.get('DDT_ISAAC_ENV', sys.prefix))
    previous = environment.get('CONDA_PREFIX', '')
    libraries = [value for value in environment.get('LD_LIBRARY_PATH','').split(':')
        if value and not (previous and previous != str(isaac) and value.startswith(previous+'/'))]
    if libraries:
        environment['LD_LIBRARY_PATH'] = ':'.join(libraries)
    else:
        environment.pop('LD_LIBRARY_PATH', None)
    environment.pop('PYTHONHOME', None)
    environment.update(PYTHONPATH=str(ROOT)+':'+str(ROOT/'source/ddt_lab'),
        CONDA_PREFIX=str(isaac), PATH=str(isaac/'bin')+':'+environment.get('PATH',''),
        PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES=str(gpu))
    return environment, environment.get('DDT_ISAAC_PYTHON',str(isaac/'bin/python'))


def run_episode(config_path, output, wall_limit):
    # The paired protocol uses its separately archived frontier runtime.
    import importlib.util
    import mission_sim
    name = 'mission_sim.exploration_runtime'
    source = ROOT/'experiments/paired_exploration/exploration_runtime.py'
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    mission_sim.exploration_runtime = module
    # Imported only in the Isaac subprocess, before the native class imports.
    from mission_sim import exploration_runtime, exploration_controller
    from mission_sim.exploration_benchmark import BenchmarkExplorationMission, BenchmarkExplorationController
    from mission_sim.exploration_benchmark_metrics import ExplorationBenchmarkMetrics
    scene = json.loads(Path(config_path).read_text())
    duration = scene['exploration_benchmark']['duration_s']
    collector = make_collector(ExplorationBenchmarkMetrics, scene, output)

    class EvaluatedMission(BenchmarkExplorationMission):
        def ingest(self, frames, states=None):
            result = super().ingest(frames, states)
            record_observation(collector, self, output)
            return result

        def metrics(self):
            result = super().metrics()
            record_observation(collector, self, output)
            result['exploration_benchmark'] = write_evaluation(collector, self, scene, output)
            return result

    exploration_runtime.ExplorationMission = EvaluatedMission
    exploration_controller.ExplorationController = BenchmarkExplorationController
    sys.argv = [str(ROOT/'scripts/run_multi_agent_isaac.py'), '--scenario', str(config_path),
        '--output', str(output), '--controller', 'rule', '--max-calls', '0',
        '--seed', str(scene['exploration_benchmark'].get('seed', 0)),
        '--device', 'cpu', '--headless', '--enable_cameras', '--fast-exit',
        '--perception', 'local', '--sensor-rgb', '--sensor-interval', '1',
        '--physics-dt', '.0025', '--control-dt', '.02', '--warmup', '2',
        '--max-seconds', str(duration+.1), '--max-wall-seconds', str(wall_limit),
        '--decision-interval', '1', '--agent-scheduling', 'periodic',
        '--frame-interval', '2', '--print-interval', '10', '--diagnostic-snapshots',
        '--video', '--video-camera', 'overview', '--video-fps', '3',
        '--video-width', '800', '--video-height', '600', '--render-interval', '20',
        '--realtime-factor', '0']
    runpy.run_path(str(ROOT/'scripts/run_multi_agent_isaac.py'), run_name='__main__')


# Evaluator adapter is deliberately outside the mission's public observation.
def make_collector(cls, scene, output):
    from mission_sim.exploration_benchmark_metrics import ExplorationROI
    roi = ExplorationROI.from_layout(scene,
        bounds_xy=scene['exploration_benchmark']['roi_bounds_xy'],
        resolution_m=scene['exploration']['resolution'])
    collector = cls(roi, budget_s=scene['exploration_benchmark']['duration_s'])
    collector.plot_positions = {}
    return collector


def record_observation(collector, mission, output):
    now = mission.time
    if now > collector.budget_s + 1e-6:
        return
    now = min(now, collector.budget_s)
    if collector.samples and now <= collector.samples[-1]['elapsed_s'] + 1e-8:
        return
    record = collector.sample(now, mission.shared_map, states=mission._measured)
    for actor, state in mission._measured.items():
        if state.get('active') and state.get('pose'):
            collector.plot_positions.setdefault(actor, []).append(list(state['pose'][:2]))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'benchmark_curve.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False)+'\n')
    if len(collector.samples) % 10 == 1:
        collector.write(output, prefix='exploration_benchmark_metrics')


def write_evaluation(collector, mission, scene, output):
    collector.write(output, prefix='exploration_benchmark_metrics')
    summary = collector.summary()
    summary.update(mode=mission.benchmark_mode, case_id=scene['exploration_benchmark']['case_id'],
        run_completed=mission.done, fatal_error=mission.fatal_error,
        deadline_cancellations=mission._benchmark_deadline_cancellations,
        initial_condition=scene['exploration_benchmark'],
        samples=collector.samples)
    save(Path(output)/'exploration_benchmark_metrics.json', summary)
    # Figure generation is downstream of the recorded physical experiment.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(figsize=(8,6), dpi=140)
        roi = collector.roi
        unknown = roi.free_cells-collector._ever_free
        for keys, color in ((unknown,'#e5e7eb'),(collector._ever_free,'#96d2bf')):
            if keys:
                xy = [((ix+.5)*roi.resolution_m,(iy+.5)*roi.resolution_m) for ix,iy in keys]
                ax.scatter([p[0] for p in xy],[p[1] for p in xy],s=11,c=color,marker='s',linewidths=0)
        for box in scene['obstacles']:
            x,y,z = box['center']; w,h,d = box['size']
            if z-d/2 < .85:
                ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='#465463',edgecolor='none'))
        for actor, points in collector.plot_positions.items():
            color = {'A':'#e78a26','B':'#1689d0','AB':'#6f46ac'}[actor]
            ax.plot([p[0] for p in points],[p[1] for p in points],color=color,lw=2,label=actor)
            ax.scatter(*points[-1],c=color,s=30,zorder=5)
        xmin,ymin,xmax,ymax = scene['exploration_benchmark']['roi_bounds_xy']
        ax.set(xlim=(xmin-.3,xmax+.3),ylim=(ymin-.3,ymax+.3),xlabel='x (m)',ylabel='y (m)',
            title=f"{mission.benchmark_mode} | {mission.time:.1f} s | observed floor {100*summary['last_observed_coverage']:.1f}%")
        ax.set_aspect('equal'); ax.legend(loc='upper right'); fig.tight_layout()
        fig.savefig(Path(output)/'benchmark_final_map.png'); plt.close(fig)
    except Exception as exc:
        save(Path(output)/'benchmark_plot_error.json', {'error':str(exc)})
    return {key:value for key,value in summary.items() if key != 'samples'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--cases', nargs='+', type=int, default=[0,1,2])
    parser.add_argument('--start-pose', nargs=3, type=float, metavar=('X', 'Y', 'YAW'),
                        help='Shared deployment center in meters/radians; requires one case ID')
    parser.add_argument('--seed', type=int, default=None,
                        help='Mission seed; also seeds the optional deployment perturbation')
    parser.add_argument('--start-jitter-xy', type=float, default=0.,
                        help='Independent uniform x/y deployment offset bound in meters')
    parser.add_argument('--start-jitter-yaw', type=float, default=0.,
                        help='Uniform deployment yaw offset bound in radians')
    parser.add_argument('--duration', type=float, default=120.)
    parser.add_argument('--wall-limit', type=float, default=900.)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--episode-config', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episode_config:
        run_episode(args.episode_config, args.output, args.wall_limit)
        return
    if not math.isfinite(args.duration) or args.duration <= 0 or not math.isfinite(args.wall_limit) or args.wall_limit <= 0:
        parser.error('duration and wall-limit must be finite and positive')
    if any(case < 0 for case in args.cases) or len(set(args.cases)) != len(args.cases):
        parser.error('case IDs must be distinct nonnegative integers')
    if args.start_pose is None and any(case not in (0,1,2) for case in args.cases):
        parser.error('additional case IDs require --start-pose')
    if args.start_pose is not None and (len(args.cases) != 1 or
            not all(math.isfinite(value) for value in args.start_pose)):
        parser.error('--start-pose requires one case ID and finite coordinates')
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error('seed must be between 0 and 2**32-1')
    if any(not math.isfinite(value) or value < 0 for value in
           (args.start_jitter_xy, args.start_jitter_yaw)):
        parser.error('deployment perturbation bounds must be finite and nonnegative')
    perturbed = args.start_jitter_xy > 0 or args.start_jitter_yaw > 0
    if perturbed and (args.start_pose is None or args.seed is None):
        parser.error('deployment perturbation requires --start-pose and --seed')
    start_condition = None
    deployment_pose = args.start_pose
    if deployment_pose is not None:
        rng = random.Random(args.seed if args.seed is not None else 0)
        bounds = [args.start_jitter_xy, args.start_jitter_xy, args.start_jitter_yaw]
        offsets = [rng.uniform(-bound, bound) for bound in bounds] if perturbed else [0.,0.,0.]
        deployment_pose = [base+offset for base,offset in zip(args.start_pose, offsets)]
        start_condition = {'base_pose': args.start_pose, 'sampled_pose': deployment_pose,
            'offsets': offsets, 'uniform_bounds': bounds, 'seed': args.seed,
            'sampler': 'python_random_Random_uniform_x_y_yaw' if perturbed else 'fixed_pose',
            'shared_between_morphologies': True,
            'scope': 'deployment_pose_only; no_sensor_noise_or_physics_randomization_added'}
    output = (args.output or ROOT/'outputs/exploration_comparison'/datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    if output.exists():
        parser.error('Use a fresh output directory; previous data are preserved')
    output.mkdir(parents=True)
    source_bytes = Path(__file__).read_bytes()
    (output/'run_exploration_comparison.py').write_bytes(source_bytes)
    manifest = {'schema_version': 1, 'created_at': datetime.now().isoformat(),
        'duration_s': args.duration, 'gpu': args.gpu, 'status': 'prepared',
        'design': 'paired deployed morphology comparison, shared observed-frontier rule, no API',
        'same_scene': True, 'sensor_count_each': 2, 'speed_limit_m_s': .25,
        'reconfiguration_time_included': False,
        'runner_sha256': hashlib.sha256(source_bytes).hexdigest(),
        'cases': 'paired deployment conditions; original cases 0-2 or an explicitly recorded additional pose',
        'seed': args.seed if args.seed is not None else 0,
        'start_condition': start_condition,
        'trials': []}
    environment, python = child_environment(args.gpu)
    for case in args.cases:
        # Alternate order across the three paired conditions.
        for mode in (('COMBINED','SPLIT') if case % 2 == 0 else ('SPLIT','COMBINED')):
            identifier = f'case{case}_{mode.lower()}'
            scene_path = output/'scenarios'/f'{identifier}.json'
            save(scene_path, scenario_for(mode,case,args.duration,
                deployment_pose=deployment_pose, seed=args.seed, start_condition=start_condition))
            manifest['trials'].append({'run_id': identifier, 'case_id': f'case{case}', 'mode': mode,
                'output': str(output/identifier), 'scenario': str(scene_path), 'status': 'pending',
                'scene_sha256': hashlib.sha256(scene_path.read_bytes()).hexdigest()})
    save(output/'manifest.json',manifest)
    print(json.dumps({'output': str(output), 'trials': len(manifest['trials']), 'run': args.run}),flush=True)
    if not args.run:
        return
    manifest['status'] = 'running'
    for trial in manifest['trials']:
        trial.update(status='running',started_at=datetime.now().isoformat())
        save(output/'manifest.json',manifest)
        command = [python, str(Path(__file__).resolve()), '--episode-config',trial['scenario'],
            '--output', trial['output'], '--wall-limit',str(args.wall_limit)]
        started = time.monotonic()
        with (output/(trial['run_id']+'.log')).open('w') as log:
            try:
                completed = subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,
                    timeout=args.wall_limit+180.)
                trial['exit_code'] = completed.returncode
            except subprocess.TimeoutExpired:
                trial['exit_code'] = -9
                trial['outer_timeout'] = True
        metric_path = Path(trial['output'])/'exploration_benchmark_metrics.json'
        trial.update(status='completed' if trial.get('exit_code') == 0 and metric_path.exists() else 'failed',
            finished_at=datetime.now().isoformat(),wall_seconds=round(time.monotonic()-started,3))
        save(output/'manifest.json',manifest)
        print(json.dumps({key:trial[key] for key in ('run_id','status','exit_code','wall_seconds')}),flush=True)
        if (ROOT/'scripts/build_exploration_comparison_review.py').exists():
            subprocess.run([sys.executable,str(ROOT/'scripts/build_exploration_comparison_review.py'),str(output)],
                cwd=ROOT,check=False)
    manifest.update(status='finished',finished_at=datetime.now().isoformat())
    save(output/'manifest.json',manifest)


if __name__ == '__main__':
    main()
