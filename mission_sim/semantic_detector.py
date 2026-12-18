"""Rate-limited local Grounding DINO observations from actual RGB acquisitions.

This adapter produces image-category hypotheses only. Same-frame registered
RGB-D grounding, persistent identity association and navigation remain separate
services. A skipped frame returns no detections, never cached boxes relabelled
as a fresh acquisition. Importing this module does not import torch or download.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math
from pathlib import Path
import threading
import time

MODEL_ID = 'IDEA-Research/grounding-dino-tiny'
MODEL_REVISION = 'a2bb814dd30d776dcf7e30523b00659f4f141c71'
MODEL_SHA256 = '1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3'
DEFAULT_MODEL_DIRECTORY = Path(__file__).resolve().parents[2] / 'models' / 'grounding-dino-tiny'
DEFAULT_LABELS = ('doorway', 'door', 'stairs', 'staircase', 'corridor', 'wall', 'floor',
                  'platform', 'chair', 'table', 'sign', 'control panel')


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _pose(frame):
    value = frame.get('pose')
    return list(value[:3]) if isinstance(value, (tuple, list)) and len(value) >= 3 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value[:3]) else None


class DetectionSchedule:
    """Per logical sensor schedule; composition changes never reuse a box."""
    def __init__(self, minimum_interval_s=3., heartbeat_s=6., position_change_m=.30, yaw_change_rad=.25):
        values = (minimum_interval_s, heartbeat_s, position_change_m, yaw_change_rad)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Semantic detector cadence values must be finite and positive')
        if heartbeat_s < minimum_interval_s:
            raise ValueError('Semantic detector heartbeat cannot be shorter than its minimum interval')
        self.minimum_interval_s, self.heartbeat_s, self.position_change_m, self.yaw_change_rad = map(float, values)
        self.last = {}

    def assessment(self, frame):
        actor, stamp = frame.get('actor'), frame.get('time')
        if actor not in ('A', 'B') or isinstance(stamp, bool) or not isinstance(stamp, (float, int)) or not math.isfinite(stamp):
            raise ValueError('Semantic detector requires an A/B acquisition and finite simulation time')
        previous = self.last.get(actor)
        if previous is None:
            return True, 'first_acquisition'
        elapsed = stamp-previous['time']
        if elapsed < 0:
            raise ValueError('Semantic detector acquisition time moved backwards')
        if elapsed < self.minimum_interval_s:
            return False, 'minimum_interval'
        if frame.get('epoch') != previous['epoch'] or frame.get('carrier', actor) != previous['carrier']:
            return True, 'composition_changed'
        pose = _pose(frame)
        if pose is not None and previous['pose'] is not None:
            delta_yaw = (pose[2]-previous['pose'][2]+math.pi) % (2*math.pi)-math.pi
            if math.dist(pose[:2], previous['pose'][:2]) >= self.position_change_m or abs(delta_yaw) >= self.yaw_change_rad:
                return True, 'view_pose_changed'
        return (True, 'periodic_new_acquisition') if elapsed >= self.heartbeat_s else (False, 'view_unchanged')

    def mark(self, frame):
        actor = frame['actor']
        self.last[actor] = {'time': frame['time'], 'pose': _pose(frame), 'epoch': frame.get('epoch'),
                            'carrier': frame.get('carrier', actor)}


class GroundingDinoSemanticDetector:
    """Callable ``(frame, depth=None) -> fresh image detections``.

    ``depth`` is accepted for the perception callback but is deliberately not
    interpreted here: a category score cannot authorize geometry or movement.
    Construction must succeed explicitly; no marker or scene-truth fallback.
    """
    def __init__(self, model_directory=DEFAULT_MODEL_DIRECTORY, *, device='cuda:0', output_dir=None,
                 labels=DEFAULT_LABELS, threshold=.30, text_threshold=.25, maximum_boxes=12,
                 minimum_interval_s=3., heartbeat_s=6.):
        self.directory = Path(model_directory).expanduser().resolve()
        self.output_dir = Path(output_dir).resolve() if output_dir else None
        self.labels = tuple(str(label).strip().lower() for label in labels)
        if not self.labels or any(not label or '.' in label for label in self.labels):
            raise ValueError('Semantic detector labels must be nonempty period-free category prompts')
        if not 0 < threshold < 1 or not 0 < text_threshold < 1:
            raise ValueError('Semantic detector thresholds must lie between zero and one')
        if isinstance(maximum_boxes, bool) or not isinstance(maximum_boxes, int) or not 1 <= maximum_boxes <= 64:
            raise ValueError('Semantic detector maximum_boxes must be an integer from one to 64')
        self.threshold, self.text_threshold = float(threshold), float(text_threshold)
        self.maximum_boxes = maximum_boxes
        self.schedule = DetectionSchedule(minimum_interval_s, heartbeat_s)
        self._lock = threading.Lock()
        self._seen, self._seen_order = set(), deque()
        self.last_status = {'status': 'initializing'}
        self.stats = {'inferences': 0, 'skipped_frames': 0, 'failures': 0, 'detections': 0, 'inference_wall_seconds': 0.}
        try:
            import torch
            import transformers
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            required = ('model.safetensors', 'config.json', 'preprocessor_config.json', 'tokenizer_config.json')
            missing = [name for name in required if not (self.directory/name).is_file()]
            if missing:
                raise FileNotFoundError('Missing local model files '+', '.join(missing)+'; run scripts/prepare_semantic_detector.py')
            chosen = torch.device(device)
            if chosen.type == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('Requested CUDA semantic detector but CUDA is unavailable')
            checkpoint_sha256 = _sha256(self.directory/'model.safetensors')
            if checkpoint_sha256 != MODEL_SHA256:
                raise RuntimeError('Local checkpoint SHA256 differs from the official pinned HF LFS object')
            self.processor = AutoProcessor.from_pretrained(str(self.directory), local_files_only=True)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                str(self.directory), local_files_only=True, disable_custom_kernels=True).to(chosen).eval()
            self._torch = torch
            self.device = chosen
            self._metadata = {'status': 'ready', 'open_vocabulary': 'local_text_prompted_pretrained_detector',
                'model_id': MODEL_ID, 'revision': MODEL_REVISION, 'local_model_directory': str(self.directory),
                'model_safetensors_sha256': checkpoint_sha256,
                'config_sha256': _sha256(self.directory/'config.json'),
                'transformers_version': transformers.__version__, 'torch_version': torch.__version__,
                'device': str(chosen), 'disable_custom_kernels': True, 'labels': list(self.labels), 'threshold': self.threshold,
                'text_threshold': self.text_threshold, 'maximum_boxes': maximum_boxes,
                'minimum_interval_s': self.schedule.minimum_interval_s, 'heartbeat_s': self.schedule.heartbeat_s,
                'position_change_m': self.schedule.position_change_m, 'yaw_change_rad': self.schedule.yaw_change_rad,
                'classification_score_meaning': 'uncalibrated_grounding_dino_score_not_probability_of_correctness',
                'source': 'actual_same_frame_RGB_local_pretrained_GroundingDINO',
                'execution_authorized': False,
                'limitations': ['box_has_no_instance_mask', 'image_category_is_hypothesis_not_identity',
                    'no_doorway_width_or_traversability_certification', 'no_scene_truth_or_unobserved_completion'],
                'official_documentation': 'https://huggingface.co/docs/transformers/model_doc/grounding-dino'}
            self.last_status = {'status': 'ready', 'model_id': MODEL_ID}
            if self.output_dir:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                (self.output_dir/'semantic_detector_metadata.json').write_text(json.dumps(self._metadata, indent=2)+'\n')
        except Exception as exc:
            self.last_status = {'status': 'initialization_failed', 'reason': str(exc)}
            raise RuntimeError('Local Grounding DINO initialization failed: '+str(exc)) from exc

    def metadata(self):
        return {**copy.deepcopy(self._metadata), 'statistics': copy.deepcopy(self.stats)}

    def _record(self, frame, status, *, detections=(), reason=None, wall_seconds=None):
        self.last_status = {'status': status, 'evidence_id': frame.get('id'), 'actor': frame.get('actor'),
            'carrier': frame.get('carrier', frame.get('actor')), 'time': frame.get('time'), 'epoch': frame.get('epoch'),
            'reason': reason, 'fresh_detection_count': len(detections)}
        if wall_seconds is not None:
            self.last_status['inference_wall_seconds'] = round(wall_seconds, 4)
        if self.output_dir:
            row = {**self.last_status, 'model_id': MODEL_ID, 'source': 'actual_same_frame_RGB_local_pretrained_GroundingDINO',
                'detections': list(detections), 'box_reuse': False}
            with (self.output_dir/'semantic_detections.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')

    def __call__(self, frame, depth=None):
        with self._lock:
            identifier = frame.get('id')
            if not isinstance(identifier, str) or not identifier:
                raise ValueError('Semantic detector requires the original sensor evidence ID')
            if identifier in self._seen:
                self.stats['skipped_frames'] += 1
                self._record(frame, 'skipped', reason='same_acquisition_already_considered')
                return []
            self._seen.add(identifier)
            self._seen_order.append(identifier)
            if len(self._seen_order) > 512:
                self._seen.remove(self._seen_order.popleft())
            allowed, reason = self.schedule.assessment(frame)
            if not allowed:
                self.stats['skipped_frames'] += 1
                self._record(frame, 'skipped', reason=reason)
                return []
            self.schedule.mark(frame)
            started = time.monotonic()
            try:
                from PIL import Image
                image_path = frame.get('image_path')
                if not isinstance(image_path, str) or not image_path:
                    raise ValueError('Actual recorded RGB image_path is required')
                with Image.open(image_path) as source_image:
                    image = source_image.convert('RGB')
                # Period-separated class prompts follow the official HF API.
                text = '. '.join(self.labels)+'.'
                inputs = self.processor(images=image, text=text, return_tensors='pt').to(self.device)
                with self._torch.inference_mode():
                    outputs = self.model(**inputs)
                result = self.processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=self.threshold, text_threshold=self.text_threshold,
                    target_sizes=[image.size[::-1]])[0]
                label_values = result.get('text_labels', result.get('labels', []))
                candidates = []
                for box, score, label in zip(result['boxes'], result['scores'], label_values):
                    if not isinstance(label, str) or not label.strip():
                        continue
                    coordinates = [float(v) for v in box.detach().cpu().tolist()]
                    confidence = float(score.detach().cpu().item())
                    if not all(math.isfinite(v) for v in [*coordinates, confidence]):
                        continue
                    x0, y0, x1, y1 = coordinates
                    coordinates = [max(0., min(float(image.width), x0)), max(0., min(float(image.height), y0)),
                                   max(0., min(float(image.width), x1)), max(0., min(float(image.height), y1))]
                    if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
                        continue
                    candidates.append({'label': label.strip().lower(), 'bbox_xyxy_px': coordinates,
                        'score': confidence, 'score_calibration': 'uncalibrated',
                        'source': 'actual_same_frame_RGB_local_pretrained_GroundingDINO',
                        'evidence_id': identifier, 'actor': frame['actor'], 'carrier': frame.get('carrier', frame['actor']),
                        'time': frame['time'], 'epoch': frame.get('epoch', 0), 'execution_authorized': False})
                detections = sorted(candidates, key=lambda row: row['score'], reverse=True)[:self.maximum_boxes]
                elapsed = time.monotonic()-started
                self.stats['inferences'] += 1
                self.stats['detections'] += len(detections)
                self.stats['inference_wall_seconds'] += elapsed
                self._record(frame, 'inferred', detections=detections, reason=reason, wall_seconds=elapsed)
                return detections
            except Exception as exc:
                self.stats['failures'] += 1
                self._record(frame, 'inference_failed', reason=str(exc), wall_seconds=time.monotonic()-started)
                raise RuntimeError('Local Grounding DINO inference failed for '+identifier+': '+str(exc)) from exc
