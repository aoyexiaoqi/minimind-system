#!/usr/bin/env python3
"""Regression tests for the Sprint 2 continuation LR schedule (A2 fix).

Covers the four frozen scenarios:
  1. Resume at step_1200, baton-1 frozen curve (5-step linear warmup to
     1e-4, cosine decay over the next 25 steps to the 3e-05 floor):
     LR at steps 1201..1230 matches the frozen curve point by point.
  2. Steps 1231..1800: LR never exceeds the 3e-05 floor and never rises
     (the old lambda's 50-step periodic re-rise must not reappear).
  3. Resume at step_1800 with the baton-2 constant mode: LR is a constant
     3e-05 (no warmup segment).
  4. Checkpoint save -> resume mid-baton: the restored schedule keeps the
     ORIGINAL anchor, so the LR trajectory equals the uninterrupted one.

Run with the ckpt-read venv (torch.load of the simulated checkpoint):
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    ~/workspace/.venvs/ckpt-read/bin/python tests/test_lr_schedule.py
Exits 0 when every scenario passes, 1 otherwise.
"""
import math
import os
import sys
import tempfile
import types

# sprint1_common imports the MiniMind model package from the training
# machine's /content/work tree, which does not exist locally. The LR
# schedule is pure math, so stub the model module before importing it.
_model_pkg = types.ModuleType('model')
_model_pkg.__path__ = []
_model_mod = types.ModuleType('model.model_minimind')


class _Stub:
    def __init__(self, *args, **kwargs):
        pass


_model_mod.MiniMindConfig = _Stub
_model_mod.MiniMindForCausalLM = _Stub
sys.modules['model'] = _model_pkg
sys.modules['model.model_minimind'] = _model_mod

_STAGING = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'kaggle-staging', 'sprint1')
sys.path.insert(0, os.path.normpath(_STAGING))

import torch  # noqa: E402
import sprint1_common as C  # noqa: E402

PEAK, FLOOR = 1e-4, 3e-5
FAILURES = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  [{detail}]' if detail else ''))
    if not ok:
        FAILURES.append(name)


def frozen_curve(step, anchor=1200):
    """Independent restatement of the frozen baton-1 curve (test oracle)."""
    k = step - anchor
    if k <= 0:
        return FLOOR
    if k <= 5:
        return FLOOR + (PEAK - FLOOR) * k / 5
    if k <= 30:
        return FLOOR + 0.5 * (PEAK - FLOOR) * (1 + math.cos(math.pi * (k - 5) / 25))
    return FLOOR


# --- Scenario 1: 1201..1230 matches the frozen curve point by point --------
state = C.lr_schedule_state(mode='continuation', anchor_step=1200,
                            warmup_steps=5, cosine_steps=25,
                            peak=PEAK, floor=FLOOR)
bad = [s for s in range(1201, 1231)
       if not math.isclose(C.lr_at_state(state, s), frozen_curve(s),
                           rel_tol=0.0, abs_tol=1e-12)]
check('S1 warmup+cosine 1201..1230 == frozen curve', not bad,
      f'mismatches: {bad[:5]}')
check('S1 step 1205 hits peak 1e-4 exactly',
      math.isclose(C.lr_at_state(state, 1205), PEAK, rel_tol=0.0, abs_tol=1e-12),
      f"lr(1205)={C.lr_at_state(state, 1205):.6e}")
check('S1 step 1230 lands on floor 3e-05',
      math.isclose(C.lr_at_state(state, 1230), FLOOR, rel_tol=0.0, abs_tol=1e-12),
      f"lr(1230)={C.lr_at_state(state, 1230):.6e}")

# --- Scenario 2: 1231..1800 pinned at the floor, never rises ---------------
tail = [C.lr_at_state(state, s) for s in range(1231, 1801)]
check('S2 1231..1800 all == floor 3e-05',
      all(v == FLOOR for v in tail),
      f'min={min(tail):.6e} max={max(tail):.6e}')
check('S2 1231..1800 non-increasing (no periodic re-rise)',
      all(b <= a for a, b in zip(tail, tail[1:])))

# --- Scenario 3: constant mode from step_1800 ------------------------------
const_state = C.lr_schedule_state(mode='constant', anchor_step=1800,
                                  warmup_steps=0, cosine_steps=0,
                                  peak=FLOOR, floor=FLOOR)
vals = [C.lr_at_state(const_state, s) for s in range(1801, 2101)]
check('S3 constant mode 1801..2100 all == 3e-05',
      all(v == FLOOR for v in vals),
      f'first={vals[0]:.6e} last={vals[-1]:.6e}')

# --- Scenario 4: save checkpoint at 1500, resume, trajectory identical -----
full = [C.lr_at_state(state, s) for s in range(1201, 1801)]
with tempfile.TemporaryDirectory() as td:
    ckpt = os.path.join(td, 'step_1500.pt')
    torch.save({'step': 1500, 'lr_state': state}, ckpt)
    st = torch.load(ckpt, weights_only=False)
restored = st['lr_state']
check('S4 restored anchor stays 1200 (not re-anchored to 1500)',
      restored['anchor_step'] == 1200, f"anchor={restored['anchor_step']}")
resumed = ([C.lr_at_state(state, s) for s in range(1201, 1501)]
           + [C.lr_at_state(restored, s) for s in range(1501, 1801)])
check('S4 save/resume trajectory == uninterrupted trajectory',
      resumed == full)

# --- Bonus: the frozen Sprint 1 schedule is untouched -----------------------
check('B1 legacy lr_at(120)=3e-4, lr_at(960)=3e-4, lr_at(1200)=3e-5',
      math.isclose(C.lr_at(120), 3e-4, abs_tol=1e-12)
      and math.isclose(C.lr_at(960), 3e-4, abs_tol=1e-12)
      and math.isclose(C.lr_at(1200), 3e-5, abs_tol=1e-12))

print()
if FAILURES:
    print(f'{len(FAILURES)} scenario(s) FAILED: {FAILURES}')
    sys.exit(1)
print('ALL SCENARIOS PASSED')
