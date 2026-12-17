# Controller asynchronous data flow

Scope: controller-side refactoring only. The DSAC implementation and model are unchanged.

## Current execution path

```text
DSAC Policy (about 100 ms)
  -> DSAC_ACTION shared-memory channel
  -> SharedControl::receive (currently called from the SDK callback)
  -> DsacJointDeltaAdapter (action + measured q -> absolute JointTarget)
  -> JointControlCycle::tick
  -> RuckigJointTrajectory + SafetySupervisor
  -> SDK callback returns JointPosition (SDK sends the command)
```

Feedback and status currently share the callback path:

```text
SDK state reception (configured for 10 ms; each update waits up to 50 ms)
  -> SDK state cache
  -> callback calls getStateData(q, dq, ddq)
  -> JointControlCycle uses measured q and dq
  -> SharedControl::publish writes ROBOT_STATE
  -> DSAC reads the latest state for its next observation
```

The callback therefore performs state reads, shared-memory reads and writes, target conversion,
trajectory generation, supervision, and command creation. Its required cadence is 1 ms.

## Intended asynchronous boundaries

```text
SDK state reception
  -> state receiver thread reads q, dq, ddq
       -> latest state snapshot
       -> ROBOT_STATE publication

latest state snapshot + DSAC_ACTION
  -> 1 ms control thread advances control cycle and trajectory
       -> latest command snapshot
  -> SDK 1 ms callback reads command snapshot -> robot
```

The state receiver owns SDK state updates, state reads, local receive sequence/time, and ROBOT_STATE
publication. The control worker owns target acceptance, target conversion, trajectory state, and
output supervision. It runs at 1 ms and consumes the latest feedback snapshot, so trajectory
advancement is independent of the 10 ms feedback arrival cadence. The SDK callback only reads a
complete command snapshot and returns it.

## Thread ownership and safety rules

- One asynchronous worker owns each `JointControlCycle` and `RuckigJointTrajectory` instance.
- The callback does not read shared memory, call `getStateData`, allocate, or wait for another thread.
- Feedback snapshots carry sequence, local receive time, validity, q, dq, and ddq.
- Command snapshots carry target sequence, publication time, q command, and terminal/fault state.
- Repeated DSAC actions do not refresh their original timestamp.
- A stale feedback snapshot or stale command snapshot cannot be treated as current. The configured
  failure path must be explicit and observable.
- This architecture is for offline validation until SDK cross-thread state access and real-time
  scheduling behavior are independently verified. It does not establish hardware real-time or
  safety certification.

## Existing modules to assess during refactoring

- `SharedControl`: shared-memory target input and ROBOT_STATE output are currently combined.
- `JointControlCycle` and `RuckigJointTrajectory`: control-worker-owned trajectory state.
- `LatestTargetMailbox`: target mailbox. It is not yet the SDK command-output mailbox.
- `RealtimeJointPositionDriver`: currently combines SDK state reads, control computation, status
  publication, and command return in one callback.
- `controller/next`: offline Planner/Cursor replay API. It is not part of the SDK execution path.

