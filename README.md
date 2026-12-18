# mc_residual_rl_plugin

Deploys an mc_mjlab residual policy on an unmodified mc_rtc base controller, with
a post-solve safety filter. The `master` branch builds the core without a robot
or policy export. To build the plugin, select one format 4 export with
`RESIDUAL_POLICY_EXPORT`. This branch includes the G1 exports, simulator
configurations and integration tests. See the [G1 deployment guide](G1.md)
for the default export and build instructions.

The deploy unit is an mc_rtc `GlobalPlugin`, `ResidualPolicy`, built once per
export. Its `after()` runs once the controller has solved and mc_rtc has
converted the control robot into the output robot (`MCGlobalController::run`).
mc_mjlab adds the residual at the same point, so the QP never integrates it,
exactly as in training. Nothing of the base controller is linked or patched.

The residual goes into the robot the interface sends to the drives
(`command_robot`). mc_mujoco and the mc_rtc interfaces that read
`MCGlobalController::robot()` send the output robot, the default. For interfaces
that send the controller's robot directly, set `command_robot: control`. The
plugin restores the base joints in `before()` ahead of the next solve because
the controller's robot also holds the QP state.

## One tick

1. `q_base`: the residual joints of the command robot, the converted output
   robot by default.
2. Every `policy_dt / dt` ticks, build the observation and run the
   ONNX actor through RL-QP's `RLPolicyInterface`, unmodified. The action maps
   to the residual `r` with the export's scale and clip. This also runs in
   shadow mode, and is always logged.
3. Ramp the authority `a` towards 1 when armed and towards 0 otherwise, over
   `authority_ramp_s`. Then `q_des = q_base + a r`.
4. `q_cmd = filter(q_base, q_des, state)`. It is written to the command robot
   only when `a > 0`. In shadow mode the full residual goes through the filter
   and is logged, so filter activity can be measured before arming.

The `actions` observation term is the residual actually sent, `q_cmd - q_base`.
It is zero while nothing is sent, which matches mjlab's executed residual.

## The export

mc_mjlab writes it with `scripts/export_policy.py`:

| File | Content |
| --- | --- |
| `policy.onnx` | Deterministic actor: normalizer, MLP, tanh. Metadata `joint_names` (the residual joints) and `observation_names` |
| `deploy.json` | Observation layout, residual map, timing, fall limits, robot, model sha256, the checkpoint's full `base_controller_provenance` |
| `deploy.h` | The same manifest as C++ constexpr data in the types of `src/export_types.h`, plus the sha256 of `deploy.json`. The plugin compiles it |
| `trace.json` | 250-step reference rollout: observations, actions, requested and executed residuals. Used only by `policy_parity` |

```sh
cd ~/git/mc_mjlab
uv run --no-sync python scripts/export_policy.py \
  --task <task id> --checkpoint <run>/model_1999.pt \
  --out ~/workspace/src/mc_residual_rl_plugin/exports/<name>
```

The exporter checks the ONNX file against torch on the trace before writing it.

### The IMU sources

Format 4 reads the root's angular velocity and heading from the root IMU, the
robot's default body sensor, which must ride on the root body:

- `imu_angular_velocity` is the gyro, rotated into the root body. The state
  estimate may provide a different yaw rate depending on the observer.
- `imu_heading_change` is the IMU's fused yaw relative to its value when the
  plugin arms (until then, to its first sample). The plugin samples it in
  `before()` so the Attitude observer can overwrite the orientation later
  without changing this measurement.

## What the build checks

`src/exported.h` includes the export's `deploy.h` and checks it with
`static_assert`, so a mismatch between the export and this code fails the build:

| Rule | Example of what breaks it |
| --- | --- |
| Every term's source is a `Source` this code implements | The exporter maps a term to a new source |
| Every `Source` has a width and a compute case (`-Werror=switch`) | A source is added to `export_types.h` without its code |
| A term's `frame_dim` is what its source computes: 3, 1, or one value per listed joint or datastore key | A term changes width in training |
| `executed_residual` lists the residual joints in action order | The residual joint set changes |
| `joint_torque_fraction` has a positive effort limit per joint | |
| The residual arrays match the joint count, clips and bounds are ordered, joints are unique | |
| The residual offset is zero | RL-QP returns zeros when inference fails, so with a zero offset a failure is a zero residual |
| `format_version` is the one `exported.h` reads | An export from an older exporter |

A failing term is named by its index, as in `CheckTerm<3>`. The
`export_check_*` tests break each rule in `tests/export_fixture/deploy.h` and
expect its message.

What depends on the running robot and controller is checked at bind time:
- the joints, bodies and datastore keys the terms name;
- the RobotModule's position bounds against training's;
- the training identity (below);
- the model file's sha256.

## Build

The core requires CMake 3.22 or later, a C++17 compiler, mc_rtc, eigen-quadprog,
sch-core and OpenSSL. Adjust the prefix path to your installation.

```sh
cmake -S . -B build-core -DRESIDUAL_POLICY_EXPORT= -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH="$HOME/workspace/install;/opt/ros/jazzy"
cmake --build build-core -j 4
ctest --test-dir build-core --output-on-failure
```

For a deployable plugin, supply the export directory and the RL-QP checkout
with its bundled ONNX Runtime.

```sh
git clone https://github.com/isri-aist/new-rl-qp-controller ~/git/new-rl-qp-controller
git -C ~/git/new-rl-qp-controller checkout 5c5b15e
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH="$HOME/workspace/install;/opt/ros/jazzy" \
  -DRESIDUAL_POLICY_RLQP_ROOT="$HOME/git/new-rl-qp-controller" \
  -DRESIDUAL_POLICY_EXPORT=/absolute/path/to/export
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

Configure reads `deploy.json` for the controller and robot, checks the model's
sha256, and refuses a `deploy.h` that was not written with that `deploy.json`.
CMake adapts the namespace in a build-local copy of `deploy.h` for compatibility
with existing mc_mjlab exports. The plugin compiles this copy and reads no
manifest at run time. At startup it
reads only `policy.onnx`, which must still hash as exported. To deploy another
export, configure another build directory. With `RESIDUAL_POLICY_EXPORT` empty, only
the core library, compile checks and G1 safety filter test are built.

## Init and tick

`bind()` runs at start and at every controller reset or switch. It resolves
everything that has a name, and allocates every buffer:
- joint indices, in `refJointOrder` and the mbc;
- body indices: the root and the site parents;
- datastore calls: the phase and completion scalars, and the anchor frame;
- the observer pipelines that gate the estimate;
- the site transforms, the inverse effort limits, and the tilt threshold.

`after()` then only reads state, switches on each term's `Source`, infers every
`policy_dt`, filters and writes. The filters keep their QP matrices, Jacobians
and target vectors as members, sized at construction. RL-QP's `predict` still
allocates its input and output buffers on each call. That
code is used unmodified.

The plugin lands in `build/plugins/` with its defaults in
`build/plugins/etc/ResidualPolicy.yaml`. mc_rtc dlopens every library in a
plugin path, which is why the plugin gets a directory of its own.
`cmake --install` puts the same two files in mc_rtc's plugin directory and
installs nothing else. The defaults set `auto_arm: false`, so an installed plugin
starts in shadow.

## Identity check against training

Arming is refused unless the running stack is the one the checkpoint was trained
against. The check runs at every controller reset or switch, using the
checkpoint's `base_controller_provenance`:

- The enabled controller and the main robot module must be the recorded ones.
- Every recorded controller config file must have the same sha256. Every file
  that was absent at training (the user's controller configs) must still be absent.
  A controller config that mc_rtc would also load and that training did not
  record is a mismatch. That covers `<ControllerModulePath>/etc/<Controller>.yaml`
  and the user's per-robot file.
- Every recorded controller binary must have the same sha256. Training's build
  was `git_dirty`, so the binary hash is the identity and the git commit is
  informational. The library that holds the running controller's code (found
  with `dladdr`) must be one of the recorded binaries.
- The process-level `mc_rtc.yaml` files differ per deployment by design. Only
  the `Timestep` of the project file is compared.
- The PD gains file is compared like any other file.

Each difference listed in `allowed_differences` is logged as a warning and not
refused. Use a role (`pd_gains`, `controller_config_2`), a path, or
`controller_library`. On a mismatch the plugin stays in shadow mode, and
`Status` reads `shadow, arming refused: <reasons>`.

The binary checks are too strict for deployment off the training machine: a
rebuild elsewhere, even from the same sources, has other paths and other bytes.
Until mc_mjlab records a controller identity that survives a rebuild (deferred,
see `collect_controller_artifacts` in mc_mjlab's `docs/coupling.md`),
`allowed_differences: [controller_binary]` waives all of them: the artifact
hashes, missing artifacts, and the running library. The configs, controller,
robot and `Timestep` are still checked.

## Safety filter

Both filters share a per-joint box on `q_cmd`:

- **Position:** `[q_min + m, q_max - m]` from the robot module, with
  `m = position_margin`.
- **Torque** (`torque_limit: true`): the mc_mujoco position drive is
  `kp (q_cmd - q) + kd (qd_cmd - qd)`. Bounding that by the effort limits gives
  an interval on `q_cmd`, from the measured `q`, `qd` and the gains published as
  `<robot>::GetPDGains`. While the gains are unknown, only the position box
  applies and arming is refused.
- **Never fight the base:** every bound is widened to contain `q_base`, so only
  the residual is restricted. A base command past a limit passes unchanged.

Self-collision pairs default to the module's `minimalSelfCollisions()`, the set
the base constrains (`collisions: useMinimal: true`). `filter.collisions`
overrides them.

| | `closest_safe` | `mc_rtc_qp` |
| --- | --- | --- |
| Method | `min \|q - q_des\|²` subject to the box and to each pair's distance, linearized at `q_base`: `d + g·Δ >= s + (1-γ)(d - s)`, with `s = min(sDist, d)`. One dense QP (eigen-quadprog) | A private robot copy and mc_rtc QP (`KinematicsConstraint` dampers, `CollisionsConstraint`), whose `PostureTask` tracks `q_des`, fed forward with the base's velocity and acceleration |
| When nothing binds | `q_cmd = q_des`, bit for bit | Smoothed: a residual step arrives 4 to 20 ms late, depending on `stiffness` (67 % within 20 ms at 9e4) |
| State | None | Re-seeded from the base output whenever authority is zero |
| Limits | First-order in collision distance. | Velocity dampers on joints and pairs, as in the base |
| On solver failure | `q_cmd = q_base`, a non-latching cut | Same |

Choose with `filter.type`, which is required: there is no default, and without it
the plugin stays inert with `Status` naming the missing key. `closest_safe` keeps
the policy's command exact, which is what training saw. `mc_rtc_qp` runs mc_rtc's
own QP solver and constraints; use it when the residual should also respect
velocity dampers and you can accept its lag. The old names `projection` and
`follower` are refused.

## Configuration

The defaults are in `etc/ResidualPolicy.in.yaml`, except `filter.type`, which has
none. A controller sets it and overrides the rest from
`<ControllerModulePath>/etc/<Controller>/plugins/ResidualPolicy.yaml`:

```yaml
auto_arm: false           # true: arm as soon as every check passes
authority_ramp_s: 2.0
allow_degraded: false     # arm while a term is filled from a stand-in
state_observer: KinematicInertial
max_anchor_jump: 0.05     # [m] per tick, the observer's own threshold
allowed_differences: []
command_robot: output     # or control: the robot the interface sends (see above)
filter:
  type: closest_safe      # required: closest_safe or mc_rtc_qp
  position_margin: 0.02
  torque_limit: false
  gamma: 1.0              # closest_safe
  stiffness: 9.0e4        # mc_rtc_qp
```

## Arming and status

The plugin starts in shadow mode. Its runtime interface:

| Datastore call | GUI (`Plugins/ResidualPolicy`) |
| --- | --- |
| `ResidualPolicy::Arm() -> bool` | Arm button |
| `ResidualPolicy::Disarm()` | Disarm button |
| `ResidualPolicy::Armed() -> bool`, `Authority() -> double`, `Status() -> string` | Status, identity and authority labels |
| | `Residual`: one read-only slider per residual joint |

The `Residual` sliders show the policy's residual per joint in radians, before
authority and the filter, so they move in shadow too. Each spans training's clip
range for that joint. Dragging one does nothing; it snaps back on the next update.

`Arm` succeeds only when all of these hold: the identity check passed, a
policy step has run, the state estimate is valid, the inputs are not degraded
(unless allowed), and, with `torque_limit`, the gains are known. With
`auto_arm`, the plugin retries every tick until it can arm. Only `Disarm`
cancels a pending auto-arm.

| Event | Response |
| --- | --- |
| `Disarm` | Ramp out over `authority_ramp_s` |
| Degraded inputs (not allowed) | Ramp out holding the last request. Inference and logging continue |
| Estimate invalid: the observer pipeline failed, or the estimated root or an anchor frame jumped more than `max_anchor_jump` | Instant cut. A pending auto-arm re-arms once the estimate is valid again |
| Filter solver failure | Instant cut, same re-arming rule |
| Root below training's height limit or past its tilt limit, or a non-finite observation or action | Instant cut, latched until the next controller reset |

Log entries are prefixed `ResidualPolicy_`: `status`, `authority`,
`observation`, `action`, `requested`, `command`, `executed`, `inference_us`,
and the filter's `position_active`, `torque_active`, `collision_active`,
`min_distance` and `max_correction`.

## Tests

| Test | What it checks |
| --- | --- |
| `policy_parity` | RL-QP inference on the trace observations matches the recorded actions (< 1e-5). The residual map matches the recorded residuals (< 1e-6) |
| `export_check_valid` | The fixture `deploy.h` compiles against `exported.h` |
| `export_check_<rule>` | A fixture breaking one rule fails to compile with that rule's message: unknown source, `frame_dim`, residual offset, action order, effort limit |

## Future development

### Residual feedback on controller inputs

Explore using `before()` to add a learned correction to a nominal controller
input. For example, a policy could adjust a desired velocity based on the
robot's observed state. On each tick, the controller would receive
`v_ref = v_nominal + authority * delta_v` and solve its QP with that reference.
In this mode, `after()` would leave the controller's joint commands unchanged.

Choose an input the controller exposes before the solve and verify that it
consumes the corrected value that tick. Always start from the nominal input
so a correction held between policy evaluations cannot accumulate. Train and
export a policy for that input, including its units, bounds and observation
timing. The current exports predict joint position offsets in radians.

Test that a zero correction or shadow mode reproduces the base controller.
With a fixed correction, check the reference consumed by the solver across
multiple ticks and verify that disarming, resetting or switching controllers
leaves no stale offset.

### Other follow-up work

- **Training and deployment timing.** Replay the same scenario with and
  without a one-period controller delay. Vary force feedback separately to
  isolate its effect on tracking error and filter activity.
- **Inference latency.** Measure worst-case inference time against the
  controller timestep. Check whether reusing RL-QP's input and output buffers
  reduces jitter while preserving `policy_parity`.
- **Controller identity across builds.** Record the source revision, local
  changes, build options and dependency versions with each checkpoint.
  Evaluate which rebuilds can be verified without waiving all controller
  binary checks.
