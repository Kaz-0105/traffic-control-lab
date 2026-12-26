# Configuration (`config.yaml`)

[config.yaml](config.yaml) defines the simulation experiment. It is loaded first when you run `uv run main.py` (by `Config` in [config.py](config.py)). This guide explains what the settings control and how the code uses them.

[日本語](README.md) | English

## Contents

- [Structure and commonly changed settings](#structure-and-commonly-changed-settings)
- [Terms](#terms)
- [Experiment and simulation](#experiment-and-simulation)
- [DRL controller](#controllerdrl-deep-reinforcement-learning)
- [MPC controller](#controllermpc-model-predictive-control)
- [SCOOT controller](#controllerscoot-literature-based-implementation)
- [Legacy SCOOT controller](#controllerscoot_legacy-legacy-scoot)
- [Max-Pressure controller](#controllermax_pressure-max-pressure)
- [Outputs](#outputs)
- [How settings select output directories](#how-settings-select-output-directories)
- [Settings that currently have no effect](#settings-that-currently-have-no-effect)
- [Other files in `config/`](#other-files-in-config)

## Structure and commonly changed settings

`config.yaml` has four top-level sections. Controller-specific settings are grouped under `controller`.

| Section | Contents | When used |
| --- | --- | --- |
| `experiment` | Seed, layout, inflow pattern, and other case details | Always |
| `simulation` | Duration, time step, parallelism, and runtime settings | Always |
| `controller` | Controller type and its parameters | For the selected controller |
| `outputs` | Evaluation metrics and road-level output options | Always |

Choose the method with `controller.type`. Its settings live under `controller.drl`, `controller.mpc`, `controller.scoot`, `controller.scoot_legacy`, or `controller.max_pressure`. Only the selected method's settings are used. `config.py` converts this public schema to the internal format expected by the existing code. Saved configuration snapshots retain the legacy internal format. Legacy input files with top-level `simulator`, `drl`, and `save` keys (for example, a copy of the settings saved in a results folder) are still accepted, but new files should use the schema documented here. **Mixing top-level keys of the new form (with `experiment`) and the legacy form in one file is an error (`CFG-002`).**

| Task | Settings |
| --- | --- |
| Select a controller | `controller.type` |
| Select a network, inflow, turn ratio, and random seed | `experiment.layout` / `experiment.inflow` / `experiment.turn_ratio` / `experiment.seed` |
| Set duration and time step | `simulation.duration_seconds` / `simulation.time_step_seconds` |
| Switch DRL training/evaluation | `controller.drl.mode` |
| Set the DRL stopping condition | `controller.drl.stopping.episodes` or `.interval` |
| Select saved metrics | `outputs.performance_metrics` |

Common per-experiment changes include switching the controller, layout, inflow pattern, or seed. For a quick run, reduce `simulation.duration_seconds` to about 200 seconds; do not commit temporary test values. To continue DRL training, increase `controller.drl.stopping.episodes`.

## Terms

| Term | Meaning |
| --- | --- |
| Step | A control interval. One step is `simulation.time_step_seconds` seconds; most durations are expressed in steps. |
| Signal group | A signal for one movement (left, through, or right) from one incoming road. Its number is `(road ID - 1) × (number of roads - 1) + movement ID`. At a four-way intersection, movement IDs 1, 2, and 3 mean left, through, and right. |
| Phase | A combination of signal groups that receive green at the same time. Defined in CSV files under [meta/phases/](meta/phases/). |
| Stage | One part of the ordered phases that make up a SCOOT cycle. |
| Intersection shape | Number of roads: 3 (three-way), 4 (four-way), or 5 (five-way). Configuration keys use `3-road`, `4-road`, and `5-road`. |

## Experiment and simulation

```yaml
experiment:
  seed: 1
  layout: 7-4-1
  inflow: balanced_800
  turn_ratio: per_intersection_1-7

simulation:
  duration_seconds: 500
  time_step_seconds: 2
  red_steps: 1
  max_workers: 7
  backend: vissim
  sumo:
    step_length_seconds: 1
    gui: false
    interface: traci
    teleport_seconds: -1
    cache_dir: data/sumo_cache
    vehicle_types: {...}
  traffic:
    desired_speed_offset_kmh: [-2, 8]
    turn_lateral_acceleration: 3.0
  runtime:
    debug_enabled: false
    config_reload_enabled: false
```

| Key | Type / unit | Description |
| --- | --- | --- |
| `controller.type` | `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure` | Controller to use. Other values cause an error. |
| `experiment.seed` | Integer | Vissim random seed (for example, vehicle generation). Used by MPC, both SCOOT controllers, Max-Pressure, and DRL `test`. DRL `train` instead chooses a random seed from 101–10000 for each episode. |
| `experiment.layout` | String | Layout name, e.g. `9-4-1-short-branch`. The code searches under `layout/`; omit the group directory. See [layout/README.en.md](../layout/README.en.md). |
| `experiment.inflow` | String | Inflow pattern ID, e.g. `balanced_800`. Volumes per road come from `demand/inflows/<ID>.yaml` in the layout. Available patterns vary by layout (`uv run python -m libs.demand list`). |
| `experiment.turn_ratio` | String | Turn-ratio pattern ID, e.g. `all_3`. Turn-ratio templates per intersection and input road come from `demand/turn_ratios/<ID>.yaml` in the layout. Results are saved under `data/performance_metrics/<layout>/<turn_ratio>/<inflow>/`. |
| `simulation.duration_seconds` | Seconds | Duration of one simulation. Vissim is configured for this duration plus two seconds to allow Python to take control of the signals at startup. |
| `simulation.time_step_seconds` | Seconds | Control interval. Vissim advances by this amount per step, when state is collected and a phase is selected. Queue, delay, and detector measurements use this interval too. |
| `simulation.red_steps` | Steps | All-red steps between phase changes. **The current signal implementation always applies one step; this setting currently affects only SCOOT calculations and output-directory matching.** See [Settings that currently have no effect](#settings-that-currently-have-no-effect). |
| `simulation.max_workers` | Integer | Number of threads for per-intersection work such as state updates and optimization (`ThreadPoolExecutor` in `libs/executor.py`). It does not run multiple simulations at once. |
| `simulation.backend` | `vissim` / `sumo` | Simulator to use; `vissim` when omitted. With `sumo`, run `uv run --group sumo main.py`; results go under `data/sumo/` (see [docs/operations/sumo.md](../docs/operations/sumo.md)). Not part of the save-folder comparison, because each backend has its own data folder. |
| `simulation.sumo.step_length_seconds` | Seconds | Used only with `backend: sumo`. SUMO's internal step; must divide `time_step_seconds`. |
| `simulation.sumo.gui` | Boolean | Show the simulation in `sumo-gui`. |
| `simulation.sumo.interface` | `traci` / `libsumo` | How to connect to SUMO. `libsumo` is faster but cannot use the GUI. |
| `simulation.sumo.teleport_seconds` | Seconds | Time before a stuck vehicle is removed (teleported); `-1` never removes it. |
| `simulation.sumo.cache_dir` | Path | Where SUMO networks converted from the Vissim network are kept (not in git). |
| `simulation.sumo.vehicle_types` | `length` and `vClass` per vehicle category | SUMO vehicle types. The lengths are provisional and not yet checked against Vissim. |
| `simulation.traffic.desired_speed_offset_kmh` | [lower, upper] (km/h) | Desired-speed range: uniform in [max speed + lower, max speed + upper], where the max speed is `max_speed` in `roads.csv`. Vissim (written via COM) and SUMO use the same values (unify-speed-settings). Not part of the save-folder comparison. |
| `simulation.traffic.turn_lateral_acceleration` | m/s² | Lateral acceleration for turning speeds: √(acceleration × turn radius), capped by the max speed. Not part of the save-folder comparison. |
| `simulation.runtime.debug_enabled` | Boolean | If true, advances Vissim for 30 seconds before signal control begins, useful for checking with vehicles already present. |
| `simulation.runtime.config_reload_enabled` | Boolean | If true, watches `config.yaml` and reloads changes at the start of the next simulation/episode. Useful for changing settings during long DRL training. |

| Controller | Simulations per invocation |
| --- | --- |
| `mpc` / `scoot` / `scoot_legacy` / `max_pressure` | One, ending after `simulation.duration_seconds` |
| `drl` (`test`) | One |
| `drl` (`train`) | Reopens Vissim for each episode and repeats until `controller.drl.stopping` is met |

## `controller.drl` (deep reinforcement learning)

There is one Q-network (master agent) per intersection shape (number of roads and lanes). Local agents for intersections of the same shape share it. Following Ape-X, local agents collect experience and the master agent learns from it.

### Basic settings and stopping

| Key | Description |
| --- | --- |
| `mode` | `train` or `test`. `test` runs once with ε = 0 and saves metrics to `data/performance_metrics`; `train` does not save evaluation metrics. |
| `run_name` | Set a name to train in a separate `config_*` even if the other settings are the same. `null`: not separated. |
| `test_checkpoint` | Model used for `test`: `latest` or an episode number kept in `model/history/`. |
| `phases` | Number of phases available in `test` (4 / 8 / 17); only phase IDs 1 through this value are used. **Ignored in `train`**, which uses every phase with `active_flg: 1` in [meta/phases/phases_4.csv](meta/phases/phases_4.csv) (currently 17). Excluded from training-directory matching so one model can be evaluated with different phase counts. |
| `decision_duration_steps` | Number of steps to hold a selected phase before choosing again. The throughput part of the reward also covers this many recent steps. |
| `action_phases.<road_count>-road` | Limits the Q-network outputs (selectable actions) to phases with id 1..N (and `active_flg` 1) in [meta/phases/](meta/phases/); `null` uses all phases. **Changing it changes the model shape** and the save-folder comparison (it is left out when all phases are used, so models saved before this setting existed are still found). With data augmentation, choose N so that rotated phases stay within 1..N. |
| `stopping.type` | `episode` or `interval`. |
| `stopping.episodes` | With `type: episode`, stop when the cumulative episode count reaches this value. Increase it to resume training. A value below the saved count raises `ValueError`. |
| `stopping.interval` | With `type: interval`, stop at each multiple of this cumulative episode count; each invocation advances by this interval. |

### Learning and Ape-X algorithm

| Key | Description |
| --- | --- |
| `learning.learning_rate` | Optimizer learning rate. |
| `learning.threshold` | Number of new samples to collect in the buffer before one training update. |
| `learning.batch.number` / `learning.batch.size` | Number of mini-batches per update and samples per mini-batch. |
| `learning.epoch` | Number of passes over the sampled mini-batches per update. |
| `learning.weight_decay` | Weight decay (L2 regularization) coefficient. |
| `learning.norm_clip` | Maximum gradient norm for clipping. |
| `algorithm.type` | Currently only `apex`. |
| `algorithm.apex.td_steps` | Number of future actions used for n-step TD error. One action lasts `decision_duration_steps`. |
| `algorithm.apex.local_agent.update_interval` | Number of Q-network uses before a local agent takes the master's latest weights. |
| `algorithm.apex.target_network.update_interval` | Number of master updates before copying Q-network weights to the target network. |
| `algorithm.apex.buffer.size` | Prioritized replay-buffer capacity in samples. |
| `algorithm.apex.buffer.file_capacity` | Samples per file when saving the buffer. |
| `algorithm.apex.buffer.priority.new_data` | `guaranteed`: every new sample is used exactly once in the next update; `initial_value`: give it priority `initial_value` and leave it to sampling (previous method). |
| `algorithm.apex.buffer.priority.max_new_ratio` | Upper limit of new samples in one update for `guaranteed`; the rest is carried over. |
| `algorithm.apex.buffer.priority.alpha` / `epsilon` | Priority = (\|TD error\| + `epsilon`)^`alpha`. |
| `algorithm.apex.buffer.priority.beta` | Strength of the importance-sampling correction (0: none). |
| `algorithm.apex.buffer.priority.initial_value` | Priority after a reset (and of new samples when `new_data` is `initial_value`). |
| `algorithm.apex.buffer.priority.reset.type` | When to reset the priorities of learned samples: `draws` when the draws reach `reset.draws_ratio` times the buffer's current size, `target` on target-network update, `episode` every `reset.interval` episodes, or `none`. `uv run python -m training sampling` shows the resulting sampling bias. |

### Observation

The observation describes features in an intersection → road → lane → vehicle hierarchy.

| Key | Feature |
| --- | --- |
| `vehicle.number` | Vehicles per lane to include, ordered from nearest the stop line; missing entries are padded with zero. |
| `vehicle.position` / `vehicle.speed` | Distance to stop line normalized by signal position / speed normalized by the road's speed limit. |
| `vehicle.route` | One-hot movement (left, through, right, etc.). |
| `lane.length` | Lane length normalized by the longest road in the intersection. |
| `lane.type` | One-hot lane type (left-turn branch, main, right-turn branch). |
| `lane.num_vehicles` | Vehicles in a lane normalized by lane capacity. |
| `road.queue` | Maximum queue length normalized by road length. |
| `road.delay` / `road.route` / `road.inflow` | Mean delay / turn ratios / inflow normalized by a per-lane reference value. |
| `intersection.phase` | One-hot encoding of the current phase. |
| `downstream.enabled` | If true, builds the same features as for input roads for each downstream road (the next intersection's input road, or the exit road) and adds them through a downstream encoder. Useful only for connected networks (`9-4-1` family). **Changing it changes the model shape** (downstream-state). |

> **Caution:** `LocalAgent._getState` currently creates all features regardless of these flags. The flags only change the network input size, so disabling only some features can cause a dimension mismatch. The vehicle features are omitted only when `vehicle.position`, `vehicle.speed`, and `vehicle.route` are all false.

### Exploration

The per-intersection ε values are in `layout/<group>/<layout_name>/epsilons.csv` (row 1 is intersection 1). Rows are assigned one per episode, advancing by one each episode.

| Key | Description |
| --- | --- |
| `exploration.random.type` | `normal`: uniform over available phases; `top_k`: uniform over the top `top_k.num_actions` Q-values; `num_vehs`: probability proportional to vehicles on movements served by each phase. |
| `exploration.random.top_k.num_actions` | Number of candidates for `top_k`. |

### Reward

Reward calculations are in [objects/controllers/drl/rewards.py](../objects/controllers/drl/rewards.py). `reward.type` is `waiting_vehicles`, `speedy_vehicles`, or `throughput`; `reward.common.gamma` is the discount factor.

| Type / key | Description |
| --- | --- |
| `waiting_vehicles` | Counts vehicles on incoming roads as waiting (-1) or not waiting (+1), adds vehicles that passed during the last `decision_duration_steps` (+1), and divides by the vehicle count. Per-vehicle weights and bonuses apply. |
| `waiting_vehicles.bonus.pass` | Multiplies passed-vehicle contribution by `1 + pass`. |
| `waiting_vehicles.bonus.movement` | Multiplies non-waiting and passed vehicles on movements green in the previous action by `1 + movement`, rewarding continuation of the same flow. |
| `waiting_vehicles.bonus.spillback` | Multiplies vehicles on spillback roads by `1 + spillback`. |
| `waiting_vehicles.weight.type` | Distance weight `exp(-ln2 × distance / half-distance)`: `exponential` uses `weight.exponential.half`; `queue_exponential` uses each road's `close_threshold`; `queue_all_exponential` uses the intersection's maximum `close_threshold`; null means no weighting. |
| `waiting_vehicles.weight.exponential.half` | Half-distance in meters for `exponential`. |
| `waiting_vehicles.scaler.type` | Reward scaling around `c = (3 - number_of_roads) / (number_of_roads - 1)` (-1/3 at four-way intersections): `tanh` uses `tanh(alpha × (r - c))`; `tanh_linear` uses tanh below `c` and `alpha × (r - c)` at/above `c`; null disables scaling. |
| `waiting_vehicles.scaler.tanh.alpha` / `tanh_linear.alpha` | Scaling slope. |
| `speedy_vehicles` | Vehicles at or below `threshold × road speed limit` count as -1; faster and passed vehicles count as +1; the result is divided by the vehicle count. `threshold` is the slow-speed fraction. |
| `throughput` | Number of vehicles passing during the last `decision_duration_steps`, divided by the number of steps [veh/step]. `baseline` is an unused normalization value; normalization is currently commented out. |

### Network and augmentation

The only current network type is `proto` ([proto_q_net.py](../objects/controllers/drl/neural_networks/apex/proto_q_net.py)). It aggregates features from vehicles to lanes, roads, and intersections, then uses a dueling head to produce phase Q-values.

| Key | Description |
| --- | --- |
| `network.proto.hidden_layers.number.<part>` | Hidden-layer count for `vehicle_encoder`, `vehicles`, `lane_encoder`, `lane`, `lanes`, `road_encoder`, `road`, `roads`, `intersection_encoder`, `intersection`, or `dueling`. |
| `network.proto.compression.type` | Hidden-width schedule: `linear` uses a fixed width difference; `geometric` uses a fixed ratio. |
| `network.proto.compression.rate.<part>` | Output width as a multiple of input width for each component. |
| `network.common.initialization.type` | Weight initialization: `he` or null (PyTorch default). |
| `network.common.activation_function.type` | `relu` or `leaky_relu`. |
| `network.common.activation_function.leaky_relu.alpha` | Negative slope for Leaky ReLU. |
| `augmentation.enabled` | Adds rotated state/action samples (four-way intersections only). Four equal lane counts allow 90°, 180°, and 270° rotations; matching opposite roads allow 180° only. Other shapes are not augmented. Phase mappings are in [meta/phases/symmetry_phases_4.csv](meta/phases/symmetry_phases_4.csv). |

## `controller.mpc` (model predictive control)

At each intersection, a mixed-integer program finds a phase sequence minimizing queued vehicles over the prediction horizon (with a phase-switch penalty). The controller repeatedly applies only the beginning of the sequence ([objects/controllers/mpc/mpc_controllers.py](../objects/controllers/mpc/mpc_controllers.py)).

| Key | Description |
| --- | --- |
| `horizon` | Prediction horizon [steps]. |
| `utilize_steps` | Optimized steps actually applied (at most `horizon / 2`). |
| `remained_steps` | Start the next optimization when the current plan has this many steps or fewer remaining; must be no greater than `utilize_steps`. Remaining steps are treated as fixed. |
| `min_successive_steps` | Minimum consecutive duration of a phase. |
| `num_max_changes` | Maximum phase changes within one horizon. |
| `branch_gap` | Right-turn branch position correction [m]. It is subtracted from distance to the branch; a negative value places the branch farther away in the model. |
| `bc_buffer` | Settings for saving MPC decisions for behavior cloning (`enabled`, `size`, `network_id`). **Behavior cloning is currently nonfunctional; keep `enabled: false`.** |
| `phases.<shape>` | Number of available phases: `3-road`: 4; `4-road`: 4 / 8 / 17; `5-road`: 10. IDs 1 through this value are used. |
| `objective_function.type` | Currently only `waiting_vehicles`. |
| `objective_function.waiting_vehicles.definition` | Queue formulation: 1 computes δw2 using δp; 2 computes δw2 without δp; 3 computes δw1 and δw2 without δp; 4 uses separate binaries for δw2 before/after a branch; 5 adds δp to 4. **Definitions 4 and 5 use `NewMpcController` in [objects/controllers/mpc/new_mpc_controllers.py](../objects/controllers/mpc/new_mpc_controllers.py).** |
| `objective_function.waiting_vehicles.range_type` | Queue range: `common` for all roads in an intersection or `separate` per road. |
| `objective_function.waiting_vehicles.queue_measurement.type` | `vissim` uses Vissim's measurement; `ema` applies an exponential moving average. |
| `objective_function.waiting_vehicles.queue_measurement.ema.alpha` | Weight of the new sample for `ema`. |
| `objective_function.waiting_vehicles.leader_detection.type` | `single` searches only the departing lane; `multiple` searches several lanes and accounts for queues reaching a branch. |
| `objective_function.signal_change.type` | Switch penalty indicator: `global` uses one binary for the intersection; `local` uses a binary per signal group. |
| `objective_function.signal_change.weight` | Weight of the phase-switch penalty. |

## `controller.scoot` (literature-based implementation)

This implementation follows published descriptions (Hunt et al. 1981, TRRL LR 1014; Robertson & Bretherton 1991, *IEEE Transactions on Vehicular Technology* 40(1)). SCOOT is a commercial product whose full details are not public, so describe this implementation as “SCOOT-like” in publications. Calculations are in [objects/controllers/scoot/scoot.py](../objects/controllers/scoot/scoot.py); per-step control is in [objects/controllers/scoot/scoot_controllers.py](../objects/controllers/scoot/scoot_controllers.py).

It uses only counts from upstream detectors (`input` measurement points). Counts are smoothed by cycle position to estimate a cyclic arrival profile; travel time and a platoon-dispersion model estimate arrivals at the stop line. The controller gradually adjusts splits, offsets, and cycle length. Connected intersections, identified from `road.upstream_road` (network connections recorded from Vissim connectors), form a region and share a cycle length. Isolated intersections do not optimize offsets.

| Key | Description |
| --- | --- |
| `stages.<shape>` | Ordered phase IDs in one cycle, defined in [meta/phases/](meta/phases/). For a four-way intersection, `[1, 3, 2, 4]` serves movements in that order. |
| `initial.stage_steps.<shape>` | Initial duration [steps] for each stage, in the same order and including all-red time. Connected intersections must have the same total (cycle length). |
| `limits.cycle.min` / `max` | Minimum and maximum cycle length [steps]. |
| `limits.stage.min` | Minimum stage length [steps], including all-red time. |
| `detector.smoothing` | Exponential-smoothing weight for the newest count when updating the cyclic arrival profile; uses a simple average when samples are sparse. |
| `dispersion.alpha` / `beta` | Robertson platoon-dispersion parameters. `alpha: 0` means no dispersion; only travel-time shift is applied. |
| `saturation_flow.per_lane` | Saturation flow per lane [veh/s]. |
| `saturation_flow.lane_groups` | Stop-line lane groups by shape and road type. `routes` movements share `lanes` lanes; shared movements divide flow according to turn ratios. |
| `split.change_steps` | Split optimization tries advancing, keeping, or delaying a stage transition by this many steps and selects the option with the lowest maximum saturation (except after the final stage). |
| `split.permanent_change_steps` | Changes the stored stage duration by this many steps in the selected direction. |
| `offset.enabled` | Enable offset optimization (connected intersections only). |
| `offset.change_steps` | At the final stage once per cycle, try advancing, keeping, or delaying the next cycle start by this many steps; select the lowest PI. |
| `offset.stop_weight` | Seconds of delay equivalent to one stop in PI = delay + `stop_weight` × stops. |
| `cycle.interval` | Interval between cycle optimizations [s]. |
| `cycle.target_saturation` | Target the shortest cycle length that keeps the most saturated intersection in a region at or below this saturation. |
| `cycle.change_steps` | Cycle-length adjustment [steps] per update. Uses the first row whose `max_cycle` is at least the current cycle; null means no upper limit. |

## `controller.scoot_legacy` (legacy SCOOT)

The previous SCOOT-like implementation is retained for comparison with past results ([objects/controllers/scoot_legacy/scoot_legacy_controllers.py](../objects/controllers/scoot_legacy/scoot_legacy_controllers.py)). It adjusts splits and cycle length using saturation-based normal adjustments and queue, no-passage, and blockage emergency adjustments.

| Key | Description |
| --- | --- |
| `initial.split` | Initial split for each phase [steps]. |
| `limits.cycle.min` / `max` | Minimum / maximum cycle length [steps]. |
| `limits.split.min` | Minimum split [steps]. |
| `adjustment.split.normal.saturation.threshold.up` / `down` | Increase split above the upper saturation threshold; decrease it below the lower threshold. |
| `adjustment.split.normal.saturation.max` | Maximum split change [steps] per adjustment. |
| `adjustment.split.emergency.priority` | Order for trying emergency adjustments: `queue` / `blocked` / `pass`. |
| `adjustment.split.emergency.queue` | Adjust when queue length as a fraction of road length crosses `threshold.up` or `threshold.down`; `max` caps the number of changes. |
| `adjustment.split.emergency.pass` | Increase split after no vehicle passes for `threshold` consecutive steps; `max` caps changes. |
| `adjustment.split.emergency.blocked` | Adjustment when downstream congestion blocks flow; `max` caps changes. |
| `adjustment.cycle.normal.saturation` | Saturation-based cycle adjustment, with the same structure as split adjustment. |
| `adjustment.cycle.emergency.queue` | Queue-based cycle adjustment; `max` caps the number of steps changed. |
| `constants.spillback_length` | Queue length, as a fraction of downstream branch-lane length, that counts as spillback at a branch. |
| `constants.flow_rate` | Initial maximum outflow for each movement [veh/s]. |

Set an adjustment's `enabled` to false to disable that emergency adjustment.

## `controller.max_pressure` (Max-Pressure)

Varaiya's (2013) Max-Pressure controller ([calculation](../objects/controllers/max_pressure/max_pressure.py), [per-step control](../objects/controllers/max_pressure/max_pressure_controllers.py)). Movement pressure is vehicles on the incoming movement minus vehicles on the destination road (weighted by turn ratio). It selects the phase with the greatest total pressure. Roads leaving the network are assumed uncongested (pressure 0).

`pressure_type` selects how incoming vehicles are counted. `movable` (default) counts, for each phase, only vehicles that could move if the phase were green: it skips vehicles blocked by a red movement or by an overflowing right-turn lane, and movements whose destination has no space at its entry. This is a modified version, not Varaiya's standard controller. `standard` counts every vehicle of the movement; where left-turning and through vehicles share a lane, it can stay stuck on a phase in which nobody moves (investigation, in Japanese). If the key is absent, `standard` is used. `vehicle_gap` [m] is the gap between stopped vehicles (`movable` only).

| Key | Description |
| --- | --- |
| `decision_steps` | Steps between phase decisions; also the minimum green duration, including all-red time. |
| `count_type` | Vehicles to count: `all` on the road or `queue` only. |
| `phases.<shape>` | Number of available phases (same choices as MPC): `3-road`: 4; `4-road`: 4 / 8 / 17. |

## Outputs

| Key | Description |
| --- | --- |
| `outputs.performance_metrics.queue` / `.delay` / `.speed` | Queue length (mean / max), delay, and mean speed. |
| `outputs.performance_metrics.calc_time` | Computation time per decision (`mpc` and DRL only; saved to `calc_time.parquet`). |
| `outputs.performance_metrics.outflow` / `.phase` / `.reward` | Outflow, selected phase, and reward (reward is DRL only). |
| `outputs.road_level_metrics_enabled` | Also save incoming-road metrics in `roads.parquet`. |
| `outputs.drl.checkpoint_interval` | Keep the model every N episodes in `model/history/ep<N>.pth` (`null`: latest only). |

Metrics are saved for MPC, SCOOT, legacy SCOOT, Max-Pressure, and DRL `test`; they are not saved during DRL `train`.

## How settings select output directories

Output paths are derived from configuration. **A matching directory is reused (overwriting results or continuing training); otherwise a new directory with the next number is created.** Each directory's `config.yaml` records the settings used for matching. For compatibility, saved comparison snapshots use internal keys such as `simulator`, `drl`, and `save`, rather than the public schema in `config/config.yaml`.

Evaluation metrics use `data/performance_metrics/<layout_name>/<inflow_name>/simulator_<N>/<controller>/config_<N>/`. The simulator folder is matched by `num_red_steps`, `simulation_time`, `time_step`, and seed. Controller-folder matching uses:

| Controller | Settings used for matching |
| --- | --- |
| `mpc` | `mpc` section except `bc_buffer`; `phases` only for shapes in the selected layout. |
| `scoot` / `scoot_legacy` | Entire selected section. |
| `max_pressure` | `max_pressure` section; `phases` only for shapes in the selected layout. With `pressure_type: standard`, `pressure_type` and `vehicle_gap` are left out, so results match folders saved before these keys existed. |
| DRL `test` | DRL settings excluding `mode`, `stopping`, `learning`, `augmentation`, `exploration`, `algorithm.apex.local_agent`, `target_network`, and `buffer.priority` (`run_name` and `test_checkpoint` are included only when they are not the defaults); only the selected `reward.type` and `network.type` settings are used. |

DRL training data uses `data/drl/simulator_<N>/config_<N>/`. The simulator folder is matched by `time_step` and `num_red_steps`; the config folder by the DRL section and intersection shapes (lane counts on each road). Matching excludes the settings listed for DRL `test` above and also excludes `phases`. Consequently:

- To share a model between `train` and `test`, keep all other settings the same, including settings omitted from matching.
- `layout_name`, `inflow_name`, seed, and simulation duration are not used for model matching. A model can be reused across layouts or inflow patterns if intersection shapes and DRL settings match.
- Changing learning rate or stopping settings does not create a new folder; training continues with the existing model.
- To train from scratch, remove the corresponding `config_<N>` directory or change a setting used for matching.

## Settings that currently have no effect

| Setting | Current behavior |
| --- | --- |
| `simulation.red_steps` | All-red time at phase changes is always one step, independent of this value (`SignalGroup.setSignalColors`). The value is used only in SCOOT green-time calculations and output-directory matching. |
| `controller.drl.phases` | Used only by `test`; `train` selects every phase with `active_flg: 1`. |
| Some `controller.drl.observation` flags | All features are still created; see the [observation note](#observation). |
| `controller.drl.reward.throughput.baseline` | Unused. |
| `controller.mpc.bc_buffer.enabled` | Enabling it fails because it tries to read fields (such as `features`) absent from the current DRL configuration. |

## Other files in `config/`

| Path | Contents |
| --- | --- |
| [config.py](config.py) | Loads `config.yaml` and layout CSV files; selects result directories. |
| [figure_config.yaml](figure_config.yaml) | Shared plot appearance settings (size, fonts, line width, etc.). |
| [meta/phases/](meta/phases/) | Phase definitions by intersection shape (`phases_<road_count>.csv`) and phase symmetries for augmentation (`symmetry_phases_4.csv`). |
| [meta/vehicles.csv](meta/vehicles.csv) | Vehicle mix (`category`, Vissim vehicle type number, share), used by both Vissim and SUMO. |
| [meta/turn_ratio/](meta/turn_ratio/) | Turn-ratio templates (`turn_ratio_<road_count>.csv`); `c-<ID>` in a layout name refers to the template `id`. |
| [analysis/](analysis/) | Configuration for the newer aggregation and visualization system (such as `methods.yaml`). |
