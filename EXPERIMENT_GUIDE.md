# Understanding and creating experiments

This is a short map of the experiment flow in this repository. Run commands
from the repository root.

## What is an experiment here?

An experiment connects four pieces:

1. **Task/data** — generate trials or ask NeuroGym for environment data.
2. **Model/configuration** — select HPN, MPN, or HebbFF and define its dimensions,
   plasticity settings, seed, and optimizer settings.
3. **Run** — train, evaluate, and optionally save checkpoints.
4. **Report** — log progress and results; optionally save plots.

```mermaid
flowchart LR
    CLI["python -m mpn <command>"] --> RUNNER["mpn/experiments.py"]
    RUNNER --> TASK["mpn/tasks.py or NeuroGym"]
    TASK --> CONVERT["mpn/support.py<br/>dataset conversion"]
    CONVERT --> MODEL["mpn/support.py<br/>init_net"]
    MODEL --> TYPES["mpn/models.py<br/>HPN / MPN / HebbFF"]
    TYPES --> TRAIN["mpn/net_utils.py<br/>fit / evaluate"]
    TRAIN --> REPORT["log files / checkpoints / plots"]
    REPORT --> SUPPORT["mpn/support.py"]
```

`mpn/__main__.py` dispatches commands. The reusable model code is separate from
the runner code, so experiments should configure and call models rather than
reimplementing their plasticity or training loops.

## Existing commands

Check the full command and option help:

```bash
python -m mpn --help
python -m mpn context --help
python -m mpn neurogym --help
python -m mpn compare --help
```

- **`context`** trains HPN, MPN, and HebbFF on a custom context-delay task.
  Choose the task rule with `--rule contextdelaydm1` or `contextdelaydm2`;
  `--param_type` selects eta/lambda parameterization.
- **`neurogym`** runs the NeuroGym adapter. Choose a model with
  `--net_type HPN|MPN|HebbFF`. At present its enabled task list contains only
  `ContextDecisionMaking-v0`; see the limitations below.
- **`compare`** runs the context-delay eta comparison across one or more seeds.
- **`gui` / `human`** launch task interfaces; they are not model-training
  experiments.

Example:

```bash
python -m mpn neurogym --train --net_type MPN --param_type scalar --skip_eval
```

Experiment runs log to `log/`. Check the command's help before starting a
training run: the default training configuration can be substantially larger
than a smoke test.

## How the current runners work

```mermaid
sequenceDiagram
    participant User
    participant CLI as mpn/__main__.py
    participant Runner as mpn/experiments.py
    participant Data as mpn/tasks.py or NeuroGym
    participant Support as mpn/support.py
    participant Model as mpn/models.py + net_utils.py

    User->>CLI: command and options
    CLI->>Runner: dispatch command
    Runner->>Support: configure logging and build parameters
    Runner->>Data: generate task trials / environment samples
    Data-->>Runner: task data
    Runner->>Support: convert data, initialize model
    Support->>Model: HPN / MPN / HebbFF
    Runner->>Model: fit / evaluate
    Model-->>Runner: metrics and trained model
    Runner->>Support: save, plot, and log results
```

For the custom context task, `build_hp` and `build_net_params` define defaults
in `mpn/experiments.py`; `mpn/tasks.py` generates trials and
`convert_mpntask_dataset` adapts them for model training. The NeuroGym runner
creates a NeuroGym dataset and passes it through `convert_ngym_dataset`.
`init_net` maps the configured model name to a class in `mpn/models.py`.

## Creating an experiment

1. **Define the question and comparison.** State what changes between
   conditions (for example, model family, task rule, or eta/lambda type) and
   what stays fixed. Keep seed and data-generation settings explicit.
2. **Choose a data source.** Reuse an existing task generator or NeuroGym
   environment when possible. Add a task generator to `mpn/tasks.py` only when
   the task is genuinely new. Ensure inputs, targets, masks, and sequence
   dimensions match the existing conversion helpers.
3. **Build configuration and runner logic** in `mpn/experiments.py`. Reuse
   `init_net`, dataset conversion, training, evaluation, and save helpers from
   `mpn/support.py` and `mpn/net_utils.py`. Keep command-specific options in an
   `argparse` parser.
4. **Register the command** in the `COMMANDS` mapping in `mpn/__main__.py`.
   The command function should parse its own options, configure logging, and
   return a nonzero process status by raising an error when it cannot complete.
5. **Add a small test or smoke check.** Test configuration/data shapes and
   model selection without running a full benchmark. Use deterministic seeds
   and CPU-sized data where practical.
6. **Document it.** Add a command example and a short description to
   `README.md`; record scientific settings/results in the relevant research
   notes.

```mermaid
flowchart TD
    Q["Define question and controlled comparison"] --> DATA["Choose or implement task/data"]
    DATA --> CONFIG["Set model, task, seed, and optimizer configuration"]
    CONFIG --> RUN["Add runner in mpn/experiments.py"]
    RUN --> REUSE["Reuse support, conversion, and model APIs"]
    REUSE --> CLI["Register command in mpn/__main__.py"]
    CLI --> TEST["Add a small deterministic test / smoke check"]
    TEST --> DOC["Document command and scientific settings"]
```

## Task support is not automatic

The NeuroGym runner currently enables only `ContextDecisionMaking-v0`.
`tasks_masks` in `mpn/experiments.py` contains entries for more environment
names, but a mask entry alone does not make an environment supported. Before
enabling another task, verify that:

- NeuroGym can construct the named environment with the chosen `dt` and
  sequence length.
- Its observations/actions can be converted by `convert_ngym_dataset`.
- Its labels and output mask match the model loss path.
- Evaluation and any requested plots understand the task's outputs.

For example, the current loss path explicitly raises `NotImplementedError` for
`ReadySetGo-v0` in `mpn/net_utils.py`. Do not add a task to the enabled list
until its end-to-end train/evaluation path has been checked.

## Validation commands

```bash
python -m pytest tests/ -q
python -m compileall -q mpn tests
python -m mpn <command> --help
```

Prefer a focused CPU smoke test over a full training run when developing an
experiment.
