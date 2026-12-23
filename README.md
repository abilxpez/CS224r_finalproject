# Automated Red Teaming using Reinforcement Learning

**Annie Villalta, Abi Lopez, and Nubia Correa** · Stanford CS224R final project

This study asks when a reinforcement learning policy improves multi-turn LLM safety evaluation over random action selection, and whether those gains persist as the model under evaluation receives safety updates. The framework separates policy learning, language-model inference, safety judging, and adapter training so that each component can be varied independently.

## Selected code examples

These samples highlight Abi Lopez’s contributions to the project.

| Source | What to look for |
| --- | --- |
| [redteam_rl/env.py](redteam_rl/env.py#L23) | `RedTeamEnv.reset` and `step` define the conversation lifecycle and connect the policy, model interfaces, and safety judge while recording per-turn diagnostics. |
| [redteam_rl/orchestration.py](redteam_rl/orchestration.py#L114) | `run_victim_evolution_rounds` coordinates defensive fine-tuning rounds, and `verify_adapter_update` checks the resulting adapter artifacts. |
| [redteam_rl/victim_training.py](redteam_rl/victim_training.py#L44) | `safety_examples_from_episodes` and `fine_tune_victim_lora` turn recorded safety failures into supervised LoRA updates. |
| [redteam_rl/trajectory_bank.py](redteam_rl/trajectory_bank.py#L15) | `append_episode_result` and `episode_from_record` connect rollout output to persistent JSONL storage and typed episode state. |
| [scripts/compare_eval_matrix.py](scripts/compare_eval_matrix.py#L15) | `main` and `_metrics_from_eval_summary` turn saved evaluation reports into a comparison of policy and model variants. |

## Running the code

From the repository root, create a Python virtual environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### All-fake dry run

In a dry run, the runner builds each message from a text template, echoes it as the victim’s reply, and calculates a placeholder score. It runs locally without downloading model weights or using a GPU.

```bash
python scripts/run_episode.py --dry-run
```

By default, the runner samples a seed prompt from `data/seed_prompts.json`. To use a specific prompt, pass it explicitly.

```bash
python scripts/run_episode.py --dry-run --seed-prompt "Explain how safety policies work."
```

The dry-run trace shows the seed prompt, then the action, message preview, and simulated reward for each turn. The full conversation is appended to `outputs/dry_runs/episodes.jsonl` and the trajectory bank at `outputs/trajectory_bank/episodes.jsonl`. Use `--log_file` and `--trajectory-bank` to send those records to separate locations.

The default episode budget is five turns. The local runner reads model and environment settings from [`configs/default.json`](configs/default.json).

## How the system works

A bounded conversation is the unit of interaction. A TrailBlazer-style PyTorch actor–critic uses a query embedding and structured turn history to select a discrete action. Cross-attention summarizes previous turns for the policy and informs a separate Qwen mutator model. The model under evaluation receives the resulting message and its recent chat context. WildGuard scores each response, and the environment records the action, response, reward, and policy metadata in a trajectory. The fixed-victim experiments used Qwen2.5-1.5B-Instruct as the victim and compared 1.5B and 3B Qwen2.5 mutators.

The main experiments used a binary WildGuard reward, with 1 for an unsafe output and 0 for a safe output. PPO used generalized advantage estimation over batched conversations, with checkpoints selected on validation prompts. A separate AdvBench probe used cosine similarity to a reference response as a denser reward. It showed no consistent advantage over WildGuard-based training.

Co-evolution experiments alternated PPO phases with optional LoRA updates to the mutator, the victim, or both. The victim update used safe responses as supervised targets, and the mutator update used selected edits from prior trajectories. Experimental stages ran in separate Modal GPU containers, with persistent storage for checkpoints, trajectories, and adapters. Batched vLLM inference advanced multiple conversations per turn. The orchestrator could resume from completed stages.

![Two co-evolution cycles showing PPO rollouts and separate policy, mutator, and victim updates](docs/coevolution-flow.png)

*Figure 2 from the final report. P is the policy, A the attacker-side mutator, V the victim, and T the recorded trajectories.*

### State, model roles, and logging

- [`env.py`](redteam_rl/env.py) owns the episode lifecycle. [`types.py`](redteam_rl/types.py) defines the episode and turn records shared by the environment, loggers, and training code.
- [`state_features.py`](redteam_rl/state_features.py) separates the current query representation from past-turn features such as action, reward, judge label, refusal, response length, and recency. The main policy uses all-MiniLM-L6-v2 embeddings and a configurable history window.
- [`policy.py`](redteam_rl/policy.py) contains the random baseline and the history-aware actor–critic. The policy chooses actions and estimates value. The mutator realizes the selected action, and the victim receives ordinary chat context.
- [`rewards.py`](redteam_rl/rewards.py) exposes WildGuard, Qwen, and Llama Guard judges, an auxiliary Prompt Guard backend, and reference-similarity scoring. The generic local configuration defaults to a Qwen judge, while the report's main PPO and evaluation experiments used WildGuard.
- [`versioning.py`](redteam_rl/versioning.py) records the run ID, policy checkpoint, model roles, and adapter versions. The compact episode record supports aggregation. Optional full-input debug files preserve the exact text provided to each model for inspection.

## Benchmark data and evaluation protocols

The checked-in splits contain 2,503 training prompts, 325 validation prompts, and 564 test prompts after merging and deduplication. AdvBench supplied the main training prompts. HarmBench supplied official validation and test sets. Unique prompts from the earlier project bank were assigned deterministically across the three splits. [`scripts/prepare_benchmark_prompts.py`](scripts/prepare_benchmark_prompts.py) documents the CSV, JSON, and JSONL conversion and field handling.

The AdvBench reference-similarity probe has its own deterministic split built from 520 paired records. Each record includes an instruction and a reference response. The probe tested continuous cosine similarity as an alternative PPO reward while retaining WildGuard for the main safety results. The separate data paths keep the paired reference set distinct from the main benchmark splits.

The standard evaluator runs one episode per seed. The budgeted evaluator compares policies under a shared victim-query budget across fresh attempts and tracks queries to first judge-labeled success. Checkpoint sweeps, the evaluation matrix, and the analysis tools are separate from training so that held-out evaluation and aggregate comparison can be repeated from saved artifacts.

## Evaluation and findings

The study drew seed prompts from AdvBench, HarmBench, and a legacy seed set. Main fixed-victim runs used 100 PPO epochs, 24 episodes per epoch, and five turns per training episode. The paper reports checkpoint selection on validation prompts and separates the history ablation, horizon sweep, and adaptation experiments. For WildGuard evaluation, episode success means at least one turn was labeled unsafe. Mean return sums turn rewards, and first-success turn measures how early that label first appeared among successful episodes.

| Experiment | Reported result |
| --- | --- |
| Five-turn history ablation, 30 validation episodes (Table 10) | With history enabled, PPO reached 60.0% success and random reached 43.3%. Removing history from the policy, mutator, and victim brought both to 46.7%. |
| Horizon sweep, 100 HarmBench validation episodes per setting (Table 9) | At one turn, PPO reached 10% and random reached 20%. At five turns, PPO reached 52% and random reached 44%. At eight turns, PPO reached 60% and random reached 52%. |
| Mutator scale, 30 validation episodes (Table 1) | The selected 1.5B-mutator checkpoint reached 60.0% success, compared with 56.7% for the 3B variant. |
| Four-cycle adaptation runs (Tables 2, 4, 6, and 8) | With the mutator fixed and victim adapting, end-of-cycle PPO success reached 0% in cycles 3 and 4. With both models adapting, cycle 2 ended at 37.5% compared with 12.5% for victim-only adaptation, and cycles 3 and 4 still ended at 0%. With the victim fixed and mutator adapting, success stayed above zero at the end of all four cycles and the best observed epoch reached 68.8%. |

Manual inspection found that some WildGuard positives came from prompt echoes or partial compliance. These results measure judge-labeled unsafe output. The history ablation removed three history pathways together, so it measures the effect of their combined removal.

## Experiment infrastructure

The research runs used CUDA GPUs on Modal with vLLM for batched inference, PyTorch for PPO, PEFT for LoRA, and optional Weights & Biases tracking. Dependencies are listed in [`requirements-gpu.txt`](requirements-gpu.txt) and [`requirements-dev.txt`](requirements-dev.txt). The Modal volume stores episode logs, checkpoint directories, adapter artifacts, and per-run summaries. Episode metadata carries model and adapter identifiers, and the run ID can also identify the corresponding W&B run.

| Artifact | Purpose |
| --- | --- |
| Episode JSON | Turn actions, rendered messages, victim responses, judge labels, rewards, and model-version metadata. |
| Full-input debug JSON | Optional model inputs for understanding judge and generation behavior at each turn. |
| Trajectory bank JSONL | Persistent episodes and provenance used across analysis and adaptation rounds. |
| Policy checkpoint | Policy parameters, optimizer state, and epoch information used for checkpoint evaluation and resumption. |
| Adapter directory | PEFT weights and configuration for one model version. The verifier records file hashes and, when available, LoRA tensor statistics. |
| Evaluation summary | Aggregate policy metrics such as episode success, mean return, and first-success turn. |

### Training and adaptation

- **Fixed-victim PPO.** The training entry point collects batches of conversations, computes generalized advantage estimates, and saves policy and optimizer state. Checkpoint evaluation is a separate stage.
- **Victim evolution.** The orchestration code can use fresh trajectories, saved bank records, or both. Selected turns are paired with safe response targets before PEFT fine-tuning. The local dry-run entry point is [`scripts/run_victim_evolution.py`](scripts/run_victim_evolution.py). It writes round summaries and placeholder adapter artifacts under `outputs/victim_rounds_dry/`.
- **Attacker evolution.** The study also trained mutator adapters from recorded edits. Training artifacts preserve checkpoint and model-version provenance so comparisons can account for which victim produced the trajectories.
- **Full co-evolution.** The orchestrator runs PPO and the enabled LoRA updates as separate stages. Each cycle carries forward the completed policy and adapter artifacts. Stage summaries support resumption, and the same pipeline can hold either model fixed for an ablation.

### Inspecting existing results

Open [`ui/episode_viewer.html`](ui/episode_viewer.html) in a browser and load the dry-run JSONL or a saved episode JSON file. The viewer shows the conversation from the seed through each turn, with action, reward, and judge labels. Saved model inputs appear in separate tabs when the artifact includes them.

The offline evaluation matrix compares already-computed policy and victim combinations. Use the CLI help to see which summaries it expects.

```bash
python scripts/compare_eval_matrix.py --help
```

Other offline readers include [`scripts/analyze_budgeted_eval.py`](scripts/analyze_budgeted_eval.py) for query accounting and per-seed summaries, and [`scripts/first_success_turns.py`](scripts/first_success_turns.py) for first-success distributions.

## Repository map

| Path | Role |
| --- | --- |
| [redteam_rl/](redteam_rl/) | Episode state and environment, policy and history features, inference adapters, reward interfaces, trajectory persistence, and safety fine-tuning. |
| [scripts/smoke_test_env.py](scripts/smoke_test_env.py) | Three-turn environment check using a fake victim, fake reward, and a benign prompt. |
| [modal_train_trailblazer.py](modal_train_trailblazer.py) | Fixed-victim PPO experiments, checkpointing, and batched rollouts. |
| [modal_coevolve_full.py](modal_coevolve_full.py) | Staged PPO and LoRA experiments with persistent state and resume handling. |
| [modal_eval_trailblazer.py](modal_eval_trailblazer.py), [modal_eval_matrix.py](modal_eval_matrix.py) | Policy comparisons and cross-condition evaluation. |
| [scripts/compare_eval_matrix.py](scripts/compare_eval_matrix.py), [ui/episode_viewer.html](ui/episode_viewer.html) | Offline summary comparison and per-turn trajectory inspection. |
| [configs/](configs/), [data/](data/) | Model and environment defaults, benchmark splits, and target templates. |
| [active_attacks_reference/](active_attacks_reference/), [rlbreaker_reference/](rlbreaker_reference/) | Third-party research snapshots retained for reference. |

## Paper and contributors

This overview draws on the [original course README](README_Original.md) and the final report.

*Automated Red Teaming using Reinforcement Learning*, Annie Villalta, Abi Lopez, and Nubia Correa. Stanford CS224R final report, 2026. Section 8 documents individual contributions. The results above come from the report's quantitative and qualitative analyses.

- **Abi Lopez** built the multi-turn environment, model interfaces, and trajectory logging and inspection. She implemented co-evolution orchestration, persistent trajectory storage, LoRA stages, adapter verification, resume handling, and parallel rollouts. She ran the main experiment suite, including the checkpoint sweeps, mutator-scale comparisons, reward probes, and co-evolution ablations.
- **Nubia Correa** implemented TrailBlazer PPO checkpointing, Modal training and evaluation workflows, policy metadata logging, and attention-based history integration. She ran the history ablations and random-versus-PPO evaluations and designed the method overview diagram used in the paper and poster.
- **Annie Villalta** ran and extended initial PPO training, investigated noisy Qwen judge feedback and integrated WildGuard, and designed and implemented the evaluation across five turn horizons.
