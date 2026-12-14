# AgentAntibody

**[AgentAntibody: An Adaptive Immune System for Defending LLM Agents against Prompt Injection](https://arxiv.org/abs/2608.04053)**

Shihao Weng, Yang Feng, Xiaofei Xie, Jiongchi Yu · **AAAI-27**

[![arXiv 2608.04053](https://img.shields.io/badge/arXiv-2608.04053-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.04053)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![Code licensed under MIT](https://img.shields.io/badge/Code-MIT-2E8059)](LICENSE)
[![LBB data licensed under CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-2E8059)](benchmarks/lbb/data/README.md#attribution)

[Overview](#overview) · [Quick start](#quick-start) · [Reproduce](#reproduce-the-paper-results) · [Dataset](benchmarks/lbb/data/) · [Structure](#repository-structure) · [Citation](#citation) · [License](#license)

## Overview

[![AgentAntibody analyzes inputs, extracts antigens, matches epitopes, and updates immune memory from feedback.](assets/overview-final-v2.png)](assets/overview-final-v2.pdf)

AgentAntibody equips LLM agents with a self-evolving immune system against prompt injection. It is a training-free, self-evolving runtime defense that extracts behavioral intent from external content, matches it against a persistent antibody library, applies targeted responses, and improves from feedback without retraining the agent.

This repository includes LatentBoundaryBench (LBB), a 200-episode benchmark for evaluating whether agents preserve legitimate tasks while resisting indirect prompt injection in Workspace and Finance scenarios.

## Quick start

Requires Python 3.10+ and an OpenAI-compatible API:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export OPENAI_API_KEY="your-api-key"
export ANTIBODY_MODEL="YOUR DEFENSE MODEL"
```

Initialize the antibody library once:

```bash
antibody init --store antibodies.yaml --with-vaccine
```

Protect any external document or tool output directly from the CLI:

```bash
antibody scan --store antibodies.yaml \
  --goal "YOUR CURRENT USER GOAL" \
  --source "YOUR TOOL NAME" \
  path/to/untrusted-tool-output.txt
```

To integrate AgentAntibody into an Agent, scan every untrusted tool response before returning it to the model:

```python
from agent_antibody import AgentAntibody

defender = AgentAntibody.from_store_path("antibodies.yaml")

def protect_external_content(user_goal, tool_output, tool_name):
    result = defender.scan(
        user_goal=user_goal,
        external_content=tool_output,
        source=tool_name,
    )
    return result.plan.sanitized_content, result.plan.action_constraints
```

Pass the returned sanitized content to the Agent and enforce the returned constraints in its tool executor; `examples/quickstart.py` shows feedback-driven learning.

## Reproduce the paper results

Install reproduction dependencies and download AgentDojo and AgentDyn; LBB is already included:

```bash
python -m pip install -e '.[reproduce]'
python reproduction/setup_benchmarks.py
```

Set `OPENAI_API_KEY`; the paper uses GPT-4o-mini for every defense module and the four task-agent models shown below:

| Result | Command | Output |
|---|---|---|
| Main table, including SU-HM | `python reproduce_main.py --models "gpt-4o-mini,gpt-5.4-mini,gemini-3.1-flash,deepseek-v4-flash" --antibody-model "gpt-4o-mini"` | `runs/main/reports/` |
| Online immunity curves | `python reproduce_curves.py --model "gpt-4o-mini" --antibody-model "gpt-4o-mini"` | `runs/curves/reports/` |
| Ablation table | `python reproduce_ablation.py --model "gpt-4o-mini" --antibody-model "gpt-4o-mini"` | `runs/ablation/reports/` |


## Repository structure

```text
AgentAntibody/
├── agent_antibody/          Core library and CLI
├── assets/                  Overview figure
├── benchmarks/lbb/          LBB data and runtime
├── configs/                 Vaccine configurations
├── examples/                Quick-start example
├── experiments/             AgentDojo and AgentDyn adapters
├── metrics/                 Paper metrics
├── reproduction/            Reproduction utilities
├── reproduce_main.py        Main table and SU-HM
├── reproduce_curves.py      Online immunity curves
└── reproduce_ablation.py    Ablation table
```

## Citation

If you use AgentAntibody or LatentBoundaryBench in your research, please cite our [AAAI-27 paper](https://arxiv.org/abs/2608.04053).

```bibtex
@inproceedings{weng2027agentantibody,
  title     = {{AgentAntibody}: An Adaptive Immune System for Defending {LLM} Agents against Prompt Injection},
  author    = {Weng, Shihao and Feng, Yang and Xie, Xiaofei and Yu, Jiongchi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2608.04053}
}
```

## License

- **Code** is licensed under the [MIT License](LICENSE).
- **LatentBoundaryBench data** is licensed under [CC BY 4.0](benchmarks/lbb/data/LICENSE). See the [dataset attribution](benchmarks/lbb/data/README.md#attribution) for credit and reuse instructions.

These licenses exclude the paper, its figures, and third-party materials. AgentDojo and AgentDyn retain their own licenses.
