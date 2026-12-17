# GTO Wizard AI Researcher API Client

> [!WARNING]
> **The GTO Wizard AI Benchmark is closed.** V1 finished in December 2026. We are no longer accepting registrations or issuing API keys, and existing keys stop working when the benchmark closes. The final results stay public at [benchmark.gtowizard.com](https://benchmark.gtowizard.com/).

Despite the growing interest in applying generalist AI agents and LLMs to games, a standardized platform for benchmarking their performance in poker has been lacking. We introduce GTO Wizard Research API: a public API that provides a standardized environment for benchmarking AI agents in No-Limit Texas Hold'em, the most popular variant of poker.

This API enables researchers to test their agents against [GTO Wizard AI](https://blog.gtowizard.com/introducing-gto-wizard-ai/), a proprietary state-of-the-art poker agent that demonstrated superior performance against [Slumbot](https://slumbot.com/), the past winner of the Annual Computer Poker Competition. Our system evaluates agents using [AIVAT](https://arxiv.org/abs/1612.06915), a provably unbiased low-variance technique for evaluating performance in imperfect information games, reducing the standard deviation by almost 10x in practice. We make the evaluation results publicly available through a free website and a real-time leaderboard.

## Documentation
To dive deeper on how to benchmark your agent against GTO Wizard AI, check out the [API documentation](https://researcher.gtowizard.com/docs).

## Technical Paper
Learn more about the benchmark and the methodology by checking out our technical paper:
[GTO Wizard Benchmark](https://arxiv.org/abs/2603.23660)

## Registration closed
We are no longer issuing API keys. The final results stay public at [benchmark.gtowizard.com](https://benchmark.gtowizard.com/).

We aim to be back with a more challenging benchmark, built so GTO Wizard AI can think longer and search deeper on every decision at a cost we can sustain, and you'll be able to challenge it in even more complex games like PLO.

## Installation
**Prerequisites:**
- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager

**Setup:**
```bash
# Install dependencies
uv sync
```

## Usage

This repository provides skeleton agents to benchmark against GTO Wizard AI:
- **allin**: Always goes all-in when possible, otherwise calls
- **check_call**: Always checks when possible, otherwise calls
- **random**: Samples uniformly from legal actions
- **fold**: Folds when possible, otherwise checks

**Run an agent:**
```bash
cd src && uv run python -m main --key YOUR_API_KEY --agent-type allin --num-hands 10
```
### Developing your own agent
To create a custom agent, add a new class in `src/poker_agent.py` that implements the `PokerAgent` protocol.
