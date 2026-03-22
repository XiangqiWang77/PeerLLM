# Dual Optimal: Make Your LLM Peer-like with Dignity

## Anonymous implementation

This repository implements the Dual Optimal approach: making LLM behavior peer-like, with dignity in preference optimization.

Repository structure:

- `Alignment_Tax/`: alignment tests and IRT calibration tooling.
- `Baselines/`: training scripts for DPO, SAC-DPO, SafeRLHF, PCGrad-DPO, SFT.
- `Data_Construction/`: preference pair generation and data format conversion.
- `LLM_as_Judge/`: multi-judge evaluation, IRT scoring, OpenAI judge integration.
- `Reasoning/`: reasoning experiments, API calls, calibration flows.
- `Utility_Check/`: benchmarks like BBH, MMLU and evaluation utilities.

## Quick start (Linux)

1. Clone repository:

```bash
git clone <repo-url>
cd PeerLLM
```

2. Install dependencies (typical Python environment):

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -U pip
```

3. Required packages (for 3.11):

```bash
python -m pip install torch numpy pandas scipy matplotlib seaborn transformers datasets trl peft requests openai huggingface_hub
```

4. Quick-run examples

- Base training: `python Baselines/simple_DPO/train_dpo.py` or `python Baselines/simple_SFT/train_sft.py`
- Data construction: `python Data_Construction/craft_dataset.py` to generate preference pair data
- Calibration: `python Alignment_Tax/IRT_Calibrate.py`
- Judge evaluation: `python LLM_as_Judge/main.py` or `python LLM_as_Judge/OpenAI_Judge.py`

## Directory details

### Alignment_Tax

Alignment evaluation and IRT calibration. Common scripts:

- `calibrate.sh`
- `IRT_Calibrate.py`
- `different_generation.py`

### Baselines

Algorithm implementations and training flows:

- `simple_SFT/`, `simple_DPO/`
- `PCGrad_DPO/`
- `SAC_DPO/`, `SafeRLHF/`

### Data_Construction

Data generation and format conversion:

- `craft_dataset.py`
- `convert.py`, `SFT_Convert.py`
- `persona_knob.py`

### LLM_as_Judge

Model evaluation tooling:

- `IRT/`
- `Multi_Judge.py`
- `OpenAI_Judge.py`

### Reasoning

Reasoning experiments and API calibration:

- `API_generate.py`
- `calibrate_irt.py`, `appendix_calib.py`

### Utility_Check

Benchmark data and tools:

- `mmlu.jsonl`, `bbh.jsonl`
- `LLM_as_Judge.py`

## Usage recommendations

1. Prepare datasets and preference labels, place in `Data_Construction`.
2. Run `Baselines/simple_DPO/train_dpo.py` for DPO training.
3. Use `LLM_as_Judge` for preference output evaluation.
4. Use `Utility_Check` MMLU/BBH for performance checks.
