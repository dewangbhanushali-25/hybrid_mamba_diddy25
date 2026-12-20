# Mimi-Mamba2 Research

Research on replacing selected Transformer attention layers
in pretrained Mimi with Mamba-2 using activation distillation.

## Project Structure

- configs/: Experiment configurations
- notebooks/: Main research notebook
- src/: Model and experiment implementation
- scripts/: Experiment execution scripts
- results/: Metrics, plots and audio
- checkpoints/: Model checkpoints
- logs/: Training and evaluation logs

## Research Workflow

1. Load pretrained Mimi
2. Cache teacher activations
3. Train Mamba-2 replacements
4. Evaluate layer-wise replacement
5. Run distillation ablations
6. Test multi-layer integration
7. Evaluate audio and streaming
8. Benchmark efficiency
