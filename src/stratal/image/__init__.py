"""Image generation and LoRA training with SD 1.5 (phase 4, M14; ADR-0026, ADR-0027).

``lora_state`` and ``lora_train`` import nothing from Stratal (ADR-0027 rule 4): a bundle
copies them unchanged, so remote training is the same code as local training.
"""
