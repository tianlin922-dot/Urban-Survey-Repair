# Unequal representation in survey evidence for urban service planning

## Data

Each survey excerpt contains the original header and the first ten choice tasks. The field tables describe the questionnaire columns. The JSON files define the mappings used by the code.

| Survey | Example | Mapping |
| --- | --- | --- |
| Swissmetro | [Tasks](data/swissmetro/first10.csv) | [Fields](data/swissmetro/fields.csv) · [Definitions](data/swissmetro/survey.json) · [Cantons](data/swissmetro/cantons.csv) |
| Drone-Delivery | [Tasks](data/drone/first10.csv) | [Fields](data/drone/fields.csv) · [Definitions](data/drone/survey.json) |
| GBA Cross-Border | [Tasks](data/gba/first10.csv) | [Fields](data/gba/fields.csv) · [Definitions](data/gba/survey.json) |

## Code

[Survey repair](framework.py) combines [profile alignment](stages/alignment.py), [donor matching](stages/borrowing.py), [optional LoRA review](lora/auditor.py) and [choice calibration](stages/calibration.py).

Install dependencies with `pip install -r requirements.txt`. Supply local survey tables and run settings.

```python
from framework import repair

repaired, audit = repair(survey, retained, reference, **settings)
```

- [Sampling](designs.py) · [Choice model](stages/choice.py)
- [Prediction](evaluation/prediction.py) · [Distribution and interpretation](validation.py) · [Structural audits](evaluation/structural.py)
- [LoRA training examples](lora/examples.jsonl) · [Adapter download](https://github.com/tianlin922-dot/Urban-Survey-Repair/releases/latest)

LoRA review uses Torch, Transformers, PEFT and Accelerate. Training also uses Datasets and TRL.

## License

[Apache License 2.0](LICENSE) covers the code and the authors’ adapter contributions. Survey data and training examples retain their source terms.
