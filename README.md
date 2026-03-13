# Exit Ticket Insight Engine

Analyze short-answer exit tickets from Google Form/Sheet CSV exports and open a local Streamlit dashboard.

## Run

```bash
python exit_ticket_analyzer.py responses.csv config.json
```

## Inputs

- `responses.csv`: Google Sheet export with 2-3 free response question columns.
- `config.json`: teacher-defined lesson concepts, misconceptions, and confusion phrases.

## Features

- Automatic question-column detection
- Concept coverage and missing-concept flags (<40%)
- Misconception and confusion-signal detection
- Semantic clustering of similar answers
- Class-period filtering (if period column exists)
- Suggested reteach topics + 3 warm-up questions
