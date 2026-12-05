# Engine condition dataset

The capstone brief supplied `engine_data.csv`. Each row contains one snapshot of six sensor readings with a binary condition label. The original data collector, collection period, and reuse terms were not provided with the CSV. Keep the repository and artifacts within the audience authorised by the course.

| Field | Meaning |
|---|---|
| Engine rpm | Engine speed in revolutions per minute |
| Lub oil pressure | Lubricating-oil circuit pressure |
| Fuel pressure | Fuel-supply pressure |
| Coolant pressure | Coolant-circuit pressure |
| lub oil temp | Lubricating-oil temperature |
| Coolant temp | Coolant temperature |
| Engine Condition | Binary target. The analysis assumes 1 means maintenance is needed and 0 means normal. |

The CSV has 19,535 records and seven columns. The non-RPM sensor units, engine identifiers, and timestamps are unavailable. Record-level evaluation can measure prioritisation on this dataset. Evaluation on new engines requires a separate test using engine identifiers or later observations.

The **Register dataset** job emits the CSV, this card, and a machine-readable summary with schema, row and class counts, quality checks, SHA-256, and the source Git commit. Its **registered-data** artifact is the version used by the preparation job.
