# Heat survey codebook

## register.csv

| column | meaning |
| --- | --- |
| dwelling_id | identifier, shared with survey.csv |
| office | field office responsible for the dwelling |
| type | flat, terrace, semi or detached |
| floor_m2 | heated floor area, square metres |
| built | year built |

The register is complete and has no missing entries.

## survey.csv

| column | meaning |
| --- | --- |
| dwelling_id | identifier, shared with register.csv |
| use_code | outcome of the question on annual heat use: 1 answered, 2 occupant did not know, 3 occupant declined |
| annual_mwh | annual heat use the occupant gave, read from their yearly statement, MWh |
| hours_code | outcome of the question on heating hours: 1 answered, 2 occupant did not know, 3 occupant declined |
| hours_on | hours a day the heating is on in winter, whole hours |
| logger_kwh | heat delivered in the first full week of February, kWh, from a logger fitted to the heat meter |

## Fieldwork

- Each office drew its sample from the register at random within each dwelling type.
- Every visited dwelling had a logger fitted, whether or not the occupant answered the questions.
- Interviewers recorded the outcome code first and then typed the answer into the form.
- Yearly statements are accurate. Logger weeks vary from dwelling to dwelling with weather and absence.
