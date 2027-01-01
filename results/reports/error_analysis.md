# Error analysis (baseline, test set)

Wrong predictions: 1906 of 4402. All are listed in `baseline_errors.csv` with their text.

| Actual | Predicted | Count |
|---|---|---|
| Positive | unknown_state | 325 |
| Positive | Mixed_feelings | 287 |
| Positive | Negative | 225 |
| Mixed_feelings | Positive | 123 |
| Positive | not-Tamil | 108 |

Likely reasons (interpretation, not proven by an experiment):
- `Mixed_feelings` has both praise and complaint, so it looks like other classes.
- `unknown_state` comments often carry no clear opinion, yet contain emotional words.
- `not-Tamil` is a language label, not a sentiment. Some confident "errors" are Hindi text labelled as a sentiment, which may be annotation noise.
- Balanced class weights raise recall for rare classes but move some Positive comments into them.
- Sarcasm, slang and varied Tanglish spellings are hard for character n-grams.
