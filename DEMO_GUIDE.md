# Demo guide (about 5 minutes)
1. Problem: comments mix Tamil, English and Tanglish.
2. Single comment: try `padam semma mass` and `படம் மொக்கை`. Explain the probability chart.
3. CSV bulk analysis: upload a small CSV, pick the column, download results.
4. Dashboard: show the counts.
5. Model information: explain macro F1 and the confusion matrix. Admit the weak classes.

## Likely questions
- Why character n-grams? Tanglish spellings vary, and word pieces still match.
- Why macro F1 and not accuracy? Positive dominates; macro F1 treats every class equally.
- What is data leakage? Test text seen in training, which inflates scores.
- Why no Neutral? The dataset has no such label.
