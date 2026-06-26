# NASA C-MAPSS dataset

Download from: https://www.nasa.gov/intelligent-systems-division/ (Prognostic Data Repository)
Or Kaggle mirror: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

Place the following files inside `cmapss/`:

```
cmapss/
├── train_FD001.txt
├── test_FD001.txt
├── RUL_FD001.txt
├── train_FD003.txt
├── test_FD003.txt
└── RUL_FD003.txt
```

File format (whitespace-separated, no header):
  unit_id  time_cycle  os1 os2 os3  s1 s2 ... s21
