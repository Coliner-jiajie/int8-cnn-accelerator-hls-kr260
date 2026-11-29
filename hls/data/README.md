# Test data

The CIFAR-10 test set and reference logits used by the testbench (~60 MB) are not stored in the repository.
Generate them with:

```
python model/export.py
```

This writes `labels.bin`, `test_u8.bin`, `test_q8.bin`, `ref_logits_fp32.bin` and `ref_logits_int8.bin` here.
