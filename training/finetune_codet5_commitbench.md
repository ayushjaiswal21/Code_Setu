# Fine-tuning plan (run on Kaggle free T4 GPU — dev machine has no GPU)

Base checkpoint: `Nicolassuez/t5-small-commitbench` (already trained on CommitBench;
we fine-tune further / or train comparably-sized `codet5-small` from scratch on
CommitBench + a Hinglish-augmented subset).

Steps:
1. Upload CommitBench (or a filtered subset) as a Kaggle dataset.
2. Notebook: load tokenizer/model, `Seq2SeqTrainer`, batch size 8, lr 5e-5, 3-10 epochs
   (per CodeT5 commit-message literature), T4 session (~30h/week free quota).
3. Save checkpoint, download, drop into `backend/summarizer.py` MODEL_NAME (local path or
   push to a private HF repo and reference that).
4. Re-run `eval/eval_summarizer.py` and compare BLEU/ROUGE against the pretrained baseline
   already recorded in `eval/RESULTS.md` — only keep the fine-tune if it beats baseline.

Not yet executed — tracked here so the step isn't lost. The actual `.ipynb` will be added
once we start training (next step after MVP pipeline + eval harness are committed).
