"""Test your GPU and see which models it can train."""
import pretrain

report = pretrain.gpu_report(probe=False)  # set probe=True to run real training steps too
for size in ("text 1B", "text 7-8B", "SDXL"):
    print(f"{size:>10}: {report.can_train(size)}")
