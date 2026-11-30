"""Assert-based check for training.diff_restructure -- uses the actual flagged
backward example from eval/llm_judge_results.jsonl (diff ADDS css:false, model
said "remove") to confirm the restructured format makes direction explicit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
from diff_restructure import restructure

VUE_DIFF = """diff --git a/src/vue-transitions/index.js b/src/vue-transitions/index.js
index <HASH>..<HASH> 100644
--- a/src/vue-transitions/index.js
+++ b/src/vue-transitions/index.js
@@ -19,16 +19,18 @@ export default {
-    if (!transitions[context.props.name]) {
+    const config = transitions[context.props.name]
+    if (!config) {
+        css: false,
-      on: transitions[context.props.name]
+      on: config
"""

out = restructure(VUE_DIFF)
assert "FILE: src/vue-transitions/index.js" in out
assert "ADDED:" in out and "css: false," in out.split("ADDED:")[1]
assert "REMOVED:" in out and "css: false," not in out.split("REMOVED:")[1].split("ADDED:")[0]

print("diff_restructure checks passed")
