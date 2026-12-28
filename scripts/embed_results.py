"""Embed docs/study.json into the web demo (run after ``python -m neat_flappy.study``)."""

import json
import re
from pathlib import Path

results = json.loads(Path("docs/study.json").read_text())
data = json.dumps(results, separators=(",", ":"))
page = Path("index.html")
pattern = r'(<script id="data" type="application/json">).*?(</script>)'
page.write_text(re.sub(pattern, lambda m: m[1] + data + m[2], page.read_text(), flags=re.S))
