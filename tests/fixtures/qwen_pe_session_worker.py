"""Tiny protocol-only subprocess fixture. No MLX, model or Comfy imports."""
import json
import os
from pathlib import Path
import select
import sys
import time

count = 0
while select.select([sys.stdin], [], [], float(sys.argv[2]))[0]:
    line = sys.stdin.readline()
    if not line:
        break
    command = json.loads(line)
    root = Path(command['root'])
    request = json.loads((root/'request.json').read_text())
    (root/'started').touch()
    time.sleep(request.get('delay', 0))
    if request.get('crash'):
        sys.exit(7)
    count += 1
    result = {'pid': os.getpid(), 'count': count, 'key': command['key'], 'text': request.get('prompt', '')}
    if request.get('error'):
        result = {'error': 'fixture generation error'}
    temporary = root/'result.json.tmp'
    temporary.write_text(json.dumps(result))
    temporary.replace(root/'result.json')
